//! stdcompat — the first layer of "tokio-compatible on easyos" WITHOUT POSIX.
//!
//! easyos user space is `#![no_std]` and has no libc/POSIX. tokio (and the
//! easy-hypervisor `exec::block_on`) need a tiny slice of what `std` normally
//! provides. This crate provides exactly that slice, implemented on top of the
//! easyos `SYS_*` mechanism, so async/await and (later) tokio-style runtimes can
//! run here with zero POSIX.
//!
//! Phase A scope (what tokio's `current_thread` + `block_on` actually requires):
//!   * a minimal `Wake`/`Waker` + a no_std executor (`block_on`)  [this file]
//!   * `Instant`/`Duration` backed by the easyos clock                 [later]
//!   * `Mutex`/`Condvar` backed by SYS_NOTIFY/SYS_WAIT_NOTIFY         [later]
//!   * `thread::spawn` backed by a shared-vspace thread primitive     [later, needs kernel]
//!
//! It is deliberately backend-shaped so Phase B (full `std`: fs/net/env) can be
//! layered on without rewriting A.

#![no_std]

use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

/// A trivial single-threaded waker: it only records that a wake happened.
/// On a single CPU with a cooperative executor this is sufficient to drive a
/// future to completion; a multi-wakeup runtime (tokio) will later install a
/// waker that unparks the owning vCPU/task via SYS_NOTIFY.
struct FlagWaker;

static WOKEN: AtomicBool = AtomicBool::new(false);

fn flag_waker() -> Waker {
    fn clone(_: *const ()) -> RawWaker { RawWaker::new(core::ptr::null(), &VTABLE) }
    fn wake(_: *const ()) { WOKEN.store(true, Ordering::SeqCst); }
    fn wake_by_ref(_: *const ()) { WOKEN.store(true, Ordering::SeqCst); }
    fn drop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop);
    // SAFETY: the vtable's fns ignore the data pointer.
    unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) }
}

/// Drive `fut` to completion on the current task. Single-threaded cooperative
/// executor: poll; if Pending, spin-and-poll again (a real runtime replaces the
/// spin with a blocking wait on SYS_NOTIFY). This is the seam tokio's
/// `current_thread::block_on` plugs into.
pub fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = fut;
    // SAFETY: we never move `fut` after pinning (it lives in this stack frame).
    let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
    let waker = flag_waker();
    let mut cx = Context::from_waker(&waker);
    loop {
        WOKEN.store(false, Ordering::SeqCst);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => {
                // Yield to the scheduler so other tasks run, then re-poll.
                crate::sys::yield_now();
            }
        }
    }
}

/// Thin re-export of the easyos runtime calls this layer builds on.
pub mod sys {
    use libeasyrt as e;

    /// Yield the CPU (SYS_YIELD). Lets other runnable tasks progress.
    pub fn yield_now() {
        e::yield_now();
    }

    /// Sleep for `ticks` scheduler ticks (SYS_SLEEP).
    pub fn sleep_ticks(ticks: u64) {
        e::sleep(ticks);
    }
}

/// A no_std `YieldNow` future: completes after one scheduler yield. This is the
/// primitive easy-hypervisor's `exec::YieldNow` maps to; it proves `.await` works.
pub struct YieldNow(bool);

impl YieldNow {
    pub fn new() -> Self { YieldNow(false) }
}

impl Default for YieldNow {
    fn default() -> Self { Self::new() }
}

impl Future for YieldNow {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            cx.waker().wake_by_ref();
            sys::yield_now();
            Poll::Ready(())
        }
    }
}

// ============================================================================
// Phase A: std-like primitives that tokio's current_thread runtime needs.
// All built on the easyos clock page + SYS_SLEEP/SYS_NOTIFY/SYS_WAIT_NOTIFY.
// No POSIX, no libc, no std.
// ============================================================================

/// A span of time, in whole nanoseconds (like std::time::Duration).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Duration {
    pub secs: u64,
    pub nanos: u32,
}

impl Duration {
    pub const ZERO: Duration = Duration { secs: 0, nanos: 0 };
    pub const fn from_secs(s: u64) -> Self { Duration { secs: s, nanos: 0 } }
    pub const fn from_millis(ms: u64) -> Self { Duration { secs: ms / 1000, nanos: (ms % 1000) as u32 * 1_000_000 } }
    pub const fn from_nanos(n: u64) -> Self { Duration { secs: n / 1_000_000_000, nanos: (n % 1_000_000_000) as u32 } }
    pub const fn as_millis(&self) -> u64 { self.secs * 1000 + (self.nanos / 1_000_000) as u64 }
    pub const fn as_nanos(&self) -> u128 { (self.secs as u128) * 1_000_000_000 + (self.nanos as u128) }
}

/// A monotonic instant, in timer ticks (like std::time::Instant). Absolute units
/// don't matter as long as they're monotonic; we store ticks.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Instant { ticks: u64 }

impl Instant {
    /// Current instant (one memory load from the vDSO clock page).
    #[inline]
    pub fn now() -> Instant { Instant { ticks: libeasyrt::clock_ticks() } }

    /// Ticks elapsed since `earlier` (saturating).
    #[inline]
    pub fn duration_since(&self, earlier: Instant) -> Duration {
        let d = self.ticks.saturating_sub(earlier.ticks);
        let hz = libeasyrt::clock_hz().max(1);
        // ticks -> nanos
        let nanos = (d as u128) * 1_000_000_000 / (hz as u128);
        Duration { secs: (nanos / 1_000_000_000) as u64, nanos: (nanos % 1_000_000_000) as u32 }
    }
    #[inline]
    pub fn elapsed(&self) -> Duration { Instant::now().duration_since(*self) }
    #[inline]
    pub fn checked_duration_since(&self, earlier: Instant) -> Option<Duration> {
        if self.ticks >= earlier.ticks { Some(self.duration_since(earlier)) } else { None }
    }
}

/// A future that resolves after `ticks` scheduler ticks (like tokio::time::sleep).
/// Single-polled: it blocks the calling task cooperatively via SYS_SLEEP. A real
/// reactor will later register a timer and yield instead of blocking; the
/// interface (`.await` on a duration) stays the same.
pub struct Sleep { ticks: u64, done: bool }

impl Sleep {
    pub fn new(d: Duration) -> Self {
        let hz = libeasyrt::clock_hz().max(1);
        let mut ticks = (d.as_nanos() * (hz as u128) / 1_000_000_000) as u64;
        if ticks == 0 && d.as_nanos() > 0 { ticks = 1; }
        Sleep { ticks, done: false }
    }
    pub fn from_ticks(t: u64) -> Self { Sleep { ticks: t, done: false } }
}

impl Future for Sleep {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.done { return Poll::Ready(()); }
        self.done = true;
        if self.ticks > 0 { crate::sys::sleep_ticks(self.ticks); }
        Poll::Ready(())
    }
}

// ============================================================================
// Mutex / Condvar — a cooperative, single-core lock built on notifications.
// (Multi-core blocking + futex-like wait-queues come with the shared-vspace
//  thread primitive; this is enough for the current_thread executor.)
// ============================================================================

use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};

/// A spin-then-yield mutex (cooperative). Correct for a single-core executor
/// where the holder always makes progress when we SYS_YIELD.
pub struct Mutex<T> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}
unsafe impl<T: Send> Send for Mutex<T> {}
unsafe impl<T: Send> Sync for Mutex<T> {}

pub struct MutexGuard<'a, T> { m: &'a Mutex<T> }

impl<T> Mutex<T> {
    pub const fn new(v: T) -> Self { Mutex { locked: AtomicBool::new(false), data: UnsafeCell::new(v) } }
    pub fn lock(&self) -> MutexGuard<'_, T> {
        while self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            crate::sys::yield_now();
        }
        MutexGuard { m: self }
    }
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        if self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            Some(MutexGuard { m: self })
        } else { None }
    }
}
impl<'a, T> Deref for MutexGuard<'a, T> { type Target = T; fn deref(&self) -> &T { unsafe { &*self.m.data.get() } } }
impl<'a, T> DerefMut for MutexGuard<'a, T> { fn deref_mut(&mut self) -> &mut T { unsafe { &mut *self.m.data.get() } } }
impl<'a, T> Drop for MutexGuard<'a, T> { fn drop(&mut self) { self.m.locked.store(false, Ordering::Release); } }

/// A notification-backed condition variable. `notify_*` wakes one/all waiters
/// (via the easyos Notification); `wait` blocks then returns. Cooperative and
/// single-core: spurious wakeups are reported to the caller like std.
pub struct Condvar {
    notif: Option<usize>, // cap slot of the Notification bound to this condvar
}

impl Condvar {
    /// Create a condvar bound to an existing Notification cap slot (granted by
    /// the task's supervisor). `None` makes wait() a plain yield (degraded).
    pub const fn with_notification(slot: usize) -> Self { Condvar { notif: Some(slot) } }
    pub const fn new() -> Self { Condvar { notif: None } }
    pub fn notify_one(&self) { if let Some(s) = self.notif { libeasyrt::notify_bits(s, 1); } }
    pub fn notify_all(&self) { if let Some(s) = self.notif { libeasyrt::notify_bits(s, 1); } }
    /// Block until notified. The caller must re-check its predicate (spurious
    /// wakeups allowed), exactly like std::sync::Condvar::wait.
    pub fn wait(&self) {
        match self.notif {
            Some(s) => { libeasyrt::wait_notify(s); },
            None => crate::sys::yield_now(),
        }
    }
}
impl Default for Condvar { fn default() -> Self { Self::new() } }

// ============================================================================
// thread — real threads sharing the caller's address space (seL4 VSpace share).
// ============================================================================

pub mod thread {
    use libeasyrt as e;

    /// Spawn a thread that runs `f(arg)` on `stack` (a caller-provided stack
    /// region; pass the TOP address). The thread shares this address space, so
    /// it sees all statics/heap of the caller. Returns the tid or None.
    ///
    /// `f` must be an `extern "C" fn(u64) -> !` (it should SYS_EXIT at the end).
    pub fn spawn_on_stack(f: extern "C" fn(u64) -> !, stack_top: u64, arg: u64) -> Option<usize> {
        e::thread_create(f as usize as u64, stack_top, arg)
    }

    /// Yield the current thread's CPU to the scheduler.
    pub fn yield_now() { e::yield_now(); }

    /// Block the current thread until [`unpark`] targets it. Lost-wakeup-safe:
    /// an unpark issued before this call returns it immediately. This is the
    /// primitive behind tokio's `thread::park`/`unpark`.
    pub fn park() { e::thread_park(); }

    /// Wake `tid` if parked, or latch a pending unpark for its next park().
    pub fn unpark(tid: usize) -> bool { e::thread_unpark(tid) }

    /// The id of the current thread (== its tid).
    pub fn current_id() -> usize { e::self_tid() as usize }
}
