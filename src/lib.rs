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
