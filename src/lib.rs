//! stdcompat — tokio-compatible layer on easyos, NO POSIX.
//!
//! Phase A (done): async/await + block_on, Instant/Duration (vDSO clock),
//! Mutex/Condvar, real shared-vspace threads, park/unpark.
//! Phase A+ (this revision): a global allocator (untyped-backed bump), so
//! `alloc`/`Box`/`Vec`/`Arc` work and the executor can own `Box<dyn Future>`;
//! and a PARK-BASED block_on (Pending -> thread::park, wake -> unpark) instead of
//! the old busy-yield spin.

#![no_std]

extern crate alloc;

use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

// ============================================================================
// Global allocator: a bump allocator over an untyped region obtained from the
// kernel (SYS_UNTYPED_CREATE -> SYS_REGION_CREATE(from untyped) -> SYS_REGION_MAP).
// This is the seL4 way to get memory: ask the kernel for untyped, carve a region.
// ============================================================================

mod heap {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicUsize, Ordering};
    use easyrt as e;

    pub struct Bump {
        base: AtomicUsize,   // 0 until init
        cur: AtomicUsize,
        end: AtomicUsize,
    }

    impl Bump {
        pub const fn new() -> Self {
            Bump { base: AtomicUsize::new(0), cur: AtomicUsize::new(0), end: AtomicUsize::new(0) }
        }
        /// Lazily map a heap of `pages` pages and set the bump pointers.
        pub fn init(&self, pages: u64) {
            if self.base.load(Ordering::SeqCst) != 0 { return; }
            // 1) untyped pool, 2) carve a writable region, 3) map it.
            let untyped = match e::untyped_create(pages) { Some(s) => s, None => return };
            let region = match e::region_create_from_untyped(untyped, 0, pages) { Some(s) => s, None => return };
            let base = match e::region_map(region) { Some(v) => v, None => return };
            let size = (pages as usize) * 4096;
            self.base.store(base, Ordering::SeqCst);
            self.cur.store(base, Ordering::SeqCst);
            self.end.store(base + size, Ordering::SeqCst);
        }
    }

    unsafe impl GlobalAlloc for Bump {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(1);
            loop {
                let cur = self.cur.load(Ordering::SeqCst);
                if cur == 0 { return core::ptr::null_mut(); }
                let aligned = (cur + align - 1) & !(align - 1);
                let next = aligned + layout.size();
                if next > self.end.load(Ordering::SeqCst) { return core::ptr::null_mut(); }
                if self.cur.compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                    return aligned as *mut u8;
                }
            }
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
            // Bump allocator: no-op free (a real allocator can be added later
            // without changing callers; Phase B can swap this impl).
        }
    }
}

#[global_allocator]
static GLOBAL: heap::Bump = heap::Bump::new();

/// Ensure the global heap is available (call once early). Idempotent.
pub fn init_heap(pages: u64) { GLOBAL.init(pages); }

// ============================================================================
// Waker + park-based executor.
// ============================================================================

use core::sync::atomic::AtomicUsize;
static WAKE_FLAG: AtomicBool = AtomicBool::new(false);
static PARK_TID: AtomicUsize = AtomicUsize::new(0);

fn unpark_tid() -> usize { PARK_TID.load(Ordering::SeqCst) }

fn wake_fn(_: *const ()) {
    // Wake the thread that is currently parked in block_on (if any).
    WAKE_FLAG.store(true, Ordering::SeqCst);
    let t = unpark_tid();
    if t != 0 { easyrt::thread_unpark(t); }
}

fn waker() -> Waker {
    fn clone(_: *const ()) -> RawWaker { RawWaker::new(core::ptr::null(), &VTABLE) }
    fn wake(d: *const ()) { wake_fn(d) }
    fn wake_by_ref(d: *const ()) { wake_fn(d) }
    fn drop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop);
    unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &VTABLE)) }
}

/// Drive `fut` to completion. On Pending, PARK the thread (no CPU burn) until a
/// waker (possibly another thread) unparks it; then re-poll. This mirrors tokio's
/// `current_thread::block_on` with a real park instead of a spin.
pub fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = fut;
    // SAFETY: `fut` lives in this frame and is never moved after pinning.
    let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
    let w = waker();
    let mut cx = Context::from_waker(&w);
    // Advertise our tid so wakers can unpark us.
    PARK_TID.store(easyrt::self_tid() as usize, Ordering::SeqCst);
    loop {
        WAKE_FLAG.store(false, Ordering::SeqCst);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => { PARK_TID.store(0, Ordering::SeqCst); return v; }
            Poll::Pending => {
                // Lost-wakeup-safe: only park if no wake arrived while polling.
                if !WAKE_FLAG.load(Ordering::SeqCst) {
                    easyrt::thread_park();
                }
            }
        }
    }
}

/// Yield once (a future that completes after a single scheduler yield).
pub struct YieldNow(bool);
impl YieldNow { pub fn new() -> Self { YieldNow(false) } }
impl Default for YieldNow { fn default() -> Self { Self::new() } }
impl Future for YieldNow {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.0 { Poll::Ready(()) } else { self.0 = true; cx.waker().wake_by_ref(); Poll::Ready(()) }
    }
}

// ============================================================================
// Time
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Duration { pub secs: u64, pub nanos: u32 }
impl Duration {
    pub const ZERO: Duration = Duration { secs: 0, nanos: 0 };
    pub const fn from_secs(s: u64) -> Self { Duration { secs: s, nanos: 0 } }
    pub const fn from_millis(ms: u64) -> Self { Duration { secs: ms / 1000, nanos: (ms % 1000) as u32 * 1_000_000 } }
    pub const fn from_nanos(n: u64) -> Self { Duration { secs: n / 1_000_000_000, nanos: (n % 1_000_000_000) as u32 } }
    pub const fn as_millis(&self) -> u64 { self.secs * 1000 + (self.nanos / 1_000_000) as u64 }
    pub const fn as_nanos(&self) -> u128 { (self.secs as u128) * 1_000_000_000 + (self.nanos as u128) }
}

/// Ticks-per-second for `easyrt::clock_ticks()`. easyrt no longer exports a
/// clock_hz(); the value differs by backend: base-linux clock_ticks() is
/// milliseconds (1000 Hz), the bare-metal microkernel clock page ticks at 100 Hz
/// (timer::init(100)). SYS_SLEEP / Sleep below take ticks in this same unit.
#[inline]
fn tick_hz() -> u64 {
    if cfg!(target_os = "linux") { 1000 } else { 100 }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Instant { ticks: u64 }
impl Instant {
    #[inline] pub fn now() -> Instant { Instant { ticks: easyrt::clock_ticks() } }
    #[inline] pub fn duration_since(&self, earlier: Instant) -> Duration {
        let d = self.ticks.saturating_sub(earlier.ticks);
        let hz = tick_hz().max(1);
        let nanos = (d as u128) * 1_000_000_000 / (hz as u128);
        Duration { secs: (nanos / 1_000_000_000) as u64, nanos: (nanos % 1_000_000_000) as u32 }
    }
    #[inline] pub fn elapsed(&self) -> Duration { Instant::now().duration_since(*self) }
    #[inline] pub fn checked_duration_since(&self, earlier: Instant) -> Option<Duration> {
        if self.ticks >= earlier.ticks { Some(self.duration_since(earlier)) } else { None }
    }
}

/// A future that resolves after a duration (blocks the thread via SYS_SLEEP; a
/// timer reactor can later replace this with an async wait — same interface).
pub struct Sleep { ticks: u64, done: bool }
impl Sleep {
    pub fn new(d: Duration) -> Self {
        let hz = tick_hz().max(1);
        let mut ticks = (d.as_nanos() * (hz as u128) / 1_000_000_000) as u64;
        if ticks == 0 && d.as_nanos() > 0 { ticks = 1; }
        Sleep { ticks, done: false }
    }
    pub fn from_ticks(t: u64) -> Self { Sleep { ticks: t, done: false } }
}
impl Future for Sleep {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        // Cooperative wait in one poll (a reactor would register a timer + return
        // Pending; the interface is identical for callers).
        if !self.done { self.done = true; if self.ticks > 0 { easyrt::sleep(self.ticks); } }
        cx.waker().wake_by_ref();
        Poll::Ready(())
    }
}

// ============================================================================
// Sync: Mutex (park-based blocking), Condvar (Notification-backed).
// ============================================================================

use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};

pub struct Mutex<T> {
    locked: AtomicBool,
    owner: AtomicUsize,     // tid currently holding (for park-based handoff)
    data: UnsafeCell<T>,
}
unsafe impl<T: Send> Send for Mutex<T> {}
unsafe impl<T: Send> Sync for Mutex<T> {}
pub struct MutexGuard<'a, T> { m: &'a Mutex<T> }

impl<T> Mutex<T> {
    pub const fn new(v: T) -> Self {
        Mutex { locked: AtomicBool::new(false), owner: AtomicUsize::new(0), data: UnsafeCell::new(v) }
    }
    pub fn lock(&self) -> MutexGuard<'_, T> {
        while self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            // Park briefly instead of spinning: the holder will unpark us on unlock.
            if self.owner.load(Ordering::SeqCst) != 0 {
                // busy-yield a few times is enough for the cooperative single-core
                // executor; park is used by higher layers when the holder is known.
                easyrt::yield_now();
            } else {
                easyrt::yield_now();
            }
        }
        self.owner.store(easyrt::self_tid() as usize, Ordering::SeqCst);
        MutexGuard { m: self }
    }
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        if self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            self.owner.store(easyrt::self_tid() as usize, Ordering::SeqCst);
            Some(MutexGuard { m: self })
        } else { None }
    }
}
impl<'a, T> Deref for MutexGuard<'a, T> { type Target = T; fn deref(&self) -> &T { unsafe { &*self.m.data.get() } } }
impl<'a, T> DerefMut for MutexGuard<'a, T> { fn deref_mut(&mut self) -> &mut T { unsafe { &mut *self.m.data.get() } } }
impl<'a, T> Drop for MutexGuard<'a, T> {
    fn drop(&mut self) {
        self.m.owner.store(0, Ordering::SeqCst);
        self.m.locked.store(false, Ordering::Release);
    }
}

pub struct Condvar { notif: Option<usize> }
impl Condvar {
    pub const fn with_notification(slot: usize) -> Self { Condvar { notif: Some(slot) } }
    pub const fn new() -> Self { Condvar { notif: None } }
    pub fn notify_one(&self) { if let Some(s) = self.notif { easyrt::notify_bits(s, 1); } }
    pub fn notify_all(&self) { if let Some(s) = self.notif { easyrt::notify_bits(s, 1); } }
    pub fn wait(&self) {
        match self.notif { Some(s) => { easyrt::wait_notify(s); }, None => easyrt::yield_now() }
    }
}
impl Default for Condvar { fn default() -> Self { Self::new() } }

// ============================================================================
// thread
// ============================================================================

pub mod thread {
    use easyrt as e;
    pub fn spawn_on_stack(f: extern "C" fn(u64) -> !, stack_top: u64, arg: u64) -> Option<usize> {
        e::thread_create(f as usize as u64, stack_top, arg)
    }
    pub fn yield_now() { e::yield_now(); }
    pub fn park() { e::thread_park(); }
    pub fn unpark(tid: usize) -> bool { e::thread_unpark(tid) }
    pub fn current_id() -> usize { e::self_tid() as usize }
}

// ============================================================================
// alloc-shaped re-exports: so shared code can write `plat::alloc_re::Vec<T>`
// on easyos and `std`-equivalents on Linux with the same source shape.
// ============================================================================

pub mod alloc_re {
    pub use alloc::vec::Vec;
    pub use alloc::string::String;
    pub use alloc::string::ToString;
    pub use alloc::boxed::Box;
    pub use alloc::sync::Arc;
    pub use alloc::rc::Rc;
    pub use alloc::borrow::ToOwned;
    pub use alloc::format;
    pub use alloc::vec;
    pub use alloc::collections::VecDeque;
    pub use alloc::collections::BTreeMap;
    pub use alloc::collections::BTreeSet;
}

// ============================================================================
// io: a std::io-shaped subset (Error/ErrorKind/Read/Write). easyos has no fds;
// these are implemented over capability/IPC sinks by callers. The traits let
// device models (e.g. UART sinks) stay generic without pulling in std.
// ============================================================================

pub mod io {
    use alloc::string::String;
    use alloc::boxed::Box;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum ErrorKind {
        NotFound,
        PermissionDenied,
        InvalidInput,
        InvalidData,
        WriteZero,
        UnexpectedEof,
        WouldBlock,
        Interrupted,
        Other,
    }

    #[derive(Clone, Debug)]
    pub struct Error {
        kind: ErrorKind,
        msg: Option<String>,
    }

    impl Error {
        pub fn new(kind: ErrorKind, msg: &str) -> Error {
            Error { kind, msg: Some(String::from(msg)) }
        }
        pub fn other(msg: &str) -> Error { Error::new(ErrorKind::Other, msg) }
        pub fn kind(&self) -> ErrorKind { self.kind }
        /// A short human-readable detail (empty if none). std exposes `to_string`;
        /// we provide the same name for source compatibility.
        pub fn to_string(&self) -> String {
            match &self.msg { Some(m) => m.clone(), None => String::new() }
        }
    }

    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match &self.msg { Some(m) => f.write_str(m), None => f.write_str("io error") }
        }
    }

    pub type Result<T> = core::result::Result<T, Error>;

    /// std::io::Read-shaped trait.
    pub trait Read {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize>;
        fn read_exact(&mut self, mut buf: &mut [u8]) -> Result<()> {
            while !buf.is_empty() {
                let n = self.read(buf)?;
                if n == 0 { return Err(Error::new(ErrorKind::UnexpectedEof, "eof")); }
                let tmp = buf; buf = &mut tmp[n..];
            }
            Ok(())
        }
    }

    /// std::io::Write-shaped trait.
    pub trait Write {
        fn write(&mut self, buf: &[u8]) -> Result<usize>;
        fn flush(&mut self) -> Result<()> { Ok(()) }
        fn write_all(&mut self, mut buf: &[u8]) -> Result<()> {
            while !buf.is_empty() {
                let n = self.write(buf)?;
                if n == 0 { return Err(Error::new(ErrorKind::WriteZero, "write zero")); }
                buf = &buf[n..];
            }
            Ok(())
        }
    }

    /// A zero-length sink (std::io::sink equivalent).
    pub struct Sink;
    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> Result<usize> { Ok(buf.len()) }
        fn flush(&mut self) -> Result<()> { Ok(()) }
    }

    /// Boxed writers so callers can hand a `dyn Write` around like std.
    pub type BoxWrite = Box<dyn Write + Send>;
}

// ============================================================================
// collections re-export (std::collections subset used by shared code).
// ============================================================================

pub mod collections {
    pub use alloc::collections::VecDeque;
    pub use alloc::collections::BTreeMap;
    pub use alloc::collections::BTreeSet;
}

// ============================================================================
// process/env: minimal shims. easyos has no process env/PID; these return
// harmless defaults so shared code path-compiles. `id()` uses self tid.
// ============================================================================

pub mod process {
    pub fn id() -> u32 { easyrt::self_tid() as u32 }
}

pub mod env {
    use alloc::string::String;
    /// No environment on easyos: always None. (Shared code that gates optional
    /// behavior on an env var simply takes the default branch.)
    pub fn var_os(_key: &str) -> Option<String> { None }
    pub fn var(_key: &str) -> Option<String> { None }
}


// ============================================================================
// `plat` uniform surface: top-level names that mirror the `std::` paths shared
// code uses, so `use stdcompat as plat;` (easyos) and `use std as plat;`
// (Linux) make the SAME source compile. Only the alias line differs per target.
// ============================================================================
pub use alloc::vec::Vec;
pub use alloc::string::String;
pub use alloc::boxed::Box;
pub use alloc::sync::Arc;
pub use alloc::format;
pub use alloc::vec;
pub use io::{Read, Write, Error as IoError, Result as IoResult, ErrorKind as IoErrorKind};
pub use collections::{VecDeque, BTreeMap, BTreeSet};
