//! Stopping on SIGTERM or Ctrl-C.
//!
//! A running reply is finished and sent, a task is cancelled (nobody could
//! ask for its result any more), every agent is saved for the next
//! start (`pager::persist`), and Basalt gets its session slots back. A daemon
//! killed on the way loses no agent: the next start reads its tokens.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use bloomery_substrate::Substrate;

use crate::http::ServerHandle;
use crate::pager::Pager;

/// How long a stop waits for replies. systemd kills a service 90 seconds
/// after asking it to stop, and the clean-up has to come before that.
const STOP_WAIT: Duration = Duration::from_secs(75);

static STOP: AtomicBool = AtomicBool::new(false);

/// Only async-signal-safe work: an atomic store, and `signal`, which gives
/// the signal its default effect back so that asking twice stops at once.
extern "C" fn on_signal(signal: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
    // SAFETY: `signal` is async-signal-safe, and SIG_DFL is a valid handler.
    unsafe {
        libc::signal(signal, libc::SIG_DFL);
    }
}

/// Serves until a signal asks the process to stop, then stops it cleanly.
/// SIGHUP keeps its effect, so `nohup` keeps working.
pub fn run_until_stopped<S: Substrate>(handle: ServerHandle, pager: &Mutex<Pager<S>>) -> ! {
    // SAFETY: `on_signal` has the signature `signal` expects and does only
    // async-signal-safe work.
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
    }
    while !STOP.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("bloomery-daemon: stopping once the running replies are finished");
    if !stop(&handle, pager, Instant::now() + STOP_WAIT) {
        eprintln!("bloomery-daemon: stopping with a reply unfinished");
    }
    std::process::exit(0)
}

/// Finishes the requests already taken, ends the tasks and closes the substrate, by
/// `deadline`. Says whether both were done.
///
/// The start-up checks hold the pager with no request open, so the lock is
/// waited for on its own.
pub fn stop<S: Substrate>(
    handle: &ServerHandle,
    pager: &Mutex<Pager<S>>,
    deadline: Instant,
) -> bool {
    let drained = handle.drain(deadline);
    loop {
        match pager.try_lock() {
            Ok(mut pager) => {
                pager.close();
                return drained;
            }
            Err(TryLockError::Poisoned(poisoned)) => {
                poisoned.into_inner().close();
                return drained;
            }
            Err(TryLockError::WouldBlock) if Instant::now() >= deadline => return false,
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
}
