//! Who is waiting on the pager, and which requests are answered away from the
//! workers.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::WORKER_COUNT;
use crate::pager::StatusBoard;

/// What lets `GET /status` answer while inference holds the pager's lock.
///
/// Two things kept `/status` waiting under load (kvpress, Dec 25, 2026: one
/// gap of 7 minutes). The handler took the pager's lock, which a generation
/// holds throughout; `board` fixes that half (see [`StatusBoard`]). And
/// every worker could be parked on that same lock, leaving none to accept
/// the `/status` request at all; `pager_waiters` fixes that half: a request
/// that would park the last free worker on the pager runs on a thread of its
/// own instead, so one worker is always left to take the next request.
#[derive(Clone)]
pub(super) struct StatusLane {
    pub(super) board: Option<Arc<StatusBoard>>,
    /// Workers currently inside a dispatch that may wait on the pager.
    pub(super) pager_waiters: Arc<AtomicUsize>,
    /// Requests being answered on threads of their own, which a stopping
    /// daemon cannot join.
    pub(super) detached: Arc<AtomicUsize>,
}

impl StatusLane {
    /// Answers a request on a thread of its own.
    pub(super) fn detach(&self, answer: impl FnOnce() + Send + 'static) {
        struct Leave(Arc<AtomicUsize>);
        impl Drop for Leave {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.detached.fetch_add(1, Ordering::SeqCst);
        let leave = Leave(Arc::clone(&self.detached));
        std::thread::spawn(move || {
            let _leave = leave;
            answer();
        });
    }
}

/// Counts a worker as waiting on the pager for as long as it lives, so a
/// panicking dispatch cannot leave the count high.
pub(super) struct WaiterGuard<'a> {
    count: &'a AtomicUsize,
    /// How many workers were waiting when this one joined, itself included.
    /// Read in the same step that joins: workers that looked first and joined
    /// after could all see a free worker, and all park.
    place: usize,
}

impl<'a> WaiterGuard<'a> {
    pub(super) fn enter(count: &'a AtomicUsize) -> Self {
        let place = count.fetch_add(1, Ordering::SeqCst) + 1;
        WaiterGuard { count, place }
    }

    /// Whether parking this worker too would leave none to take requests.
    pub(super) fn is_last_worker(&self) -> bool {
        self.place >= WORKER_COUNT
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Workers that arrive together must not all find a free worker. When
    /// looking and joining were two steps, four could, and then nothing
    /// answered `/status` until the pager was free again.
    #[test]
    fn workers_that_arrive_together_never_all_park() {
        for _ in 0..200 {
            let count = AtomicUsize::new(0);
            let start = std::sync::Barrier::new(WORKER_COUNT);
            let parked: usize = std::thread::scope(|s| {
                let workers: Vec<_> = (0..WORKER_COUNT)
                    .map(|_| {
                        s.spawn(|| {
                            start.wait();
                            let guard = WaiterGuard::enter(&count);
                            // Everyone has joined before anyone leaves.
                            start.wait();
                            usize::from(!guard.is_last_worker())
                        })
                    })
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).sum()
            });
            assert_eq!(parked, WORKER_COUNT - 1);
            assert_eq!(count.load(Ordering::SeqCst), 0);
        }
    }
}
