//! The equal-priority wait of callers that have no agent of their own.
//!
//! `waiting_since` is kept per agent. A `/v1` call without an agent header
//! runs on an agent made for that call and removed after it, so its wait
//! went with it: the next call started a new quantum, and a client that
//! obeyed `Retry-After` was refused every time for as long as the residents
//! stayed (GPU run, Dec 25, 2026).
//!
//! So the pager keeps one wait per model for all of them, and each call's
//! agent takes it up. Anonymous callers cannot be told apart, so they share
//! it: whichever retries first after the quantum is the one that is placed.
//!
//! **When it ends.** A placed call clears it, as a placement clears an
//! agent's own. It also expires once no call has been refused for
//! [`EXPIRES_AFTER_QUANTA`] quanta: nobody is waiting any more, and a later,
//! unrelated call must not evict a peer on the strength of it.

use bloomery_substrate::Substrate;

use super::{Pager, PagerError};

/// Quanta without a refusal after which nobody is taken to be waiting. A
/// client that obeys the hint comes back about one quantum later; the
/// second one is for slow clients and queueing.
const EXPIRES_AFTER_QUANTA: u64 = 2;

/// The shared wait of one model's anonymous callers, by the pager's clock.
#[derive(Debug, Clone, Copy)]
pub(super) struct AnonymousWait {
    since_ms: u64,
    last_refused_ms: u64,
}

impl<S: Substrate> Pager<S> {
    /// Gives `id`, an agent just created for one anonymous call to `model`,
    /// the wait that model's earlier anonymous calls built up.
    pub(crate) fn take_up_anonymous_wait(&mut self, id: &str, model: &str) {
        let Some(wait) = self.anonymous_waits.get(model).copied() else {
            return;
        };
        let idle_ms = (self.clock)().saturating_sub(wait.last_refused_ms);
        let expires_ms = self
            .time_share_quantum_ms
            .saturating_mul(EXPIRES_AFTER_QUANTA);
        if idle_ms > expires_ms {
            self.anonymous_waits.remove(model);
            return;
        }
        self.waiting_since.insert(id.to_string(), wait.since_ms);
    }

    /// Keeps what `id`'s call did to the wait, before `id` is removed: a
    /// placed call ends it, a refused one carries it on. Any other error
    /// says nothing about room, so it leaves the wait as it was.
    pub(crate) fn keep_anonymous_wait<T>(
        &mut self,
        id: &str,
        model: &str,
        outcome: &Result<T, PagerError>,
    ) {
        match outcome {
            Ok(_) => {
                self.anonymous_waits.remove(model);
            }
            Err(PagerError::Refused { .. }) => {
                if let Some(&since_ms) = self.waiting_since.get(id) {
                    let last_refused_ms = (self.clock)();
                    self.anonymous_waits.insert(
                        model.to_string(),
                        AnonymousWait {
                            since_ms,
                            last_refused_ms,
                        },
                    );
                }
            }
            Err(_) => {}
        }
    }
}
