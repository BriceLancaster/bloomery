//! When the pager says that VRAM is unmeasured.
//!
//! Unmeasured VRAM caps residency at one agent, and the journal has to show
//! every time that happened. It used to say it once per boot: a flag set on
//! the first unmeasured reading and never cleared, so a later stretch at the
//! cap (an `nvidia-smi` that failed during a swap, say) left no row at all,
//! and nothing showed how long the first one lasted.
//!
//! The rule now, for each probe:
//!
//! * the first unmeasured reading of a **stretch** is said, in the same
//!   sentence as always;
//! * a measured reading ends the stretch, so the next unmeasured one is said
//!   again as a new stretch;
//! * a stretch that goes on is said again at most once per
//!   [`REMIND_EVERY_MS`] of the pager's clock, with how many placements ran
//!   at the cap since it was last said — rate-limited, so a box with no
//!   probe at all doesn't drown its own journal in the same sentence.

/// How often a stretch that goes on is said again.
pub(super) const REMIND_EVERY_MS: u64 = 10 * 60 * 1000;

/// One probe's unmeasured stretch, by the pager's clock.
#[derive(Debug, Default)]
pub(super) struct UnmeasuredLog {
    in_stretch: bool,
    last_said_ms: u64,
    since_said: u64,
}

/// What to journal for one unmeasured reading.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Say {
    /// Nothing: said recently enough.
    Nothing,
    /// A new stretch began.
    Started,
    /// The stretch goes on; this many earlier readings were not said.
    StillUnmeasured { unsaid: u64 },
}

impl UnmeasuredLog {
    /// Records an unmeasured reading at `now_ms`.
    pub(super) fn unmeasured(&mut self, now_ms: u64) -> Say {
        if !self.in_stretch {
            self.in_stretch = true;
            self.last_said_ms = now_ms;
            self.since_said = 0;
            return Say::Started;
        }
        if now_ms.saturating_sub(self.last_said_ms) >= REMIND_EVERY_MS {
            let unsaid = self.since_said;
            self.last_said_ms = now_ms;
            self.since_said = 0;
            return Say::StillUnmeasured { unsaid };
        }
        self.since_said += 1;
        Say::Nothing
    }

    /// Records a measured reading: any stretch is over.
    pub(super) fn measured(&mut self) {
        self.in_stretch = false;
    }

    /// The sentence to journal for `say` about `what` ("vram" or
    /// "external vram"), or `None` for [`Say::Nothing`].
    pub(super) fn sentence(what: &str, say: &Say) -> Option<String> {
        match say {
            Say::Nothing => None,
            Say::Started => Some(format!("{what} unmeasured; residency capped at 1 agent")),
            Say::StillUnmeasured { unsaid } => Some(format!(
                "{what} still unmeasured; residency capped at 1 agent ({unsaid} more \
                 unmeasured readings since this was last said)"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_is_said_when_it_starts_and_again_after_it_ends() {
        let mut log = UnmeasuredLog::default();
        assert_eq!(log.unmeasured(0), Say::Started);
        assert_eq!(log.unmeasured(1_000), Say::Nothing);
        log.measured();
        assert_eq!(log.unmeasured(2_000), Say::Started);
    }

    #[test]
    fn a_long_stretch_is_said_again_at_most_once_per_interval() {
        let mut log = UnmeasuredLog::default();
        assert_eq!(log.unmeasured(0), Say::Started);
        assert_eq!(log.unmeasured(1), Say::Nothing);
        assert_eq!(log.unmeasured(2), Say::Nothing);
        assert_eq!(
            log.unmeasured(REMIND_EVERY_MS),
            Say::StillUnmeasured { unsaid: 2 }
        );
        assert_eq!(log.unmeasured(REMIND_EVERY_MS + 1), Say::Nothing);
    }
}
