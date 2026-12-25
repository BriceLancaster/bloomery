//! Timed priority: an agent's KV keeps its priority for a set time after its
//! last use, then the priority lapses.
//!
//! **Why.** Agents pause between inferences — most of all while a tool call
//! runs. Two things can take a pausing agent's context today: the
//! equal-priority time-share after `time_share_quantum_secs` (30 s by
//! default, shorter than many tool calls), and nothing ever: an idle agent at
//! a high priority holds its VRAM for good, however long ago it last ran.
//! TensorRT-LLM's KV retention config and SGLang's priority eviction solve
//! the same pair with one idea — a priority that holds for a duration — and
//! this is that idea in bloomery's terms.
//!
//! **The rule** (off unless `priority_hold_secs` is configured):
//!
//! * For `hold` after an agent's last use (its placement, or its last
//!   completed inference — the pager's `last_use` clock), it is **held**: it
//!   plans at its own priority, and the equal-priority time-share never
//!   picks it as a victim, so a tool call that outlasts the quantum does not
//!   cost it its context.
//! * After that, its priority **lapses** to `priority_after_hold` (default
//!   0) for eviction purposes, so new work of any higher priority can take
//!   its room. Its own priority is unchanged — the next placement or
//!   inference starts a fresh hold — and so is the `priority` it reports.
//! * A strictly higher-priority request can still evict a held agent, as
//!   today: holding keeps a priority, it does not raise one.
//!
//! Every reading goes through the pager's one clock, so the rule stays
//! deterministic and replayable under a fake clock, like the time-share.

use bloomery_core::scheduler::Resident;
use bloomery_substrate::Substrate;

use super::Pager;

/// Timed-priority settings — see the module doc.
#[derive(Debug, Clone, Copy)]
pub(super) struct PriorityHold {
    pub(super) hold_ms: u64,
    pub(super) after_hold: u8,
}

impl<S: Substrate> Pager<S> {
    /// Turns timed priority on (`Some(hold_ms)`) or off (`None`, the
    /// default: priorities never lapse). `after_hold` is the priority an
    /// agent's KV falls to once its hold runs out. `main.rs` wires this from
    /// `config.priority_hold_secs` / `config.priority_after_hold`.
    pub fn set_priority_hold(&mut self, hold_ms: Option<u64>, after_hold: u8) {
        self.priority_hold = hold_ms.map(|hold_ms| PriorityHold {
            hold_ms,
            after_hold,
        });
    }

    /// Whether `id` is inside its hold right now. Always false when timed
    /// priority is off — the time-share then behaves exactly as before.
    pub(super) fn is_held(&self, id: &str) -> bool {
        let Some(hold) = self.priority_hold else {
            return false;
        };
        let now = (self.clock)();
        let last = self.last_use.get(id).copied().unwrap_or(0);
        now.saturating_sub(last) < hold.hold_ms
    }

    /// How long `id` stays held, or `None` when it is not held (or timed
    /// priority is off).
    pub(super) fn hold_left_ms(&self, id: &str) -> Option<u64> {
        let hold = self.priority_hold?;
        let now = (self.clock)();
        let last = self.last_use.get(id).copied().unwrap_or(0);
        hold.hold_ms
            .checked_sub(now.saturating_sub(last))
            .filter(|left| *left > 0)
    }

    /// The priority `id`'s KV is planned at: its own while held (or when
    /// timed priority is off), `after_hold` — never higher than its own —
    /// once the hold has run out.
    pub(crate) fn effective_priority(&self, id: &str, priority: u8) -> u8 {
        match self.priority_hold {
            Some(hold) if !self.is_held(id) => priority.min(hold.after_hold),
            _ => priority,
        }
    }

    /// The residents the planner sees, with each one's priority as it stands
    /// at this instant.
    pub(super) fn scheduling_residents(&self) -> Vec<Resident> {
        let mut residents = self.table.residents();
        for r in &mut residents {
            r.priority = self.effective_priority(&r.id, r.priority);
        }
        residents
    }
}
