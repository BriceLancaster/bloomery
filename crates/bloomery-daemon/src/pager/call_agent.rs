//! The agent made for one anonymous `/v1` call.
//!
//! It is placed at once and removed after the call, so its window can be
//! sized to the card as it is now. A created agent keeps its window for
//! life, so that one still ignores other models (CARRIED-DEBT.md, item 7).
//!
//! **Beside the agents.** The window used to be all that the card could give
//! with every agent evicted. One idle agent of the same priority was then
//! enough to have a chat of a few words refused until the time-share evicted
//! it, 30 s later (GPU run, Dec 31, 2026: 498 of 572 chats). Now a chat that
//! fits beside the agents on the card gets the room beside them, and disturbs
//! nobody. Only one that needs more asks for theirs.

use bloomery_core::geometry::Window;
use bloomery_substrate::{ChatTurn, KvCacheType, Substrate};

use super::idle_models::total_bytes;
use super::{AgentInfo, Pager, PagerError};

/// Tokens beyond the count that a window just large enough has to spare, plus
/// an eighth: a count made before the chat is rendered is an estimate.
const SPARE_TOKENS: u64 = 64;

/// The window one call asks for: all the card gives beside `leave` bytes,
/// or less.
struct Room {
    leave: u64,
    cap: Option<u32>,
}

impl<S: Substrate> Pager<S> {
    /// Creates an agent for a single call, a chat of `turns` that asks for up
    /// to `max_tokens` more, with a window that leaves alone what the chat
    /// does not need ([`Self::room_for_call`]): a window that counts on room
    /// that placement cannot make can only be refused.
    ///
    /// When the other weights leave room for no window at all, the usual one
    /// is used: the refusal is then about room, which unloading a model
    /// cures, and not about a prompt too long for a window of zero.
    pub(crate) fn create_call_agent(
        &mut self,
        model: &str,
        priority: u8,
        budget_tokens: u64,
        turns: &[ChatTurn<'_>],
        max_tokens: u32,
    ) -> Result<AgentInfo, PagerError> {
        let Room { leave, cap } = self.room_for_call(model, priority, turns, max_tokens)?;
        let info = self.create_agent_beside(model, priority, cap, budget_tokens, None, leave)?;
        if let Some(agent) = self.table.get_mut(&info.id) {
            agent.one_call = true;
        }
        Ok(info)
    }

    /// The window that [`Self::create_call_agent`] would give such a call.
    pub(super) fn call_window(
        &mut self,
        model: &str,
        priority: u8,
        turns: &[ChatTurn<'_>],
        max_tokens: u32,
    ) -> Result<Window, PagerError> {
        let Room { leave, cap } = self.room_for_call(model, priority, turns, max_tokens)?;
        let kv = self.models.get(model).map(|m| m.kv_cache_default);
        self.window_beside(model, kv.unwrap_or(KvCacheType::F16), cap, leave)
    }

    /// What the call leaves alone: the agents on the card and the weights of
    /// other models, else the agents and the models that somebody uses. In
    /// each case the window is as large as fits, or just large enough where
    /// only that fits: a context's charge beyond its KV cache is known better
    /// for a small window (`pager::measured`).
    ///
    /// A chat too long for either is planned as if no agent were there, since
    /// placement may evict them, now or once their turn is over.
    fn room_for_call(
        &mut self,
        model: &str,
        priority: u8,
        turns: &[ChatTurn<'_>],
        max_tokens: u32,
    ) -> Result<Room, PagerError> {
        let (own, kv) = match self.models.get(model) {
            Some(m) if m.handle.is_some() => (m.effective_weights_bytes(), m.kv_cache_default),
            Some(m) => (0, m.kv_cache_default),
            None => (0, KvCacheType::F16),
        };
        let others = self.loaded_weights_bytes().saturating_sub(own);
        let idle = total_bytes(&self.idle_models(model, priority, &self.scheduling_residents()));
        let in_use = others.saturating_sub(idle);
        // A kept chat gives way to anyone (`pager::reuse`).
        let agents = self.table.residents().iter().fold(0u64, |sum, r| {
            match self.table.get(&r.id).is_some_and(|a| a.kept_chat) {
                true => sum,
                false => sum.saturating_add(r.kv_bytes),
            }
        });
        let needed = self.most_tokens(model, turns) + u64::from(max_tokens);
        let snug = needed
            .saturating_add(needed / 8)
            .saturating_add(SPARE_TOKENS);
        let snug = u32::try_from(snug).unwrap_or(u32::MAX);
        for weights in [others, in_use] {
            let leave = weights.saturating_add(agents);
            for (cap, enough) in [(None, needed), (Some(snug), u64::from(snug))] {
                let window = self.window_beside(model, kv, cap, leave)?;
                if u64::from(window.tokens) >= enough {
                    return Ok(Room { leave, cap });
                }
            }
        }
        let beside = u64::from(self.window_beside(model, kv, None, others)?.tokens);
        let leave = if beside >= needed { others } else { in_use };
        Ok(Room { leave, cap: None })
    }
}
