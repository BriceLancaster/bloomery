//! The agent made for one anonymous `/v1` call.
//!
//! It is placed at once and removed after the call, so its window can be
//! sized to the card as it is now. A created agent keeps its window for
//! life, so that one still ignores other models (CARRIED-DEBT.md, item 7).

use bloomery_substrate::{ChatTurn, Substrate};

use super::{AgentInfo, Pager, PagerError};

impl<S: Substrate> Pager<S> {
    /// Creates an agent for a single call, a chat of `turns` that asks for up
    /// to `max_tokens` more, with a window that leaves other loaded models
    /// their weights ([`Self::weights_to_leave`]): a window that counts on
    /// room that placement cannot make can only be refused.
    ///
    /// Resident agents are not subtracted, because placement may evict them.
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
        let others = self.weights_to_leave(model, priority, turns, max_tokens)?;
        let info = self.create_agent_beside(model, priority, None, budget_tokens, None, others)?;
        if let Some(agent) = self.table.get_mut(&info.id) {
            agent.one_call = true;
        }
        Ok(info)
    }
}
