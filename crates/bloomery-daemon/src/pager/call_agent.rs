//! The agent made for one anonymous `/v1` call.
//!
//! It is placed at once and removed after the call, so its window can be
//! sized to the card as it is now. A created agent keeps its window for
//! life, so that one still ignores other models (CARRIED-DEBT.md, item 7).

use bloomery_substrate::Substrate;

use super::{AgentInfo, Pager, PagerError};

impl<S: Substrate> Pager<S> {
    /// Creates an agent for a single call, with a window that leaves other
    /// loaded models their weights: placement never evicts weights, so a
    /// window that counts on their room can only be refused.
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
    ) -> Result<AgentInfo, PagerError> {
        let own_loaded = self
            .models
            .get(model)
            .filter(|m| m.handle.is_some())
            .map_or(0, |m| m.effective_weights_bytes());
        let others = self.loaded_weights_bytes().saturating_sub(own_loaded);
        let info = self.create_agent_beside(model, priority, None, budget_tokens, None, others)?;
        if let Some(agent) = self.table.get_mut(&info.id) {
            agent.one_call = true;
        }
        Ok(info)
    }
}
