//! Looking after agents: when each was last used, more budget, and which
//! ones nobody uses any more.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bloomery_core::budget::Budget;
use bloomery_substrate::Substrate;

use super::journal as jrnl;
use super::{Pager, PagerError};
use crate::agents::Agent;

/// Seconds since the epoch.
pub(super) fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.unwrap_or(Duration::ZERO).as_secs()
}

/// An agent that nobody used for a while.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct UnusedAgent {
    pub id: String,
    pub model: String,
    pub unused_secs: u64,
}

impl<S: Substrate> Pager<S> {
    pub(super) fn mark_used(&mut self, id: &str) {
        if let Some(agent) = self.table.get_mut(id) {
            agent.last_used = now();
        }
    }

    /// Grants `id` another `tokens`, and returns its budget. A running task
    /// of it can spend them from its next turn on.
    pub fn top_up_budget(&mut self, id: &str, tokens: u64) -> Result<Budget, PagerError> {
        let Some(agent) = self.table.get_mut(id).filter(|a| is_somebodys(a)) else {
            return Err(PagerError::UnknownAgent(id.to_string()));
        };
        agent.budget.top_up(tokens);
        let budget = agent.budget.clone();
        jrnl::budget_raised(&mut self.journal, id, tokens, budget.granted())?;
        self.remember(id);
        Ok(budget)
    }

    /// The agents that nobody used for `at_least` seconds, longest first. Not
    /// the ones a task has, nor those `/v1` made for itself.
    pub fn unused_agents(&self, at_least: u64) -> Vec<UnusedAgent> {
        let now = now();
        let mut unused: Vec<_> = self
            .table
            .iter()
            .filter(|a| is_somebodys(a) && a.on_task.strong_count() == 0)
            .map(|a| UnusedAgent {
                id: a.id.clone(),
                model: a.model.clone(),
                unused_secs: now.saturating_sub(a.last_used),
            })
            .filter(|a| a.unused_secs >= at_least)
            .collect();
        unused.sort_by(|a, b| (b.unused_secs, &a.id).cmp(&(a.unused_secs, &b.id)));
        unused
    }

    /// Makes `id` look unused for `secs`, for tests that cannot wait.
    #[cfg(any(test, feature = "test-support"))]
    pub fn age_agent(&mut self, id: &str, secs: u64) {
        if let Some(agent) = self.table.get_mut(id) {
            agent.last_used = agent.last_used.saturating_sub(secs);
        }
    }
}

/// Whether a client made this agent and may ask for it.
fn is_somebodys(agent: &Agent) -> bool {
    !agent.one_call && !agent.kept_chat
}
