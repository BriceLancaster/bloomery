//! What happens to an agent whose context vanished with its engine.
//!
//! A Basalt session lives in the engine process. When the engine crashes, or
//! a GPU swap stops it, every resident agent's memory is gone without the
//! pager having saved an image.
//!
//! Where the substrate keeps a list of the tokens each context held
//! (`Substrate::context_tokens`), nothing is lost: the list goes where the
//! token log of an image goes, and the agent's next context reads it again.
//! That takes as long as a prompt of that length, and nobody has to be told.
//!
//! The rest is about an agent without such a list. The standing ruling is that a *restore* that
//! fails is a cold start, never an error (CARRIED-DEBT.md, "State restore
//! failures"). A lost context is the one exception, amended on 2026-12-26:
//! nothing was wrong with an image, the conversation simply is not there any
//! more, and answering from an empty context would look like a working agent
//! that forgot everything.
//!
//! So the loss is said exactly once. The agent's next request is refused with
//! [`PagerError::AgentMemoryLost`], and the one after it starts empty. The
//! agent keeps its id, window and budget throughout, and its reservation is
//! free from the moment the loss is noticed.

use bloomery_core::journal::AgentId;
use bloomery_substrate::{CtxHandle, Substrate, SubstrateError, SESSION_GONE};

use super::error::substrate_msg;
use super::journal as jrnl;
use super::{Pager, PagerError};
use crate::agents::AgentState;

/// True when `e` says that the context itself is gone, not just the call.
pub(super) fn is_context_gone(e: &SubstrateError) -> bool {
    substrate_msg(e).contains(SESSION_GONE)
}

impl<S: Substrate> Pager<S> {
    /// Records that `id`'s context is gone and frees its reservation. A
    /// conversation in it is kept as its tokens. Without them the agent is
    /// owed one refusal ([`Self::refuse_lost_memory`]).
    ///
    /// Returns whether a conversation was lost. A context that never finished
    /// an inference or restored an image held nothing, so there is nothing to
    /// tell its client.
    pub(super) fn lose_context(&mut self, id: &str, why: &str) -> Result<bool, PagerError> {
        let lost = self.let_go_of_dead(id, why);
        self.remember(id);
        lost
    }

    fn let_go_of_dead(&mut self, id: &str, why: &str) -> Result<bool, PagerError> {
        let Some(agent) = self.table.get_mut(id) else {
            return Err(PagerError::UnknownAgent(id.to_string()));
        };
        let AgentState::Resident { ctx } = agent.state else {
            return Ok(false);
        };
        if let Some(count) = self.keep_tokens(id, ctx) {
            // Only bookkeeping, as below.
            let _ = self.substrate.destroy_context(ctx);
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "context of {id} is gone ({why}); nothing is lost: its next context reads \
                     its {count} tokens again"
                ),
            )?;
            return Ok(false);
        }
        let agent = self.table.get_mut(id).expect("found above");
        agent.state = AgentState::Fresh;
        let lost = std::mem::take(&mut agent.holds_memory);
        agent.memory_lost |= lost;
        // Only bookkeeping: the backend has said that the context is gone.
        let _ = self.substrate.destroy_context(ctx);
        let then = if lost {
            "its memory is lost: the next request is refused once, then it starts empty"
        } else {
            "it held no conversation yet, so nothing is lost"
        };
        jrnl::degraded(
            &mut self.journal,
            format!("context of {id} is gone ({why}); {then}"),
        )?;
        Ok(lost)
    }

    /// Keeps the conversation in `ctx`, the context of the resident agent
    /// `id`, as its tokens, and marks the agent suspended. Returns how many
    /// they are, or `None` when the substrate has no list of them. What is
    /// left to do then is to destroy the context.
    pub(super) fn keep_tokens(&mut self, id: &str, ctx: CtxHandle) -> Option<usize> {
        let tokens = self.substrate.context_tokens(ctx)?;
        let agent = self.table.get_mut(id)?;
        if tokens.is_empty() || !agent.holds_memory {
            return None;
        }
        let digest = &self.models.get(&agent.model)?.digest;
        let count = tokens.len();
        self.images.put_tokens(id, digest, Some(tokens));
        agent.only_tokens = true;
        agent.state = AgentState::Suspended;
        Some(count)
    }

    /// Records how the tokens kept by [`Self::keep_tokens`] served. Where
    /// they did not bring the conversation back, it is lost.
    pub(super) fn tokens_served(&mut self, id: &str, conversation_is_back: bool) {
        let Some(agent) = self.table.get_mut(id) else {
            return;
        };
        if std::mem::take(&mut agent.only_tokens) && !conversation_is_back {
            agent.holds_memory = false;
            agent.memory_lost = true;
        }
    }

    /// Makes `id` resident, and refuses once if that showed its conversation
    /// to be lost.
    pub(super) fn resident_with_memory(&mut self, id: &str) -> Result<CtxHandle, PagerError> {
        let ctx = self.ensure_resident(id)?;
        self.refuse_lost_memory(id)?;
        Ok(ctx)
    }

    /// Delivers the one refusal a lost conversation is owed, if any. Clears
    /// it, so the request after this one starts empty.
    pub(super) fn refuse_lost_memory(&mut self, id: &str) -> Result<(), PagerError> {
        let owed = self
            .table
            .get_mut(id)
            .is_some_and(|agent| std::mem::take(&mut agent.memory_lost));
        if owed {
            self.remember(id);
            return Err(PagerError::AgentMemoryLost(id.to_string()));
        }
        Ok(())
    }

    /// Asks the backend about every resident context and lets go of the ones
    /// it no longer has. Returns whether any reservation came free.
    ///
    /// Asked only when an agent is about to be refused or evicted for room:
    /// a swap or crash leaves *all* resident contexts dead at once, and an
    /// agent nobody talks to again would otherwise hold its reservation until
    /// the daemon restarts.
    pub(super) fn release_dead_contexts(&mut self) -> Result<bool, PagerError> {
        let mut residents: Vec<(AgentId, _)> = self
            .table
            .iter()
            .filter_map(|a| match a.state {
                AgentState::Resident { ctx } => Some((a.id.clone(), ctx)),
                _ => None,
            })
            .collect();
        residents.sort();
        let mut released = false;
        for (id, ctx) in residents {
            if !self.substrate.context_alive(ctx) {
                self.lose_context(&id, "found while making room for another agent")?;
                released = true;
            }
        }
        Ok(released)
    }
}
