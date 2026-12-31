//! Reading only what is new in a `/v1` chat.
//!
//! Every chat request carries its whole conversation, and all of it but the
//! last turn was in the request before. Two things made bloomery read it all
//! again (`kvpress`, Dec 25, 2026: 130 s against 33 s for one session of
//! 8,000 tokens):
//!
//! * **A chat without an agent** got a new one for each request. The agent of
//!   a finished chat is now kept, and the next request that begins the same
//!   way goes on with it.
//! * **A chat with an agent** (`X-Bloomery-Agent`) was added to what the
//!   agent remembered, so the agent held the first turn twice after the
//!   second, and so on. A request that repeats the agent's chat now takes its
//!   place.
//!
//! **What a kept chat costs.** Nothing that anybody else wants. It holds the
//! room of its context until something needs it: it goes before any agent is
//! evicted, refused or made to wait, and before a GPU swap. It is then
//! dropped, not saved: the client has the conversation, and reading it again
//! is what every request did before.
//!
//! **Which requests repeat an agent's chat.** One of several messages, whose
//! first is the message the chat began with. A single message is a new turn
//! for the agent, as it always was: a client that lets the agent remember
//! sends just that. Anything else that the agent did in the meantime ends its
//! chat, so what it remembers from there is never replaced.

use bloomery_core::budget::Budget;
use bloomery_core::journal::AgentId;
use bloomery_substrate::contract::VerifiedReply;
use bloomery_substrate::{ChatTurn, InferOptions, Substrate};

use super::{Pager, PagerError};
use crate::agents::{Agent, AgentState, ChatSpot};

impl<S: Substrate> Pager<S> {
    /// How many finished chats are kept at most, 0 for none. `main.rs` wires
    /// `config.kept_chats` in; a pager nobody told keeps none.
    pub fn set_kept_chats(&mut self, most: usize) {
        self.kept_chats = most;
    }

    /// An agent that keeps a chat with `model`, to render a prompt with while
    /// nobody knows yet which agent the prompt is for.
    pub(crate) fn any_kept_chat(&self, model: &str) -> Option<AgentId> {
        let mut kept = self.table.iter();
        kept.find(|a| a.kept_chat && a.model == model)
            .map(|a| a.id.clone())
    }

    /// Takes the kept chat that `prompt` goes on with, for a request that
    /// brings no agent. It is that request's agent then, as good as new.
    ///
    /// The one that saves the most reading, if at least half of what it holds
    /// serves again: another chat that merely opens with the same words gets
    /// an agent of its own, and this one may live to see its next turn.
    pub(crate) fn take_kept_chat(
        &mut self,
        model: &str,
        prompt: &str,
        max_tokens: u32,
    ) -> Option<AgentId> {
        // What would keep a new agent out keeps this one out as well.
        self.admit(model).ok()?;
        let fits = |a: &Agent| {
            let AgentState::Resident { ctx } = a.state else {
                return None;
            };
            let same = self.substrate.shared_prefix(ctx, prompt)?;
            let needed = (same.prompt as u64).saturating_add(u64::from(max_tokens));
            (needed <= u64::from(a.window.tokens) && same.shared * 2 >= same.held.max(1))
                .then_some(same.shared)
        };
        let (_, id) = self
            .table
            .iter()
            .filter(|a| a.kept_chat && a.model == model)
            .filter_map(|a| Some((fits(a)?, a.id.clone())))
            .max()?;
        let budget = Budget::new(self.default_budget_tokens);
        let agent = self.table.get_mut(&id)?;
        agent.kept_chat = false;
        agent.budget = budget;
        Some(id)
    }

    /// [`Self::infer_with`] for a chat of `turns`, which `prompt` renders
    /// whole. Of what the agent holds already, nothing is read again.
    pub(crate) fn infer_chat(
        &mut self,
        id: &str,
        prompt: &str,
        turns: &[ChatTurn<'_>],
        mut opts: InferOptions<'_>,
    ) -> Result<VerifiedReply, PagerError> {
        self.refuse_on_task(id)?;
        let Some(first) = turns.first() else {
            return self.infer_with(id, prompt, opts);
        };
        if self.substrate.can_replace() {
            opts.replaces_from = self.table.get(id).and_then(|agent| {
                let spot = agent.chat.as_ref();
                spot.filter(|spot| turns.len() > 1 && is_first(spot, first))
                    .map(|spot| spot.from)
            });
        }
        let spot = ChatSpot {
            from: 0,
            first_role: first.role.to_string(),
            first_content: first.content.to_string(),
        };
        self.infer_from(id, prompt, opts, Some(spot))
    }

    /// [`Self::infer_chat`] for the agent of a request that brought none:
    /// all it holds is the chat, so `prompt` always replaces it.
    pub(crate) fn infer_own_chat(
        &mut self,
        id: &str,
        prompt: &str,
        mut opts: InferOptions<'_>,
    ) -> Result<VerifiedReply, PagerError> {
        opts.replaces_from = self.substrate.can_replace().then_some(0);
        self.infer_with(id, prompt, opts)
    }

    /// Lets go of the agent of a request that brought none: keeps its chat if
    /// the next turn can use it, and removes it otherwise.
    pub(crate) fn finish_own_chat(&mut self, id: &str) -> Result<(), PagerError> {
        let is_useful = self.kept_chats > 0
            && self.table.get(id).is_some_and(|a| match a.state {
                AgentState::Resident { ctx } => {
                    a.holds_memory && self.substrate.shared_prefix(ctx, "").is_some()
                }
                _ => false,
            });
        if !is_useful {
            return self.remove_agent(id, "ephemeral cleanup");
        }
        while self.table.iter().filter(|a| a.kept_chat).count() >= self.kept_chats {
            self.drop_oldest_kept_chat("newer chats are kept")?;
        }
        self.waiting_since.remove(id);
        if let Some(agent) = self.table.get_mut(id) {
            agent.kept_chat = true;
        }
        Ok(())
    }

    /// Drops the kept chat that was used longest ago. Returns whether there
    /// was one.
    pub(super) fn drop_oldest_kept_chat(&mut self, why: &str) -> Result<bool, PagerError> {
        let used = |id: &str| self.last_use.get(id).copied().unwrap_or(0);
        let kept = self.table.iter().filter(|a| a.kept_chat);
        let Some((_, id)) = kept.map(|a| (used(&a.id), a.id.clone())).min() else {
            return Ok(false);
        };
        self.remove_agent(&id, &format!("a finished chat was kept until now: {why}"))?;
        Ok(true)
    }

    /// Drops them all. Returns whether there was one.
    pub(super) fn drop_kept_chats(&mut self, why: &str) -> Result<bool, PagerError> {
        let mut dropped = false;
        while self.drop_oldest_kept_chat(why)? {
            dropped = true;
        }
        Ok(dropped)
    }
}

fn is_first(spot: &ChatSpot, turn: &ChatTurn<'_>) -> bool {
    spot.first_role == turn.role && spot.first_content == turn.content
}
