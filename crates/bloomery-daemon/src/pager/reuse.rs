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
//! evicted, refused or made to wait, and before a GPU swap.
//!
//! **Where it goes.** To RAM, as an agent's context does, and its next turn
//! loads it from there. A chat's window is as large as the card allows, so the
//! next chat nearly always needs its room, and it used to be dropped: four
//! chats of 8,600 tokens in turns were read again each time, in 2.5 s where
//! llama.cpp's own server, which saves them, took 0.4 (GPU run, Dec 31, 2026).
//! It shares the RAM of the agents' images (`image_ram_mib`) and comes second
//! there too: it takes only what they leave, never pushes one of them to the
//! disk, and is dropped before one has to go. With a folder set for them, chats
//! wait there instead (`pager::chat_disk`). When one is dropped, the client still has the conversation, and
//! reading it again is what every request did before.
//!
//! A model with a running state has its chats dropped at once: an image does
//! not hold the state set aside for going back. So do an unload, for those on
//! the card, and a swap and the end of the daemon, for all.
//!
//! **Which requests repeat an agent's chat.** One of several messages, whose
//! first is the message the chat began with. A single message is a new turn
//! for the agent, as it always was: a client that lets the agent remember
//! sends just that. Anything else that the agent did in the meantime ends its
//! chat, so what it remembers from there is never replaced.

use std::time::Instant;

use bloomery_core::budget::Budget;
use bloomery_core::journal::{AgentId, PagerOpKind};
use bloomery_substrate::contract::VerifiedReply;
use bloomery_substrate::{ChatTurn, InferOptions, Substrate};

use super::journal as jrnl;
use super::{Pager, PagerError};
use crate::agents::{Agent, AgentState, ChatSpot};

impl<S: Substrate> Pager<S> {
    /// How many finished chats are kept at most, 0 for none. `main.rs` wires
    /// `config.kept_chats` in; a pager nobody told keeps none.
    pub fn set_kept_chats(&mut self, most: usize) {
        self.kept_chats = most;
    }

    /// An agent that keeps a chat with `model`, to render a prompt with while
    /// nobody knows yet which agent the prompt is for. None while the model
    /// is not loaded: nothing can be rendered then.
    pub(crate) fn any_kept_chat(&self, model: &str) -> Option<AgentId> {
        self.models.get(model)?.handle?;
        let mut kept = self.table.iter();
        kept.find(|a| a.kept_chat && a.model == model)
            .map(|a| a.id.clone())
    }

    /// Takes the kept chat that `prompt`, rendered from `turns`, goes on with,
    /// for a request that brings no agent. It is that request's agent then, as
    /// good as new.
    ///
    /// The one that saves the most reading, if at least half of what it holds
    /// serves again: another chat that merely opens with the same words gets
    /// an agent of its own, and this one may live to see its next turn.
    pub(crate) fn take_kept_chat(
        &mut self,
        model: &str,
        prompt: &str,
        turns: &[ChatTurn<'_>],
        max_tokens: u32,
    ) -> Option<AgentId> {
        // What would keep a new agent out keeps this one out as well.
        self.admit(model).ok()?;
        // One off the card has no window to keep to: it gets the one that a new
        // agent would get now.
        let priority = self.default_priority;
        let window = self.call_window(model, priority, turns, max_tokens).ok()?;
        let handle = self.models.get(model)?.handle?;
        let fits = |a: &Agent| {
            let (same, tokens) = match a.state {
                AgentState::Resident { ctx } => {
                    (self.substrate.shared_prefix(ctx, prompt)?, a.window.tokens)
                }
                _ => {
                    let held = self.images.tokens(&a.id)?;
                    let same = self.substrate.shared_prefix_of(handle, held, prompt)?;
                    (same, window.tokens)
                }
            };
            let needed = (same.prompt as u64).saturating_add(u64::from(max_tokens));
            (needed <= u64::from(tokens) && same.shared * 2 >= same.held.max(1))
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
        if !matches!(agent.state, AgentState::Resident { .. }) {
            let kv = agent.kv_cache;
            agent.priority = priority;
            // `place` adds what a context takes beside it.
            let kv_bytes = self.kv_reservation_bytes(model, kv, window.tokens);
            if let Some(agent) = self.table.get_mut(&id) {
                agent.window = window;
                agent.kv_bytes = kv_bytes;
            }
            self.take_up_anonymous_wait(&id, model);
        }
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
        if !opts.is_stopped() {
            self.load_kept_chat(id)?;
        }
        self.infer_with(id, prompt, opts)
    }

    /// Loads a waiting chat that a request took. Only a refusal, for want of
    /// room, is passed on: whatever else goes wrong costs the chat its image,
    /// and it is read again.
    fn load_kept_chat(&mut self, id: &str) -> Result<(), PagerError> {
        let waits = |a: &Agent| matches!(a.state, AgentState::Suspended);
        if !self.table.get(id).is_some_and(waits) {
            return Ok(());
        }
        match self.ensure_resident(id) {
            // Without the list of what it holds, nothing could be replaced.
            Ok(ctx) if self.substrate.context_tokens(ctx).is_some() => return Ok(()),
            Ok(_) => self.destroy_context(id)?,
            Err(e @ PagerError::Refused { .. }) => return Err(e),
            Err(_) => {}
        }
        self.images.drop_image(id);
        if let Some(agent) = self.table.get_mut(id) {
            agent.state = AgentState::Fresh;
            agent.holds_memory = false;
            agent.memory_lost = false;
        }
        Ok(())
    }

    /// Lets go of the agent of a request that brought none: keeps its chat if
    /// the next turn can use it, and removes it otherwise.
    pub(crate) fn finish_own_chat(&mut self, id: &str) -> Result<(), PagerError> {
        let is_useful = self.kept_chats > 0
            && self.table.get(id).is_some_and(|a| match a.state {
                AgentState::Resident { ctx } => {
                    a.holds_memory && self.substrate.shared_prefix(ctx, "").is_some()
                }
                // It waited, and the request that took it found no room.
                _ => self.images.tokens(id).is_some(),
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

    /// The kept chat that was used longest ago, of those that `which` takes.
    fn oldest_kept_chat(&self, which: impl Fn(&Agent) -> bool) -> Option<AgentId> {
        let used = |id: &str| self.last_use.get(id).copied().unwrap_or(0);
        let kept = self.table.iter().filter(|a| a.kept_chat && which(a));
        kept.map(|a| (used(&a.id), a.id.clone()))
            .min()
            .map(|(_, id)| id)
    }

    /// Drops the kept chat that was used longest ago. Returns whether there
    /// was one.
    fn drop_oldest_kept_chat(&mut self, why: &str) -> Result<bool, PagerError> {
        let Some(id) = self.oldest_kept_chat(|_| true) else {
            return Ok(false);
        };
        self.drop_kept_chat(&id, why)?;
        Ok(true)
    }

    fn drop_kept_chat(&mut self, id: &str, why: &str) -> Result<(), PagerError> {
        self.remove_agent(id, &format!("a finished chat was kept until now: {why}"))
    }

    /// Takes the kept chat that was used longest ago off the card: to where
    /// chats wait, or away where that has no room for it or would not help its
    /// next turn. Returns whether there was one.
    pub(super) fn move_oldest_kept_chat(&mut self) -> Result<bool, PagerError> {
        let on_card = |a: &Agent| matches!(a.state, AgentState::Resident { .. });
        let Some(id) = self.oldest_kept_chat(on_card) else {
            return Ok(false);
        };
        if self.save_kept_chat(&id)? {
            self.destroy_context(&id)?;
        } else {
            self.drop_kept_chat(&id, "its room is needed")?;
        }
        Ok(true)
    }

    /// Saves kept chat `id`, which is on the card, in RAM or in the folder for
    /// chats. `false`, and nothing done to the chat, where that cannot be or
    /// is of no use.
    fn save_kept_chat(&mut self, id: &str) -> Result<bool, PagerError> {
        let Some((ctx, model, kv)) = self.table.get(id).and_then(|a| match a.state {
            AgentState::Resident { ctx } => Some((ctx, a.model.clone(), a.kv_cache)),
            _ => None,
        }) else {
            return Ok(false);
        };
        let Some(entry) = self.models.get(&model) else {
            return Ok(false);
        };
        let (handle, digest) = (entry.handle, entry.digest.clone());
        let Some(tokens) = self.substrate.context_tokens(ctx).filter(|tokens| {
            handle.is_some_and(|h| self.substrate.shared_prefix_of(h, tokens, "").is_some())
        }) else {
            return Ok(false);
        };
        let about = (tokens.len() as u64).saturating_mul(entry.kv_per_token_for(kv));
        if self.chat_disk.is_some() {
            return self.save_chat_to_disk(id, ctx, &model, &digest, tokens, about);
        }
        // Saving takes a moment, so not without a chance that it fits.
        let chats: u64 = self
            .table
            .iter()
            .filter(|a| a.kept_chat)
            .map(|a| self.images.len_in_ram(&a.id))
            .sum();
        if about > self.images.ram_left().saturating_add(chats) {
            return Ok(false);
        }
        let started = Instant::now();
        let Ok(image) = self.substrate.save_state(ctx) else {
            return Ok(false);
        };
        let len = image.len() as u64;
        while len > self.images.ram_left() {
            if !self.drop_oldest_chat_in_ram()? {
                return Ok(false);
            }
        }
        self.images.put_ram(id, &digest, image);
        self.images.put_tokens(id, &digest, Some(tokens));
        let took = started.elapsed();
        jrnl::pager_op(
            &mut self.journal,
            id,
            PagerOpKind::EvictSave,
            len,
            took,
            "ram",
        )?;
        Ok(true)
    }

    /// Drops the kept chat in RAM that was used longest ago. Returns whether
    /// there was one.
    pub(super) fn drop_oldest_chat_in_ram(&mut self) -> Result<bool, PagerError> {
        // With a folder for them, no chat is in RAM.
        if self.chat_disk.is_some() {
            return Ok(false);
        }
        self.drop_oldest_waiting_chat("the RAM for saved images is full")
    }

    /// Drops the kept chat off the card that was used longest ago. Returns
    /// whether there was one.
    pub(super) fn drop_oldest_waiting_chat(&mut self, why: &str) -> Result<bool, PagerError> {
        let waits = |a: &Agent| matches!(a.state, AgentState::Suspended);
        let Some(id) = self.oldest_kept_chat(waits) else {
            return Ok(false);
        };
        self.drop_kept_chat(&id, why)?;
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
