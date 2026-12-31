//! Unloading a model nobody is using, to make room for one that is asked for.
//!
//! Evicting agents gives back only their contexts. The weights of every model
//! that was ever used stayed on the card until someone called `/unload`, so a
//! model that did not fit beside them was refused for good.
//!
//! **The rule** (`unload_idle_models`, on in the daemon): when evicting agents
//! is not enough to place a request, idle models go too, as few as it takes.
//! If unloading one of them is enough, the least recently used such one goes,
//! and otherwise they go in that order. If all of them together would not be
//! enough, none is touched and the request is refused as before.
//!
//! **Idle** is a loaded model without a resident agent that the request could
//! not evict anyway, by the planner's own rule: a strictly lower priority. An
//! agent of the same priority keeps its model, however long it waits.
//!
//! **Never unloaded here:** a `pinned` model, one that a swap candidate's
//! probe is measuring, and weights that another process holds (Basalt's). A
//! probe does not make others unload either: it runs for minutes, and the
//! model it would displace is the one in use.

use bloomery_core::scheduler::Resident;
use bloomery_substrate::{ChatTurn, KvCacheType, Substrate};

use super::journal as jrnl;
use super::{Pager, PagerError};

/// A model that may be unloaded, and what that gives back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IdleModel {
    pub(super) name: String,
    pub(super) weights_bytes: u64,
}

/// Bytes per token that no ordinary text falls below, for a prompt no
/// tokenizer can count yet: English and code run at 3 to 5.
const FEWEST_BYTES_PER_TOKEN: u64 = 3;

/// What a chat format adds to each message, generously.
const TOKENS_PER_TURN: u64 = 16;

impl<S: Substrate> Pager<S> {
    /// Whether idle models are unloaded to make room (see the module doc).
    /// Off in a pager nobody configured; `main.rs` wires
    /// `config.unload_idle_models`.
    pub fn set_unload_idle_models(&mut self, on: bool) {
        self.unload_idle_models = on;
    }

    /// Keeps `model` loaded once it is, whoever needs the room. Only
    /// `/unload` and a GPU swap still unload it.
    pub fn set_model_pinned(&mut self, model: &str, pinned: bool) -> Result<(), PagerError> {
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.pinned = pinned;
        Ok(())
    }

    /// `model` was used just now.
    pub(super) fn touch_model(&mut self, model: &str) {
        let now = (self.clock)();
        if let Some(entry) = self.models.get_mut(model) {
            entry.last_use_ms = now;
        }
    }

    /// The models that a request at `priority` for `wanted` may unload, the
    /// least recently used first.
    pub(super) fn idle_models(
        &self,
        wanted: &str,
        priority: u8,
        residents: &[Resident],
    ) -> Vec<IdleModel> {
        let probes = self.models.get(wanted).is_some_and(|m| m.probe_window);
        if !self.unload_idle_models || !self.substrate.weights_in_process() || probes {
            return Vec::new();
        }
        let in_use = |model: &str| {
            residents.iter().any(|r| {
                let agent = self.table.get(&r.id);
                // A kept chat gives way to anyone (`pager::reuse`).
                (r.busy || r.priority >= priority)
                    && agent.is_some_and(|a| a.model == model && !a.kept_chat)
            })
        };
        let mut idle: Vec<(u64, IdleModel)> = self
            .models
            .iter()
            .filter(|(name, m)| {
                m.handle.is_some()
                    && !m.pinned
                    && !m.probe_window
                    && name.as_str() != wanted
                    && !in_use(name)
            })
            .map(|(name, m)| {
                let model = IdleModel {
                    name: name.clone(),
                    weights_bytes: m.effective_weights_bytes(),
                };
                (m.last_use_ms, model)
            })
            .collect();
        idle.sort_by(|(a_use, a), (b_use, b)| a_use.cmp(b_use).then_with(|| a.name.cmp(&b.name)));
        idle.into_iter().map(|(_, model)| model).collect()
    }

    /// Unloads one of `idle` for agent `id`, which needs `missing` more bytes
    /// than evicting agents can give it. Returns whether one went; the caller
    /// plans again then. A model that will not unload is said and left alone.
    pub(super) fn unload_idle_model(
        &mut self,
        id: &str,
        idle: &[IdleModel],
        missing: u64,
    ) -> Result<bool, PagerError> {
        if total_bytes(idle) < missing {
            return Ok(false);
        }
        let Some(victim) = idle
            .iter()
            .find(|m| m.weights_bytes >= missing)
            .or(idle.first())
        else {
            return Ok(false);
        };
        let decision = format!("unload_idle_model({})", victim.name);
        jrnl::scheduler_decision(&mut self.journal, id, &decision, &[])?;
        if let Err(e) = self.unload_model(&victim.name) {
            let reason = format!("idle model {} could not be unloaded: {e}", victim.name);
            jrnl::degraded(&mut self.journal, reason)?;
            return Ok(false);
        }
        Ok(true)
    }

    /// How much of the card the agent of one `/v1` call on `model` leaves to
    /// other loaded models. All they hold, so that two models that fit beside
    /// each other stay loaded, unless this chat may then be too long for its
    /// window: idle models are not counted in that case, and make room.
    pub(super) fn weights_to_leave(
        &mut self,
        model: &str,
        priority: u8,
        turns: &[ChatTurn<'_>],
        max_tokens: u32,
    ) -> Result<u64, PagerError> {
        let own = self
            .models
            .get(model)
            .filter(|m| m.handle.is_some())
            .map_or(0, |m| m.effective_weights_bytes());
        let others = self.loaded_weights_bytes().saturating_sub(own);
        let idle = total_bytes(&self.idle_models(model, priority, &self.scheduling_residents()));
        if idle == 0 {
            return Ok(others);
        }
        let kv = self
            .models
            .get(model)
            .map_or(KvCacheType::F16, |m| m.kv_cache_default);
        let beside = self.window_now(model, kv, None, others)?.tokens;
        let needed = self.most_tokens(model, turns) + u64::from(max_tokens);
        Ok(if u64::from(beside) >= needed {
            others
        } else {
            others.saturating_sub(idle)
        })
    }

    /// More tokens than `turns` will be, or their number where the model is
    /// loaded and can count.
    fn most_tokens(&self, model: &str, turns: &[ChatTurn<'_>]) -> u64 {
        let handle = self.models.get(model).and_then(|m| m.handle);
        turns
            .iter()
            .map(|turn| {
                let counted = handle
                    .and_then(|h| self.substrate.count_tokens(h, turn.content).ok().flatten());
                TOKENS_PER_TURN
                    + counted.map_or(
                        (turn.content.len() as u64).div_ceil(FEWEST_BYTES_PER_TOKEN),
                        u64::from,
                    )
            })
            .sum()
    }
}

pub(super) fn total_bytes(idle: &[IdleModel]) -> u64 {
    idle.iter()
        .fold(0, |sum, m| sum.saturating_add(m.weights_bytes))
}
