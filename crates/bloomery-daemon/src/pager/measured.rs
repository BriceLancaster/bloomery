//! Measured per-context reservations: what a context really holds on the
//! device, read back from the substrate, in place of the configured
//! `ctx_overhead_mib`.
//!
//! **Why.** `ctx_overhead_mib` is a number an operator typed (default 384,
//! derived from one 2026-08-14 log). It is the term that let the 2a
//! natural-pressure run plan a sixth context where five fit, and it is
//! carried-debt's "configured, not measured" overhead. A substrate that can
//! read the device's free memory either side of a context's allocation
//! knows the real figure — KV, compute buffers and recurrent state together
//! — so the pager uses that instead wherever it has one.
//!
//! **What is measured, and when.** The reading is taken when a context is
//! created, so the *first* context of a given model and window is still
//! placed against the configured value. Every placement after it — the
//! second through sixth contexts of the 2a run, say — plans against the
//! measurement. The configured value stays as the fallback for a substrate
//! that measures nothing (`FakeSubstrate` by default, Basalt, a CPU-only
//! llama build) and for a window nothing has been measured near yet.
//!
//! **How a measurement is reused** for a window that was never measured
//! itself, per model (the compute buffers scale with the window, so this
//! assumes the extra charge never shrinks as the window grows):
//!
//! 1. a measurement at exactly this window wins;
//! 2. otherwise the measurement at the smallest larger window is an upper
//!    bound, so it is used;
//! 3. otherwise nothing measured bounds this window from above, and the
//!    charge is the configured value — or the largest smaller measurement,
//!    if that is bigger, since this window costs at least that much.
//!
//! **The floor.** A reservation never drops below the KV formula. A reading
//! under it means part of the cache lives in host memory (partial offload)
//! or another process freed memory during the allocation; neither is a
//! reason to plan against less than the formula says.

use std::collections::BTreeMap;

use bloomery_substrate::{CtxHandle, KvCacheType, Substrate};

use super::journal as jrnl;
use super::{ModelEntry, Pager, PagerError};

/// Per-model measured charges beyond the KV cache, keyed by KV element type
/// and window tokens. The type is part of the key because llama.cpp's
/// compute buffers differ between an f16 and a quantized cache.
pub(super) type MeasuredExtra = BTreeMap<(KvCacheType, u32), u64>;

impl ModelEntry {
    /// The per-context charge beyond the KV cache for a `window`-token
    /// context, by the module doc's three rules. `configured` is the
    /// fallback (`ctx_overhead_mib` plus this model's recurrent state).
    pub(super) fn ctx_extra_bytes(&self, kv: KvCacheType, window: u32, configured: u64) -> u64 {
        if let Some(&exact) = self.measured_extra.get(&(kv, window)) {
            return exact;
        }
        if let Some((_, &upper)) = self
            .measured_extra
            .range((kv, window)..=(kv, u32::MAX))
            .next()
        {
            return upper;
        }
        let lower = self
            .measured_extra
            .range((kv, 0)..(kv, window))
            .next_back()
            .map_or(0, |(_, &bytes)| bytes);
        configured.max(lower)
    }
}

impl<S: Substrate> Pager<S> {
    /// The configured per-context charge for `model`: `ctx_overhead_mib`
    /// plus its recurrent state. What every reservation used before
    /// measurement, and still the fallback.
    pub(super) fn configured_ctx_extra(&self, model: &str) -> u64 {
        self.models.get(model).map_or(self.ctx_overhead_bytes, |e| {
            self.ctx_overhead_bytes
                .saturating_add(e.recurrent_state_bytes())
        })
    }

    /// The charge beyond the KV cache a `window`-token context of `model`
    /// is planned against — measured where possible (module doc).
    pub(crate) fn ctx_extra_bytes(&self, model: &str, kv: KvCacheType, window: u32) -> u64 {
        let configured = self.configured_ctx_extra(model);
        self.models
            .get(model)
            .map_or(configured, |e| e.ctx_extra_bytes(kv, window, configured))
    }

    /// Re-derives a non-resident agent's reservation from the newest
    /// measurements before it is placed.
    ///
    /// An agent's reservation is fixed for as long as it is resident (a
    /// placement decision that read it must not see it move), but a
    /// suspended or fresh agent holds nothing yet, so it can pick up what a
    /// sibling's context taught the pager since it was created.
    pub(super) fn refresh_reservation(&mut self, id: &str) {
        let Some(agent) = self.table.get(id) else {
            return;
        };
        if matches!(agent.state, crate::agents::AgentState::Resident { .. }) {
            return;
        }
        let extra = self.ctx_extra_bytes(&agent.model, agent.kv_cache, agent.window.tokens);
        let reserved = agent.kv_bytes.saturating_add(extra);
        if let Some(agent) = self.table.get_mut(id) {
            agent.reserved_bytes = reserved;
        }
    }

    /// Reads what `ctx` (just created for `id`) took on the device and, when
    /// the substrate measured it, makes that the agent's reservation and
    /// remembers it for the model's later contexts. Journaled every time.
    ///
    /// Nothing happens when the substrate measured nothing: the configured
    /// charge simply stands, as it always has.
    pub(super) fn record_context_measurement(
        &mut self,
        id: &str,
        ctx: CtxHandle,
    ) -> Result<(), PagerError> {
        let Some(measured) = self.substrate.context_device_bytes(ctx) else {
            return Ok(());
        };
        let Some(agent) = self.table.get_mut(id) else {
            return Err(PagerError::UnknownAgent(id.to_string()));
        };
        let reserved_before = agent.reserved_bytes;
        let kv_bytes = agent.kv_bytes;
        let window = agent.window.tokens;
        let kv = agent.kv_cache;
        let model = agent.model.clone();
        let reserved = measured.max(kv_bytes);
        agent.reserved_bytes = reserved;
        if let Some(entry) = self.models.get_mut(&model) {
            entry
                .measured_extra
                .insert((kv, window), reserved.saturating_sub(kv_bytes));
        }
        jrnl::reservation_measured(
            &mut self.journal,
            id,
            &model,
            window,
            measured,
            kv_bytes,
            reserved_before,
            reserved,
        )
    }
}
