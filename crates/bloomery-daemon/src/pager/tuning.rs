//! Per-model tuning overrides (Task 3, spec §2-§4): the `n_gpu_layers`
//! override and the declared weights-VRAM ceiling that make qwen3.8:27b's
//! partial offload placeable. Split out of `pager.rs` for the same reason
//! `codec_gate.rs` is — `pager.rs` sits right under its 800-line house cap,
//! so new logic gets its own submodule rather than growing the file it
//! would otherwise share.
//!
//! **One value, everywhere (spec §3).** [`ModelEntry::effective_weights_bytes`]
//! is the single source of truth — `min(declared, meta.weights_bytes)`,
//! declared absent -> `meta.weights_bytes` — read at all four charge sites:
//! `loaded_weights_bytes` (`paging.rs`, the supply side of the reservation
//! budget), `place`'s demand term (`paging.rs`), `create_agent`'s
//! `GeometryInput.weights_bytes` (`pager.rs`), and the `/status` sum, which
//! reads `loaded_weights_bytes` and so inherits this for free. This is
//! exactly the shape Task 1 gave `ctx_overhead_bytes`: one field, one
//! method, every consumer reads through it, so a wiring gap at any one of
//! the four sites cannot silently let placement and geometry drift apart
//! again — the exact bug class carried-debt item 7 was.

use bloomery_core::geometry::q8_0_kv_per_token;
use bloomery_substrate::{KvCacheType, Substrate};

use crate::config::EnvelopeLens;

use super::{ModelEntry, PagerError};

impl ModelEntry {
    /// The Task 3 accounting rule (spec §3): `min(declared, weights_bytes)`,
    /// declared absent -> the file's own measured `weights_bytes`. The ONE
    /// effective-weights number every charge site reads — see the module
    /// doc comment for the four call sites this must reach.
    pub(crate) fn effective_weights_bytes(&self) -> u64 {
        match self.weights_vram_bytes {
            Some(declared) => declared.min(self.meta.weights_bytes),
            None => self.meta.weights_bytes,
        }
    }

    /// `Some(file_bytes)` exactly when [`Self::effective_weights_bytes`]
    /// is reading out the DECLARED number (`declared <= weights_bytes` —
    /// the clamp did not have to act), paired with the file's own measured
    /// value for a refusal string's `file … B` clause.
    ///
    /// `None` when there is no override, or the clamp fell back to the
    /// file's own value (`declared > weights_bytes`): the printed number in
    /// that case IS the measured file value, and spec §3 is explicit that
    /// a declared number must never read as a measured one — so a measured
    /// one must equally never be mislabeled as declared here.
    pub(crate) fn declared_weights_label(&self) -> Option<u64> {
        self.weights_vram_bytes
            .filter(|&declared| declared <= self.meta.weights_bytes)
            .map(|_| self.meta.weights_bytes)
    }

    /// Part B (spec §10 addendum): the declared `kv_per_token_bytes`
    /// override when present, else the GGUF-derived `kv_per_token` — the ONE
    /// effective per-token KV figure every charge site reads (see this
    /// module's doc comment for the parallel with
    /// [`Self::effective_weights_bytes`]).
    ///
    /// **Deliberately unclamped**, unlike [`Self::effective_weights_bytes`]:
    /// a declared value is a *measured* override for geometries the formula
    /// does not model; since turn 5 the formula itself counts only attention
    /// layers (`GgufMeta::attention_layers`), so the override is no longer
    /// needed for Qwen3.5/3.6 hybrids. A declared value LARGER than the
    /// GGUF-derived figure is allowed too (extra conservative, never an OOM
    /// direction). Declaring too small IS the OOM direction — the window law
    /// would grant tokens whose real KV exceeds VRAM — so this never
    /// second-guesses the declared number the way the weights charge does.
    pub(crate) fn effective_kv_per_token(&self) -> u64 {
        self.kv_per_token_bytes.unwrap_or(self.kv_per_token)
    }

    /// [`Self::effective_kv_per_token`] — an f16 figure — at element type
    /// `kv`. q8_0 scales it by 34/64 (`geometry::q8_0_kv_per_token`), so a
    /// declared override is scaled the same way the GGUF formula is.
    pub(crate) fn kv_per_token_for(&self, kv: KvCacheType) -> u64 {
        match kv {
            KvCacheType::F16 => self.effective_kv_per_token(),
            KvCacheType::Q8_0 => q8_0_kv_per_token(self.effective_kv_per_token()),
        }
    }

    /// Per-context recurrent-state charge (turn-5 spec §2) — a GGUF-derived
    /// constant, never overridden: the override story is `kv_per_token_bytes`'s.
    pub(crate) fn recurrent_state_bytes(&self) -> u64 {
        self.meta.recurrent_state_bytes
    }
}

impl<S: Substrate> crate::pager::Pager<S> {
    /// Sets `model`'s per-model tuning overrides (spec §2's `Tuned` config
    /// shape): an `n_gpu_layers` that wins over the pager-global default
    /// ([`Pager::set_n_gpu_layers`]) at `model_handle`'s `load_model` call,
    /// and a declared `weights_vram_bytes` ceiling that becomes the
    /// effective weights charge everywhere via
    /// [`ModelEntry::effective_weights_bytes`].
    ///
    /// `main.rs` is the only caller and converts `ModelSpec::weights_vram_mib`
    /// to bytes itself (`saturating_mul(1024 * 1024)`) before calling this —
    /// the pager speaks bytes only, exactly like every other VRAM setter on
    /// this type ([`Pager::set_overhead_bytes`], [`Pager::set_ctx_overhead_bytes`]).
    ///
    /// `None` for either argument means "no override": the pager-global
    /// `n_gpu_layers` default, and the file's full measured `weights_bytes`
    /// — today's behavior, unchanged. `UnknownModel` if `model` was never
    /// registered.
    pub fn set_model_tuning(
        &mut self,
        model: &str,
        n_gpu_layers: Option<u32>,
        weights_vram_bytes: Option<u64>,
    ) -> Result<(), PagerError> {
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.n_gpu_layers_override = n_gpu_layers;
        entry.weights_vram_bytes = weights_vram_bytes;
        Ok(())
    }

    /// Sets `model`'s task-loop prompt envelope
    /// (`docs/superpowers/evidence/2026-08-15-g4-protocol.md` §10/§11,
    /// Amendments 2 and 3). A sibling setter to [`Pager::set_model_tuning`]
    /// rather than a third parameter on it — same reasoning as that
    /// method's original `set_think_preseed` sibling: `set_model_tuning`
    /// already has eight call sites across this crate's test suite
    /// (`pager_weights_test.rs`) that pass exactly two tuning arguments, and
    /// a third positional argument there would silently reorder or break
    /// every one of them for a value that is conceptually independent
    /// (task-loop presentation, not VRAM accounting) — a dedicated setter is
    /// the smaller diff.
    ///
    /// `main.rs` is the only production caller, wiring
    /// `ModelSpec::envelope_lens()` in alongside `set_model_tuning`.
    /// `UnknownModel` if `model` was never registered.
    pub fn set_model_envelope(
        &mut self,
        model: &str,
        envelope: EnvelopeLens,
    ) -> Result<(), PagerError> {
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.envelope = envelope;
        Ok(())
    }

    /// `model`'s configured task-loop envelope — `EnvelopeLens::V1` for an
    /// unknown model, matching every other per-model accessor's
    /// fail-closed-to-default collapse (`model_patch_codec`,
    /// `model_mutating_verbs`).
    pub fn model_envelope(&self, model: &str) -> EnvelopeLens {
        self.models
            .get(model)
            .map(|entry| entry.envelope)
            .unwrap_or_default()
    }

    /// What the engine itself can hold, whatever the card's memory allows:
    /// `slots` contexts at once, each of up to `window` tokens. `None` is no
    /// such limit, which is llama.cpp: it makes contexts until memory runs
    /// out. Pager-wide, because one Basalt serves one model.
    ///
    /// Basalt takes both when it starts. Past either, it refuses to create a
    /// session, and a client saw a 500 for a request that only had to wait
    /// its turn (`paging::place`) or ask for less.
    pub fn set_engine_limits(&mut self, slots: Option<u32>, window: Option<u32>) {
        self.engine_slots = slots.map(|n| n as usize);
        self.engine_window = window;
    }

    /// Sets `model`'s declared KV-per-token override in bytes (spec §10
    /// addendum). A sibling setter to [`Pager::set_model_tuning`], same
    /// arity reasoning as [`Pager::set_model_envelope`].
    ///
    /// `main.rs` is the only production caller, wiring
    /// `ModelSpec::kv_per_token_bytes()` in alongside `set_model_tuning`.
    /// `None` means no override — the GGUF-derived value, unchanged.
    /// `UnknownModel` if `model` was never registered.
    /// Replaces the GGUF-formula KV charge and recurrent-state charge with
    /// numbers measured from Basalt `/v1/native/geometry`.
    ///
    /// A declared `kv_per_token_bytes` override still wins through
    /// [`ModelEntry::effective_kv_per_token`]. `kv_bytes_per_token == 0` is
    /// refused: that would skip the VRAM term of the window law.
    pub fn apply_measured_geometry(
        &mut self,
        model: &str,
        kv_bytes_per_token: u64,
        running_bytes: u64,
    ) -> Result<(), PagerError> {
        if kv_bytes_per_token == 0 {
            return Err(PagerError::Substrate(format!(
                "model {model}: measured kv_bytes_per_token is 0"
            )));
        }
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.kv_per_token = kv_bytes_per_token;
        entry.meta.recurrent_state_bytes = running_bytes;
        Ok(())
    }

    pub fn set_kv_per_token_bytes(
        &mut self,
        model: &str,
        kv_per_token_bytes: Option<u64>,
    ) -> Result<(), PagerError> {
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.kv_per_token_bytes = kv_per_token_bytes;
        Ok(())
    }

    /// `create_agent`'s reservation-side kv charge (spec §10 addendum):
    /// `tokens * effective_kv_per_token()`, read INDEPENDENTLY of the window
    /// law's own `GeometryInput.kv_per_token` read — the same "each charge
    /// site reads through the accessor itself, not a shared local" property
    /// `effective_weights_bytes()`'s four independent readers have, so a
    /// one-sided wiring bug at either site is separately testable
    /// (`pager_weights_test.rs`'s asymmetric kv tests). An unregistered
    /// `model` reads as `0` here rather than panicking — `create_agent`'s
    /// own model lookup already failed loudly earlier in the same call if
    /// that were the case, so this is unreachable in practice, not a second
    /// fail-open path.
    pub(crate) fn kv_reservation_bytes(&self, model: &str, kv: KvCacheType, tokens: u32) -> u64 {
        let kv_per_token = self
            .models
            .get(model)
            .map(|e| e.kv_per_token_for(kv))
            .unwrap_or(0);
        u64::from(tokens).saturating_mul(kv_per_token)
    }

    /// Sets which KV element types `model`'s agents may use: `default` for an
    /// agent that names none, and whether `q8_0` may be asked for (and is
    /// offered in a refusal's advice). `q8_0` as the default implies it is
    /// allowed. `main.rs` wires this from the model's `kv_cache` /
    /// `allow_q8_0_kv` config keys.
    pub fn set_model_kv_cache(
        &mut self,
        model: &str,
        default: KvCacheType,
        allow_q8_0: bool,
    ) -> Result<(), PagerError> {
        let entry = self
            .models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        entry.kv_cache_default = default;
        entry.q8_0_allowed = allow_q8_0 || default == KvCacheType::Q8_0;
        Ok(())
    }

    /// Sets whether chat message text for `model` is defused against its
    /// vocabulary's user-defined tokens too, not only its control tokens.
    /// Off unless configured: `main.rs` wires this from the model's
    /// `defuse_user_defined_tokens` key.
    pub fn set_model_defuse_user_defined(
        &mut self,
        model: &str,
        on: bool,
    ) -> Result<(), PagerError> {
        self.models
            .get_mut(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?
            .defuse_user_defined = on;
        Ok(())
    }
}
