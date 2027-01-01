//! The paging mechanics behind [`Pager`]'s public surface: placement,
//! eviction, image save/restore, and on-demand weight loading.
//!
//! Every entry point here is `&mut self` on the one pager instance, so the
//! whole file is a single-threaded state machine over three resources —
//! substrate contexts, the image store, and free VRAM — and it is written so
//! that no failure path can leave two of them disagreeing: a context is only
//! recorded as gone once the substrate says it is gone, and an image is only
//! trusted once the substrate says it loaded.

use std::time::Instant;

use bloomery_core::geometry::max_placeable_window;
use bloomery_core::journal::{AgentId, PagerOpKind};
use bloomery_core::scheduler::{plan_residency, Placement, ResidencyRequest, Resident};
use bloomery_substrate::{
    exceeding_tokens, CtxHandle, KvCacheType, ModelHandle, Substrate, SubstrateError,
    STATE_SIZE_MISMATCH, WINDOW_EXCEEDED,
};

use crate::agents::{AgentState, Image, ImageFetch};

use super::error::{sub, substrate_msg};
use super::idle_models::total_bytes;
use super::journal as jrnl;
use super::memory_loss::is_context_gone;
use super::{Pager, PagerError};

/// What a save gave the pager: the image, or the length of the file it is in.
enum Saved {
    Ram(Vec<u8>),
    File(u64),
}

impl<S: Substrate> Pager<S> {
    /// Sum of what every resident context **reserves** — KV plus the
    /// per-context runtime overhead (`Agent::reserved_bytes`), because
    /// `AgentTable::residents` hands the planner the reserved figure. Named
    /// for the budget term it is, not for the KV half of it; `/status`
    /// reports it under `resident_kv_bytes` for wire compatibility and says
    /// there what it contains.
    pub(super) fn resident_reserved_bytes(&self) -> u64 {
        self.table
            .residents()
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.kv_bytes))
    }

    /// Sum of `weights_bytes` over every model whose handle is currently
    /// loaded — the weights term of the reservation budget (Task 3, see
    /// `Pager::place`'s doc comment for the accounting rule).
    ///
    /// Derived from the loaded set on every call rather than tracked as a
    /// running counter: `unload_model` dropping a handle is then the whole
    /// story for crediting its bytes back, with no separate decrement to
    /// forget.
    pub(super) fn loaded_weights_bytes(&self) -> u64 {
        self.models
            .values()
            .filter(|m| m.handle.is_some())
            .fold(0u64, |acc, m| {
                // Task 3, spec §3: the effective (declared-clamped) charge,
                // not the file's raw `meta.weights_bytes` — see
                // `ModelEntry::effective_weights_bytes`'s doc comment.
                acc.saturating_add(m.effective_weights_bytes())
            })
    }

    /// Reads bloomery's static VRAM budget (see [`Pager::new`]). `None` is
    /// unmeasured, never zero — and it is said when a stretch of unmeasured
    /// readings starts and, rate-limited, while it goes on
    /// (`pager::unmeasured_log`), so every time at the one-agent cap shows
    /// in the journal without drowning it in the same sentence.
    pub(super) fn probe_free_vram(&mut self) -> Result<Option<u64>, PagerError> {
        let free = (self.free_vram)();
        if free.is_some() {
            self.vram_unmeasured_log.measured();
        } else {
            let say = self.vram_unmeasured_log.unmeasured((self.clock)());
            if let Some(reason) = super::unmeasured_log::UnmeasuredLog::sentence("vram", &say) {
                jrnl::degraded(&mut self.journal, reason)?;
            }
        }
        Ok(free)
    }

    /// Makes `id` resident, paging it in if it isn't already.
    pub(super) fn ensure_resident(&mut self, id: &str) -> Result<CtxHandle, PagerError> {
        match self.table.get(id) {
            None => return Err(PagerError::UnknownAgent(id.to_string())),
            Some(a) => {
                if let AgentState::Resident { ctx } = a.state {
                    return Ok(ctx);
                }
            }
        }
        self.place(id)?;
        let ctx = self.open_context(id)?;
        self.table
            .get_mut(id)
            .expect("agent existence checked at entry")
            .state = AgentState::Resident { ctx };
        // The first of `last_use`'s two write points (see the field doc on
        // `Pager`): the transition to `Resident` itself, covering `resume`
        // (which never calls `infer` at all) as well as an ordinary
        // placement-before-infer. Without this, a just-resumed agent would
        // read back as `unwrap_or(0)` in `try_time_share` — indistinguishable
        // from an agent nobody has touched in ages — and be the first thing
        // evicted the moment any equal-priority contest reached the quantum.
        self.last_use.insert(id.to_string(), (self.clock)());
        Ok(ctx)
    }

    /// Pre-checks memory for `id` and evicts whatever the planner names.
    ///
    /// **The reservation-budget accounting rule (Task 3).** Free VRAM is
    /// `budget − Σ loaded_models.weights_bytes − Σ resident kv_bytes`, all
    /// `saturating_sub`. This is still reservation accounting, not a second
    /// measurement: `free_vram` returns bloomery's *static* budget (see
    /// [`Pager::new`]), so the pager is the only thing tracking what it has
    /// spent out of that pool — weights now spend from the same pool KV
    /// does, because both sit in the VRAM the static budget promised. A live
    /// driver read would already have both the resident contexts *and* the
    /// loaded weights subtracted from it and would make this double-count.
    ///
    /// When `id`'s model is not yet loaded, loading it is part of satisfying
    /// this request, so its `weights_bytes` is added to the *demand* side
    /// (alongside `id`'s own `kv_bytes`) before planning — the planner then
    /// evicts or refuses against the true cost of admitting this agent, not
    /// just its KV footprint. Once a model is loaded its weights stay
    /// charged against `loaded_weights_bytes` until [`Pager::unload_model`]
    /// credits them back. Where evicting contexts is not enough, idle models
    /// are unloaded too (`pager::idle_models`).
    ///
    /// When the budget is unmeasured there is no honest arithmetic left, so
    /// residency falls back to a count cap of one — planned as zero free
    /// bytes, which makes any second resident a priority decision or a
    /// refusal. One consequence worth naming: with any context already
    /// resident and the requested agent's model cold, demand (reserved bytes
    /// plus weights bytes) can never be covered under that flat zero-byte
    /// cap — such a cross-model request refuses regardless of priority,
    /// every time, for as long as the budget stays unmeasured. That is a
    /// deliberate, safe narrowing versus Phase 1's cap-of-1 swap behavior,
    /// not a regression.
    ///
    /// Nothing in this function touches the substrate on the refusal path.
    /// That is the point: memory pressure is decided from measured numbers
    /// before allocation, never inferred from an allocation that blew up —
    /// in particular, a weights-refusal never calls `load_model`.
    ///
    /// **The equal-priority tiebreak (Task 4).** A refusal the frozen
    /// planner hands back is not always final: [`Pager::try_time_share`]
    /// gets first look at it, and when every resident in the way is idle
    /// and exactly `id`'s own priority, a refusal that has already waited
    /// out the time-sharing quantum turns into an eviction of the LRU one
    /// instead — see that function's doc comment for the full rule and the
    /// determinism argument.
    fn place(&mut self, id: &str) -> Result<(), PagerError> {
        // A non-resident agent may have been created before any context of
        // its model was measured; plan it against what the pager knows now.
        self.refresh_reservation(id);
        let (priority, kv_bytes, reserved_bytes, window_tokens, model, agent_kv) = {
            let a = self
                .table
                .get(id)
                .ok_or_else(|| PagerError::UnknownAgent(id.to_string()))?;
            (
                a.priority,
                a.kv_bytes,
                a.reserved_bytes,
                a.window.tokens,
                a.model.clone(),
                a.kv_cache,
            )
        };
        let (model_loaded, weights_bytes, declared_label, kv_per_token, q8_0_kv_per_token) = {
            let entry = self
                .models
                .get(&model)
                .ok_or_else(|| PagerError::UnknownModel(model.clone()))?;
            // Task 3, spec §3: the effective (declared-clamped) charge, not
            // the file's raw `meta.weights_bytes` — this is the SAME
            // `effective_weights_bytes()` `loaded_weights_bytes` (the supply
            // side, above) and `create_agent`'s `GeometryInput.weights_bytes`
            // read, so a cold model's demand and its eventual resident
            // charge never disagree. `declared_label` is `Some(file_bytes)`
            // only when the number below IS the declared one (see
            // `ModelEntry::declared_weights_label`), for the refusal
            // string's "declared" naming just below.
            (
                entry.handle.is_some(),
                entry.effective_weights_bytes(),
                entry.declared_weights_label(),
                // Read here, from the same entry as the weights charge, for
                // the refusal's `max_placeable_tokens` advice below — the
                // same per-token figure `create_agent` windowed against (at
                // this agent's own KV type), so the advice and the original
                // window are drawn from one number rather than two that
                // could drift.
                entry.kv_per_token_for(agent_kv),
                // The q8_0 advice is offered for an f16 agent only, on a
                // model that allows q8_0, on a substrate that can build it.
                (agent_kv == KvCacheType::F16
                    && entry.q8_0_allowed
                    && self.substrate.supports_kv_cache_type(KvCacheType::Q8_0))
                .then(|| entry.kv_per_token_for(KvCacheType::Q8_0)),
            )
        };
        // Loading is part of satisfying this request when the model is
        // cold: the demand side carries its weights alongside this agent's
        // own KV footprint. An already-loaded model contributes nothing
        // extra here — its weights are already charged via
        // `loaded_weights_bytes` on the supply side below.
        let weights_term = if model_loaded { 0 } else { weights_bytes };
        // The demand side carries what this placement will actually hold:
        // the whole per-context reservation, not the KV half of it.
        let demand = reserved_bytes.saturating_add(weights_term);

        // Timed priority (`pager::priority_hold`): a resident whose hold has
        // run out is planned at its lapsed priority.
        let residents = self.scheduling_residents();
        let resident_reserved = self.resident_reserved_bytes();
        let loaded_weights = self.loaded_weights_bytes();
        let (budget, growth) = match self.sample_external_growth()? {
            super::external::ExternalAdmission::UnmeasuredCap => (None, 0),
            super::external::ExternalAdmission::Growth(growth) => (self.probe_free_vram()?, growth),
        };
        // Shared with `try_time_share` below: the `None` (unmeasured)
        // fallback plans against a flat `0` free bytes (the residency-
        // count-cap-of-one), so `avail` is `0` there too — same number,
        // computed once, rather than a second `0` literal that could drift.
        //
        // The overhead margin exists to absorb use the pager did not charge,
        // so small outside growth spends that margin first. Only growth
        // beyond it takes room away from agents.
        let overhead = self.overhead_bytes;
        let held_back = overhead.max(growth);
        let committed = held_back
            .saturating_add(loaded_weights)
            .saturating_add(resident_reserved);
        let avail = budget.map_or(0, |b| b.saturating_sub(committed));
        // Outside growth can push the card past its budget. An eviction has
        // to win that shortfall back before it frees any room for `id`, so
        // the plan asks for both.
        let shortfall = budget.map_or(0, |b| committed.saturating_sub(b));
        let to_free = demand.saturating_add(shortfall);
        // An engine with all its slots taken has no room at any size. Asking
        // for one byte more than is free makes every rule below do what it
        // does for memory: evict by priority, take turns, or say when to
        // come back.
        let slots_full = self.engine_slots.filter(|n| residents.len() >= *n);
        let to_free = match slots_full {
            Some(_) => to_free.max(avail.saturating_add(1)),
            None => to_free,
        };
        let req = ResidencyRequest {
            id: id.to_string(),
            priority,
            kv_bytes: to_free,
        };
        let placement = match budget {
            Some(_) => plan_residency(&residents, &req, avail),
            None if residents.is_empty() => Placement::Fits,
            None => plan_residency(&residents, &req, avail),
        };
        // Before anyone is refused or evicted: a resident whose context died
        // with its engine holds a reservation for nothing. Ends, because
        // every round leaves fewer residents.
        if !matches!(placement, Placement::Fits) && self.release_dead_contexts()? {
            return self.place(id);
        }
        // Then the finished chats that were kept on the chance of a next
        // turn, one by one: they never cost an agent its place.
        if !matches!(placement, Placement::Fits) && self.move_oldest_kept_chat()? {
            return self.place(id);
        }
        // Last, the weights of models nobody uses. Not without a budget, for
        // then nothing says what they take, and not for a slot, which no
        // weights give back.
        let idle = match (budget, slots_full) {
            (Some(_), None) => self.idle_models(&model, priority, &residents),
            _ => Vec::new(),
        };
        if let Placement::Refuse { reclaimable, .. } = &placement {
            let missing = to_free.saturating_sub(avail.saturating_add(*reclaimable));
            if self.unload_idle_model(id, &idle, missing)? {
                return self.place(id);
            }
        }

        let outcome = match placement {
            Placement::Fits => {
                jrnl::scheduler_decision(&mut self.journal, id, "fits", &[])?;
                Ok(())
            }
            Placement::Evict(victims) => {
                jrnl::scheduler_decision(&mut self.journal, id, "evict", &victims)?;
                for victim in &victims {
                    self.evict(victim)?;
                }
                Ok(())
            }
            Placement::Refuse {
                free, reclaimable, ..
            } => {
                let needed = demand;
                // A smaller window would get what idle models hold as well.
                let reclaimable = reclaimable.saturating_add(total_bytes(&idle));
                if let Some((victim, waited_ms)) =
                    self.try_time_share(id, priority, &residents, to_free, avail)
                {
                    jrnl::scheduler_decision(
                        &mut self.journal,
                        id,
                        &format!("evict_timeshare(waited_{waited_ms}ms)"),
                        std::slice::from_ref(&victim),
                    )?;
                    self.evict(&victim)?;
                    Ok(())
                } else {
                    jrnl::scheduler_decision(&mut self.journal, id, "refuse", &[])?;
                    // `Refusal` is token-shaped, so the residency arithmetic
                    // (in bytes) rides in `detail` rather than being rounded
                    // into a token field it doesn't belong in. The
                    // weights/kv/budget breakdown is spelled out explicitly
                    // (law 2: the arithmetic, printed) rather than left
                    // implicit in `needed`/`free`/`reclaimable` alone, which
                    // cannot show *why* — a reader should not have to
                    // re-derive that a cold model's weights were the reason
                    // this refused.
                    //
                    // `budget` is `None`-vs-zero honest (law 5): an
                    // unmeasured budget never fabricates a `budget 0 B` term
                    // or a subtraction this branch never actually performed
                    // (`avail` was planned as the residency-count-cap-of-one's
                    // flat `0`, not derived from `budget − loaded −
                    // resident`) — it says plainly that the budget is
                    // unmeasured instead.
                    // Task 3, spec §3: name the weights term "declared" only
                    // when it actually IS the declared number — a declared
                    // number must never read as a measured one, and a
                    // measured one (the file's own `weights_bytes`, printed
                    // when there is no override, or when the clamp fell
                    // back to it) must never be mislabeled as declared
                    // either. Meaningless when `model_loaded`: an
                    // already-loaded model's `weights_term` is always `0`
                    // (its weights are charged via `loaded_weights` below,
                    // not here), which is neither number.
                    let weights_clause = match (model_loaded, declared_label) {
                        (false, Some(file_bytes)) => format!(
                            "weights {weights_term} B (declared weights_vram_mib; \
                             file {file_bytes} B)"
                        ),
                        _ => format!("weights {weights_term} B"),
                    };
                    // The advice this refusal carries (carried-debt item 7,
                    // third half): the largest window that WOULD place, so
                    // the caller re-asks with `window_cap` instead of
                    // guessing. Sized against `avail + reclaimable` — what
                    // placement could free at its most aggressive — and
                    // clamped to the window this agent already had, since
                    // advice above it would name something the other window
                    // terms already ruled out.
                    //
                    // `None` when `budget` is unmeasured: that refusal is
                    // residency-COUNT-shaped (capped at one agent), not
                    // byte-shaped, so a byte-derived token figure would be a
                    // confident answer to a question the arithmetic never
                    // asked. `max_placeable_window` returns `None` for the
                    // other unanswerable case, `kv_per_token == 0`.
                    //
                    // Nothing is mutated here. A placement-time *downsize*
                    // was designed and rejected on 2026-09-01 — it destroyed
                    // suspended agents' KV images, among four other defects
                    // (docs/CARRIED-DEBT.md). Advising is safe exactly
                    // because it changes no state.
                    //
                    // `0` when every slot is taken by an agent this one may
                    // not evict: then a smaller window does not help either.
                    let no_slot = slots_full.is_some() && reclaimable == 0;
                    let max_placeable_tokens = budget.and_then(|_| {
                        if no_slot {
                            return Some(0);
                        }
                        max_placeable_window(
                            avail.saturating_add(reclaimable).saturating_sub(shortfall),
                            weights_term,
                            reserved_bytes.saturating_sub(kv_bytes),
                            kv_per_token,
                            window_tokens,
                        )
                    });
                    // The same advice at q8_0 (see the field's doc). Its
                    // per-context extra is whatever the pager would charge a
                    // q8_0 context of this window — measured, or configured.
                    let max_placeable_tokens_q8_0 =
                        budget.and(q8_0_kv_per_token).and_then(|q8_kv_per_token| {
                            if no_slot {
                                return Some(0);
                            }
                            max_placeable_window(
                                avail.saturating_add(reclaimable).saturating_sub(shortfall),
                                weights_term,
                                self.ctx_extra_bytes(&model, KvCacheType::Q8_0, window_tokens),
                                q8_kv_per_token,
                                window_tokens,
                            )
                        });
                    let advice = match (max_placeable_tokens, max_placeable_tokens_q8_0) {
                        (Some(tokens), Some(q8)) => format!(
                            ", largest placeable window {tokens} tokens ({q8} with a q8_0 KV cache)"
                        ),
                        (Some(tokens), None) => {
                            format!(", largest placeable window {tokens} tokens")
                        }
                        _ => String::new(),
                    };
                    let retry_after_ms =
                        self.retry_after_ms(id, priority, &residents, to_free, avail, reclaimable);
                    let retry_note = match retry_after_ms {
                        Some(ms) => format!("; a retry can place it in {ms} ms"),
                        None => String::new(),
                    };
                    let slot_note = match slots_full {
                        Some(n) => format!("all {n} engine slots are in use; "),
                        None => String::new(),
                    };
                    let detail = match budget {
                        Some(budget) if growth > overhead => format!(
                            "external vram: needed {needed} B, growth {growth} B, charged \
                             {charged} B vs budget {budget} B (free {free} B, reclaimable \
                             {reclaimable} B{advice})",
                            charged = loaded_weights.saturating_add(resident_reserved)
                        ),
                        Some(budget) => format!(
                            "residency: {weights_clause} + reserved {reserved_bytes} B \
                             (kv {kv_bytes} B + ctx overhead {ctx_overhead} B) vs budget \
                             {budget} B − overhead {overhead} B − loaded {loaded_weights} B − \
                             resident {resident_reserved} B (needed {needed} B, free {free} B, \
                             reclaimable {reclaimable} B{advice})",
                            ctx_overhead = reserved_bytes.saturating_sub(kv_bytes)
                        ),
                        None => format!(
                            "residency: budget unmeasured (residency capped at 1 agent); \
                             needed {needed} B, reclaimable {reclaimable} B"
                        ),
                    };
                    jrnl::refusal(
                        &mut self.journal,
                        id,
                        u64::from(window_tokens),
                        window_tokens,
                        format!("{slot_note}{detail}{retry_note}"),
                    )?;
                    Err(PagerError::Refused {
                        needed,
                        free,
                        reclaimable,
                        max_placeable_tokens,
                        max_placeable_tokens_q8_0,
                        retry_after_ms,
                    })
                }
            }
        };
        // Task 4: any placement that actually succeeds — whether by fitting
        // outright, the frozen planner's own eviction, or this file's
        // time-sharing tiebreak — clears `id`'s waiting mark. Without this,
        // a mark from a long-past, unrelated stand-off would sit in the map
        // forever and make some future, otherwise-ordinary refusal look
        // like it had already waited a full quantum the instant it started
        // (pinned by `pager_timeshare_test.rs::successful_placement_clears_the_waiting_tracker`).
        //
        // This clears on `place`'s own success alone — it has no visibility
        // into whether `ensure_resident`'s next step, `open_context`, then
        // goes on to fail. A failure there leaves the mark already cleared,
        // so a retry starts a brand-new quantum from zero rather than
        // resuming any elapsed wait. That is the conservative direction (an
        // extra wait in a rare failure case, never a spurious eviction from
        // stale elapsed time), so it is left as is rather than threaded
        // through `open_context`'s own error paths.
        if outcome.is_ok() {
            self.waiting_since.remove(id);
        }
        outcome
    }

    /// The equal-priority LRU time-sharing tiebreak (Phase 2a spec §2 item
    /// 4, Task 4).
    ///
    /// **The spec rule.** `plan_residency` (frozen) only ever evicts a
    /// resident whose priority is *strictly less* than the requester's —
    /// two equal-priority agents contending for the same room is therefore
    /// a refusal the planner alone can never resolve, no matter how long
    /// either one waits. This helper is the pager's own layer on top: when
    /// a refusal is *purely* equal-priority (every OTHER resident — `id`
    /// itself is filtered out of the candidate set, structurally impossible
    /// though self-eviction already is here — is idle *and* exactly the
    /// request's own priority; a single higher-priority or busy resident
    /// anywhere in the mix disqualifies it, and it stays a plain refusal
    /// forever), the first such refusal for `id` starts a clock
    /// (`waiting_since`); once a later attempt has waited at least
    /// `time_share_quantum_ms`, this picks the least-recently-used
    /// equal-priority resident as the *candidate* victim — last-use being
    /// the clock reading at that resident's most recent "use" (`last_use`;
    /// see the field doc on [`Pager`] for its two write points — a
    /// just-resumed, never-inferred resident is NOT the oldest thing on the
    /// table), ties broken by lexical id for a result that never depends on
    /// `AgentTable`'s `HashMap`-derived iteration order.
    ///
    /// **Sufficiency, not just eligibility.** Naming a victim is not enough
    /// on its own: this only returns `Some` when evicting that *specific*
    /// candidate would actually cover the request (`avail + victim.kv_bytes
    /// >= demand`). A cold model's weights are part of `demand` but are
    /// never freed by evicting a KV context, and an unequal `window_cap`
    /// can make the LRU resident the *smallest* one on the table — so the
    /// LRU pick can legitimately be too small to help. When it is, this
    /// returns `None` rather than either (a) evicting anyway and
    /// overcommitting the budget, or (b) silently substituting some other,
    /// larger resident in its place — the spec names "the" LRU resident,
    /// singular, so an insufficient LRU pick is a plain refusal, not a
    /// license to pick a different one. `waiting_since` is left untouched
    /// on this path (already recorded by an earlier qualifying refusal, or
    /// about to be by `place`'s own refusal branch) — the wait keeps
    /// accumulating toward a quantum that, on its own, can never make the
    /// LRU resident's `kv_bytes` any larger.
    ///
    /// This is a *single*-victim tiebreak, not `plan_residency`'s iterative
    /// accumulation, by the same "the LRU resident" reading.
    ///
    /// **Determinism.** Every timestamp this function reads comes from
    /// `self.clock` (see [`ClockFn`](super::ClockFn)) — never a bare
    /// `Instant::now()` — and `waiting_since`/`last_use` are plain,
    /// deterministically-updated maps. So the same sequence of clock
    /// readings, fed through the same sequence of calls, always produces
    /// the same tiebreak decision: replayable in tests with a fake clock,
    /// and never dependent on real wall-clock jitter or `HashMap` iteration
    /// order in production.
    fn try_time_share(
        &mut self,
        id: &str,
        req_priority: u8,
        residents: &[Resident],
        demand: u64,
        avail: u64,
    ) -> Option<(AgentId, u64)> {
        // `id` can never actually appear in `residents` today (`place` is
        // only reached from `ensure_resident` when `id` is NOT already
        // `Resident`), but filtering it out of the candidate set makes that
        // impossibility structural rather than an invariant a future
        // caller has to remember to preserve.
        let candidates: Vec<&Resident> = residents.iter().filter(|r| r.id != id).collect();
        let qualifies = !candidates.is_empty()
            && candidates
                .iter()
                .all(|r| !r.busy && r.priority == req_priority);
        if !qualifies {
            return None;
        }
        // Timed priority: an agent inside its hold (paused for a tool call,
        // say) is never the time-share's victim. Its peers whose hold has
        // run out still are. With timed priority off nobody is held, and
        // this is the rule as it always was.
        let candidates: Vec<&Resident> = candidates
            .into_iter()
            .filter(|r| !self.is_held(&r.id))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let now = (self.clock)();
        let started = *self.waiting_since.entry(id.to_string()).or_insert(now);
        let waited_ms = now.saturating_sub(started);
        if waited_ms < self.time_share_quantum_ms {
            return None;
        }
        let victim = candidates.into_iter().min_by(|a, b| {
            let a_use = self.last_use.get(&a.id).copied().unwrap_or(0);
            let b_use = self.last_use.get(&b.id).copied().unwrap_or(0);
            a_use.cmp(&b_use).then_with(|| a.id.cmp(&b.id))
        })?;
        if avail.saturating_add(victim.kv_bytes) < demand {
            // The LRU pick can't actually cover the request (a cold
            // model's weights on the demand side, or a smaller
            // `window_cap` on the victim's side). Refuse rather than
            // overcommit or substitute a different, larger resident —
            // `waiting_since` stays exactly where it was.
            return None;
        }
        Some((victim.id.clone(), waited_ms))
    }

    /// How long until the pager's own rules could place a request that was
    /// just refused — see [`PagerError::Refused`]'s `retry_after_ms`.
    ///
    /// Two rules free room by themselves, given time:
    ///
    /// 1. **The equal-priority time-share** ([`Self::try_time_share`]), when
    ///    it qualifies: the quantum still to run on `id`'s wait, if the LRU
    ///    unheld resident it would evict covers the request. When every
    ///    candidate is inside its hold, the time until the first hold ends
    ///    (the wait only starts then, so that retry gets a further hint).
    /// 2. **A hold lapsing** (timed priority): a held resident at or above
    ///    the request's priority falls to `priority_after_hold` when its
    ///    hold ends, and the planner can then evict it — if what that frees,
    ///    with everything already reclaimable, covers the request.
    ///
    /// The soonest of those, or `None` when neither applies: then nothing
    /// changes until someone leaves or the caller asks for less. Reads only
    /// the pager's clock, so it is as deterministic as the rules it predicts.
    fn retry_after_ms(
        &self,
        id: &str,
        req_priority: u8,
        residents: &[Resident],
        demand: u64,
        avail: u64,
        reclaimable: u64,
    ) -> Option<u64> {
        let others: Vec<&Resident> = residents.iter().filter(|r| r.id != id).collect();
        let mut soonest: Option<u64> = None;
        let mut offer = |eta: u64| {
            if eta > 0 {
                soonest = Some(soonest.map_or(eta, |s| s.min(eta)));
            }
        };

        let time_share =
            !others.is_empty() && others.iter().all(|r| !r.busy && r.priority == req_priority);
        if time_share {
            let now = (self.clock)();
            let waited = self
                .waiting_since
                .get(id)
                .map_or(0, |since| now.saturating_sub(*since));
            let lru = others
                .iter()
                .filter(|r| !self.is_held(&r.id))
                .min_by(|a, b| {
                    let a_use = self.last_use.get(&a.id).copied().unwrap_or(0);
                    let b_use = self.last_use.get(&b.id).copied().unwrap_or(0);
                    a_use.cmp(&b_use).then_with(|| a.id.cmp(&b.id))
                });
            match lru {
                Some(victim) => {
                    if avail.saturating_add(victim.kv_bytes) >= demand {
                        offer(self.time_share_quantum_ms.saturating_sub(waited));
                    }
                }
                None => {
                    let first_free = others
                        .iter()
                        .filter_map(|r| self.hold_left_ms(&r.id).map(|left| (r, left)))
                        .min_by_key(|(r, left)| (*left, r.id.clone()));
                    if let Some((r, left)) = first_free {
                        if avail.saturating_add(r.kv_bytes) >= demand {
                            offer(left);
                        }
                    }
                }
            }
        }

        if let Some(hold) = self.priority_hold {
            if hold.after_hold < req_priority {
                for r in &others {
                    let Some(left) = self.hold_left_ms(&r.id) else {
                        continue;
                    };
                    // While held, the planned priority is the agent's own.
                    let frees = avail.saturating_add(reclaimable).saturating_add(r.kv_bytes);
                    if r.priority >= req_priority && !r.busy && frees >= demand {
                        offer(left);
                    }
                }
            }
        }
        soonest
    }

    /// Evicts a victim: its image goes to RAM (cheapest to page back in) or,
    /// where the substrate writes it itself, to a file, then its context is
    /// dropped.
    fn evict(&mut self, victim: &str) -> Result<(), PagerError> {
        self.save_image(victim, PagerOpKind::EvictSave, false)?;
        self.destroy_context(victim)?;
        self.remember(victim);
        Ok(())
    }

    /// Snapshots a resident agent's KV image into the store: straight into
    /// the NVMe tier where the substrate writes files (`save_state_to`),
    /// whatever `spill` says, and through the RAM tier otherwise. An image
    /// stays there without `spill`, as far as the tier's limit allows.
    ///
    /// Where an image cannot be saved, the agent keeps its tokens instead, if
    /// the substrate lists them, and its next context reads them again.
    /// Without such a list a failed save aborts rather than dropping the
    /// context anyway: losing a conversation to make room is worse than
    /// failing to make room.
    /// A failed *spill* keeps the image in RAM (the store guarantees that)
    /// and journals both the degradation and the tier the bytes actually
    /// reached — the journal must not claim an NVMe image that isn't there.
    ///
    /// A context that is gone leaves nothing to save: the agent is no longer
    /// resident afterwards, and its next request hears of the loss
    /// (`pager::memory_loss`).
    pub(super) fn save_image(
        &mut self,
        id: &str,
        op: PagerOpKind,
        spill: bool,
    ) -> Result<(), PagerError> {
        let (ctx, model) = match self.table.get(id) {
            None => return Err(PagerError::UnknownAgent(id.to_string())),
            Some(a) => match a.state {
                AgentState::Resident { ctx } => (ctx, a.model.clone()),
                _ => return Ok(()),
            },
        };
        let digest = self
            .models
            .get(&model)
            .map(|m| m.digest.clone())
            .ok_or(PagerError::UnknownModel(model))?;

        let started = Instant::now();
        let path = self.images.new_file(id, &digest);
        let saved = match self.substrate.save_state_to(ctx, &path) {
            Ok(Some(len)) => Ok(Saved::File(len)),
            Ok(None) => self.substrate.save_state(ctx).map(Saved::Ram),
            Err(e) => Err(e),
        };
        let saved = match saved {
            Ok(saved) => saved,
            Err(e) => {
                let detail = substrate_msg(&e);
                if is_context_gone(&e) {
                    self.lose_context(id, &detail)?;
                    return Ok(());
                }
                // The `SchedulerDecision` that named this victim is already
                // in the journal. Without this record, a replay shows an
                // eviction that was decided and then simply never happened —
                // an orphaned decision the reader has to guess about.
                let what = match op {
                    PagerOpKind::EvictSave => "eviction",
                    PagerOpKind::SuspendSave => "suspend",
                    PagerOpKind::ResumeLoad => "resume",
                    PagerOpKind::Spill => "spill",
                };
                if let Some(count) = self.keep_tokens(id, ctx) {
                    self.substrate.destroy_context(ctx).map_err(sub)?;
                    return jrnl::degraded(
                        &mut self.journal,
                        format!(
                            "{what} of {id} without an image: save_state failed: {detail}; its \
                             next context reads its {count} tokens again"
                        ),
                    );
                }
                jrnl::degraded(
                    &mut self.journal,
                    format!("{what} of {id} aborted: save_state failed: {detail}"),
                )?;
                return Err(PagerError::Substrate(format!(
                    "save_state for {id}: {detail}"
                )));
            }
        };
        // The token log rides with the image (`ImageStore::put_tokens`), and
        // a substrate that keeps none clears any older one.
        let tokens = self.substrate.context_tokens(ctx);
        let bytes = match saved {
            Saved::Ram(bytes) => bytes,
            Saved::File(len) => {
                self.images.put_file(id, &digest, len, tokens);
                let took = started.elapsed();
                return jrnl::pager_op(&mut self.journal, id, op, len, took, "nvme");
            }
        };
        let len = bytes.len() as u64;
        self.images.put_ram(id, &digest, bytes);
        self.images.put_tokens(id, &digest, tokens);
        let mut tier = "ram";
        if spill || !self.images.fits_ram(len) {
            match self.images.spill(id) {
                Ok(_) => tier = "nvme",
                Err(e) => jrnl::degraded(
                    &mut self.journal,
                    format!("spill failed for {id}: {e}; image retained in RAM"),
                )?,
            }
        }
        jrnl::pager_op(&mut self.journal, id, op, len, started.elapsed(), tier)?;
        self.keep_ram_limit()
    }

    /// Moves the oldest images from RAM to disk until the RAM tier is within
    /// its limit, once no finished chat is left there to drop. One that cannot
    /// be written stays in RAM, and the rest with it: the disk that refused it
    /// would refuse them too.
    fn keep_ram_limit(&mut self) -> Result<(), PagerError> {
        while let Some(oldest) = self.images.oldest_over_limit() {
            if self.drop_oldest_chat_in_ram()? {
                continue;
            }
            let started = Instant::now();
            match self.images.spill(&oldest) {
                Ok(len) => jrnl::pager_op(
                    &mut self.journal,
                    &oldest,
                    PagerOpKind::Spill,
                    len,
                    started.elapsed(),
                    "nvme",
                )?,
                Err(e) => {
                    return jrnl::degraded(
                        &mut self.journal,
                        format!(
                            "saved images are over their RAM limit: moving {oldest} to disk \
                             failed: {e}; image retained in RAM"
                        ),
                    )
                }
            }
        }
        Ok(())
    }

    /// Drops `id`'s context, marking it suspended only once the substrate has
    /// confirmed the context is gone.
    pub(super) fn destroy_context(&mut self, id: &str) -> Result<(), PagerError> {
        let ctx = match self.table.get(id) {
            None => return Err(PagerError::UnknownAgent(id.to_string())),
            Some(a) => match a.state {
                AgentState::Resident { ctx } => ctx,
                _ => return Ok(()),
            },
        };
        self.substrate.destroy_context(ctx).map_err(sub)?;
        self.table
            .get_mut(id)
            .expect("agent existence checked above")
            .state = AgentState::Suspended;
        Ok(())
    }

    /// Creates `id`'s context and restores its image if one is still valid.
    fn open_context(&mut self, id: &str) -> Result<CtxHandle, PagerError> {
        let (model, n_ctx, kv) = self.agent_model_and_window(id)?;
        let ctx = self.create_context_or_reload(&model, n_ctx, kv)?;
        let digest = self
            .models
            .get(&model)
            .map(|m| m.digest.clone())
            .ok_or(PagerError::UnknownModel(model))?;
        self.record_context_measurement(id, ctx)?;

        // Taken before the image: a stale-digest image's log is dropped with
        // it, and every other path below decides what the log is for.
        let tokens = self.images.take_tokens(id, &digest);
        match self.images.take(id, &digest) {
            // No image. A fresh agent has no log either, so this is the
            // ordinary first placement; a log without its image (an NVMe
            // read that failed outright) is rebuilt from the log.
            ImageFetch::Missing => match tokens {
                None => {
                    self.tokens_served(id, false);
                    Ok(ctx)
                }
                Some(tokens) => {
                    let only_tokens = self.table.get(id).is_some_and(|a| a.only_tokens);
                    let why = if only_tokens {
                        "no image, only tokens"
                    } else {
                        "image missing"
                    };
                    self.reprefill_or_cold(id, ctx, tokens, why)
                }
            },
            ImageFetch::StaleDigest => {
                jrnl::degraded(
                    &mut self.journal,
                    format!("stale image digest for {id}, cold start"),
                )?;
                Ok(ctx)
            }
            ImageFetch::Corrupt => match tokens {
                Some(tokens) => self.reprefill_or_cold(
                    id,
                    ctx,
                    tokens,
                    "corrupt image (spilled length mismatch)",
                ),
                None => {
                    jrnl::degraded(
                        &mut self.journal,
                        format!("corrupt image for {id} (spilled length mismatch), cold start"),
                    )?;
                    Ok(ctx)
                }
            },
            ImageFetch::Found(image) => self.restore_image(id, ctx, image, &digest, tokens),
        }
    }

    /// Rebuilds `id`'s lost or rejected image by re-prefilling its token log
    /// into the empty context `ctx` — a recompute instead of a cold start.
    ///
    /// Every outcome is journaled as a degradation, because the image was
    /// lost either way: what differs is whether the conversation survived.
    /// A substrate that cannot re-prefill, or a log longer than the window,
    /// is a cold start. A prefill that failed leaves `ctx` untrusted, so it
    /// is destroyed and a fresh one is returned.
    fn reprefill_or_cold(
        &mut self,
        id: &str,
        ctx: CtxHandle,
        tokens: Vec<i32>,
        why: &str,
    ) -> Result<CtxHandle, PagerError> {
        let (model, n_ctx, kv) = self.agent_model_and_window(id)?;
        let count = tokens.len();
        if u64::try_from(count).unwrap_or(u64::MAX) > u64::from(n_ctx) {
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "{why} for {id}; its {count}-token log exceeds the {n_ctx}-token window, \
                     cold start"
                ),
            )?;
            self.tokens_served(id, false);
            return Ok(ctx);
        }
        let started = Instant::now();
        match self.substrate.prefill_tokens(ctx, &tokens) {
            Ok(true) => {
                jrnl::degraded(
                    &mut self.journal,
                    format!(
                        "{why} for {id}; re-prefilled {count} tokens from its token log in \
                         {} ms instead of a cold start",
                        started.elapsed().as_millis()
                    ),
                )?;
                self.tokens_served(id, true);
                Ok(ctx)
            }
            Ok(false) => {
                jrnl::degraded(
                    &mut self.journal,
                    format!("{why} for {id}, cold start (substrate cannot re-prefill)"),
                )?;
                self.tokens_served(id, false);
                Ok(ctx)
            }
            // The new context died as well. The tokens wait for the next one.
            Err(e) if is_context_gone(&e) => {
                let _ = self.substrate.destroy_context(ctx);
                let digest = self.models.get(&model).map(|m| m.digest.clone());
                let digest = digest.ok_or(PagerError::UnknownModel(model))?;
                self.images.put_tokens(id, &digest, Some(tokens));
                Err(sub(e))
            }
            Err(e) => {
                let detail = substrate_msg(&e);
                self.tokens_served(id, false);
                self.substrate.destroy_context(ctx).map_err(sub)?;
                jrnl::degraded(
                    &mut self.journal,
                    format!("{why} for {id}; re-prefill failed ({detail}), cold start"),
                )?;
                let handle = self.model_handle(&model)?;
                let fresh = self
                    .substrate
                    .create_context_with(handle, n_ctx, kv)
                    .map_err(sub)?;
                self.record_context_measurement(id, fresh)?;
                Ok(fresh)
            }
        }
    }

    /// Classifies a failure returned by `substrate.infer`.
    ///
    /// The substrate is law 2's backstop: it knows the real tokenization and
    /// the real (post-padding) window, so it catches what the kernel's
    /// pre-tokenization estimate let through. That is still a *refusal*, and
    /// it has to stay one on this side of the boundary — an operator who
    /// sees `Substrate` goes looking for a broken backend, when the honest
    /// answer is "the prompt did not fit".
    ///
    /// Field provenance: `needed_tokens` is the substrate's own count, since
    /// the pager's floor let the prompt through and so names a number that
    /// would fit; the floor stands in only when the substrate gave no count.
    /// `window_tokens` is the window the caller was quoted at `create_agent`
    /// time, not the substrate's padded one. Its message is journaled
    /// verbatim in the `Refusal`'s `detail`.
    ///
    /// The outer `Err` is reserved for a failed journal write; the classified
    /// refusal comes back as `Ok`.
    pub(super) fn classify_infer_error(
        &mut self,
        id: &str,
        e: SubstrateError,
        needed_tokens: u64,
        window_tokens: u32,
    ) -> Result<PagerError, PagerError> {
        let detail = substrate_msg(&e);
        if !detail.contains(WINDOW_EXCEEDED) {
            jrnl::infer_failed(&mut self.journal, id, &detail)?;
            return Ok(sub(e));
        }
        let needed_tokens = exceeding_tokens(&detail).unwrap_or(needed_tokens);
        jrnl::refusal(
            &mut self.journal,
            id,
            needed_tokens,
            window_tokens,
            format!("substrate backstop refused the real tokenization: {detail}"),
        )?;
        Ok(PagerError::PromptTooLarge {
            needed_tokens,
            window_tokens,
        })
    }

    /// Restores an image into a just-created context.
    ///
    /// A failed restore leaves the destination context partially written, so
    /// it is destroyed rather than retried in place. A rejection carrying
    /// [`STATE_SIZE_MISMATCH`] means the image no longer fits this geometry:
    /// that is invalidation, handled exactly like a stale digest — journal
    /// the degradation and cold-start on a fresh context. Any other failure
    /// is a real substrate fault and is surfaced.
    ///
    /// `ImageStore::take` is destructive, so anything short of invalidation
    /// puts the image **back**, in the tier it came from, before the error propagates. Otherwise a
    /// transient fault (a substrate hiccup, a context that couldn't be
    /// created that instant) would silently consume the only copy of a
    /// conversation: the request fails, the operator retries, and the agent
    /// comes back cold with no record that anything was lost. An invalidated
    /// image is the one case that must *not* go back — it would fail
    /// identically forever.
    fn restore_image(
        &mut self,
        id: &str,
        ctx: CtxHandle,
        image: Image,
        digest: &str,
        tokens: Option<Vec<i32>>,
    ) -> Result<CtxHandle, PagerError> {
        let started = Instant::now();
        let loaded = match &image {
            Image::Ram(bytes) => self.substrate.load_state(ctx, bytes),
            Image::Nvme(file) => self.substrate.load_state_from(ctx, file.path()),
        };
        let failure = match loaded {
            Ok(()) => {
                jrnl::pager_op(
                    &mut self.journal,
                    id,
                    PagerOpKind::ResumeLoad,
                    image.len(),
                    started.elapsed(),
                    image.tier(),
                )?;
                // The restored cache's log, so the next save carries one.
                // A log that does not fit is dropped, never the image.
                if let Some(tokens) = tokens {
                    if let Err(e) = self.substrate.adopt_tokens(ctx, &tokens) {
                        jrnl::degraded(
                            &mut self.journal,
                            format!(
                                "token log for {id} dropped: {}; the image itself restored",
                                substrate_msg(&e)
                            ),
                        )?;
                    } else if self.table.get(id).is_some_and(|a| a.one_call) {
                        let took = u64::try_from(started.elapsed().as_millis());
                        self.chat_was_loaded(image.len(), took.unwrap_or(u64::MAX));
                        if let Image::Nvme(file) = image {
                            self.images.keep_behind(id, digest, file, tokens);
                        }
                    }
                }
                return Ok(ctx);
            }
            Err(e) => substrate_msg(&e),
        };

        if !failure.contains(STATE_SIZE_MISMATCH) {
            self.images.put_back(id, digest, image);
            self.images.put_tokens(id, digest, tokens.clone());
        }

        if let Err(destroy) = self.substrate.destroy_context(ctx) {
            let detail = substrate_msg(&destroy);
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "context for {id} left partial after a failed restore, and destroying it \
                     also failed: {detail}"
                ),
            )?;
            return Err(PagerError::Substrate(format!(
                "restore failed ({failure}) and the partial context could not be destroyed \
                 ({detail})"
            )));
        }
        if !failure.contains(STATE_SIZE_MISMATCH) {
            jrnl::degraded(
                &mut self.journal,
                format!(
                    "image restore failed for {id}: {failure}; context destroyed, \
                     image kept for retry"
                ),
            )?;
            return Err(PagerError::Substrate(failure));
        }
        let (model, n_ctx, kv) = self.agent_model_and_window(id)?;
        let handle = self.model_handle(&model)?;
        let ctx = self
            .substrate
            .create_context_with(handle, n_ctx, kv)
            .map_err(sub)?;
        self.record_context_measurement(id, ctx)?;
        match tokens {
            Some(tokens) => {
                self.reprefill_or_cold(id, ctx, tokens, &format!("image invalidated ({failure})"))
            }
            None => {
                jrnl::degraded(
                    &mut self.journal,
                    format!("image for {id} invalidated ({failure}), cold start"),
                )?;
                Ok(ctx)
            }
        }
    }

    fn agent_model_and_window(&self, id: &str) -> Result<(String, u32, KvCacheType), PagerError> {
        let a = self
            .table
            .get(id)
            .ok_or_else(|| PagerError::UnknownAgent(id.to_string()))?;
        Ok((a.model.clone(), a.window.tokens, a.kv_cache))
    }

    /// The model's substrate handle, loading its weights on demand and
    /// journaling how long that took (the cold-switch bench reads this).
    pub(super) fn model_handle(&mut self, model: &str) -> Result<ModelHandle, PagerError> {
        let entry = self
            .models
            .get(model)
            .ok_or_else(|| PagerError::UnknownModel(model.to_string()))?;
        if let Some(handle) = entry.handle {
            self.touch_model(model);
            return Ok(handle);
        }
        let path = entry.path.clone();
        // Task 3, spec §4: a per-model override (`Pager::set_model_tuning`)
        // wins over the pager-global default at this one plumbing point —
        // `Substrate::load_model` already takes `n_gpu_layers` per call, so
        // no substrate API change is needed, only which value this call
        // passes.
        let n_gpu_layers = entry.n_gpu_layers_override.unwrap_or(self.n_gpu_layers);
        let started = Instant::now();
        let handle = self
            .substrate
            .load_model(&path, n_gpu_layers)
            .map_err(sub)?;
        jrnl::model_loaded(&mut self.journal, model, started.elapsed())?;
        if let Some(entry) = self.models.get_mut(model) {
            entry.handle = Some(handle);
        }
        self.touch_model(model);
        Ok(handle)
    }
}
