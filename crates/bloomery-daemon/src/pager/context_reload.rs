//! Creating a context, and what to do when a card no agent uses has no
//! room for one.
//!
//! On the Dec 25, 2026 GPU run, contexts that failed while a ComfyUI swap
//! filled the card kept failing after it had left, with 4.6 GB free, until
//! the model was unloaded by hand. Why the device stayed short is not known;
//! that reloading the weights ended it is. So the pager does that itself.

use bloomery_substrate::{CtxHandle, KvCacheType, Substrate, SubstrateError};

use super::error::{sub, substrate_msg};
use super::journal as jrnl;
use super::{Pager, PagerError};
use crate::agents::AgentState;

/// The least time between two reloads of one model. A failure that reloading
/// does not cure would otherwise cost a load on every request.
const RELOAD_INTERVAL_MS: u64 = 10_000;

impl<S: Substrate> Pager<S> {
    /// Creates a context on `model`, loading its weights if they are cold.
    ///
    /// When that fails on weights that were already loaded, they are loaded
    /// afresh and the context is tried once more, provided no agent is
    /// resident: a reload would page out this model's agents, and another
    /// model's agents are a plain reason for the card to be full.
    pub(super) fn create_context_or_reload(
        &mut self,
        model: &str,
        n_ctx: u32,
        kv: KvCacheType,
    ) -> Result<CtxHandle, PagerError> {
        let was_loaded = self.models.get(model).is_some_and(|m| m.handle.is_some());
        let handle = self.model_handle(model)?;
        let mut failure = match self.substrate.create_context_with(handle, n_ctx, kv) {
            Ok(ctx) => return Ok(ctx),
            Err(e) => e,
        };
        // The card had less room than the pager reckoned with, and these
        // hold some of it for convenience only.
        if self.drop_kept_chats("a context could not be created")? {
            failure = match self.substrate.create_context_with(handle, n_ctx, kv) {
                Ok(ctx) => return Ok(ctx),
                Err(e) => e,
            };
        }
        if !(was_loaded && matches!(failure, SubstrateError::Context(_)) && self.may_reload(model))
        {
            return Err(sub(failure));
        }
        jrnl::degraded(
            &mut self.journal,
            format!(
                "context creation failed with no agent resident ({}); reloading {model}",
                substrate_msg(&failure)
            ),
        )?;
        self.last_reload.insert(model.to_string(), (self.clock)());
        self.unload_model(model)?;
        let handle = self.model_handle(model)?;
        self.substrate
            .create_context_with(handle, n_ctx, kv)
            .map_err(sub)
    }

    fn may_reload(&self, model: &str) -> bool {
        let now = (self.clock)();
        self.substrate.reload_recovers_contexts()
            && !self
                .table
                .iter()
                .any(|a| matches!(a.state, AgentState::Resident { .. }))
            && self
                .last_reload
                .get(model)
                .is_none_or(|at| now.saturating_sub(*at) >= RELOAD_INTERVAL_MS)
    }
}
