//! Live used-sample admission check.
//!
//! The boot-time `free_vram` closure stays the static budget. This module
//! samples driver used-bytes only at `place`, and only to compute the
//! external residual. A missing or self-contradictory sample stays `None`.

use bloomery_core::vram::external_used_bytes;
use bloomery_substrate::Substrate;

use super::journal as jrnl;
use super::{Pager, PagerError, UsedVramFn};

/// Outcome of the admission-time external residual check.
pub(super) enum ExternalAdmission {
    /// Probe unwired, or residual measured and fits beside current charges.
    Proceed,
    /// Sample missing or used below charged: cap residency at one agent.
    UnmeasuredCap,
}

impl<S: Substrate> Pager<S> {
    /// Installs the live used-bytes probe sampled at admission.
    ///
    /// The sample is used only to compute external bytes
    /// (`external_used_bytes`). It does not replace [`Pager::new`]'s
    /// boot-time `free_vram` budget and is never subtracted from it.
    pub fn set_used_vram(&mut self, used_vram: UsedVramFn) {
        self.used_vram = used_vram;
        self.used_vram_wired = true;
    }

    /// Bytes this pager has already charged: loaded effective weights plus
    /// resident reservations. The same two sums placement already uses.
    pub(super) fn charged_bytes(&self) -> u64 {
        self.loaded_weights_bytes()
            .saturating_add(self.resident_reserved_bytes())
    }

    /// Samples used bytes and decides whether this admission may proceed
    /// on the static budget, must fall back to the unmeasured cap, or
    /// must refuse because a measured external residual does not fit.
    ///
    /// Does not read `memory.free`. The static budget is consulted only
    /// when a residual was actually measured, and only as the boot-time
    /// total already stored on the pager.
    pub(super) fn check_external_admission(
        &mut self,
        id: &str,
        demand: u64,
        window_tokens: u32,
    ) -> Result<ExternalAdmission, PagerError> {
        if !self.used_vram_wired {
            return Ok(ExternalAdmission::Proceed);
        }

        let charged = self.charged_bytes();
        match external_used_bytes((self.used_vram)(), charged) {
            None => {
                if !self.external_vram_unmeasured_logged {
                    self.external_vram_unmeasured_logged = true;
                    jrnl::degraded(
                        &mut self.journal,
                        "external vram unmeasured; residency capped at 1 agent".to_string(),
                    )?;
                }
                Ok(ExternalAdmission::UnmeasuredCap)
            }
            Some(external) => {
                if let Some(total) = self.probe_free_vram()? {
                    if external.saturating_add(charged) > total {
                        jrnl::scheduler_decision(&mut self.journal, id, "refuse", &[])?;
                        let free = total.saturating_sub(charged).saturating_sub(external);
                        let detail = format!(
                            "external vram: needed {demand} B, external {external} B, \
                             charged {charged} B vs budget {total} B"
                        );
                        jrnl::refusal(
                            &mut self.journal,
                            id,
                            u64::from(window_tokens),
                            window_tokens,
                            detail,
                        )?;
                        return Err(PagerError::Refused {
                            needed: demand,
                            free,
                            reclaimable: 0,
                            max_placeable_tokens: None,
                        });
                    }
                }
                Ok(ExternalAdmission::Proceed)
            }
        }
    }
}
