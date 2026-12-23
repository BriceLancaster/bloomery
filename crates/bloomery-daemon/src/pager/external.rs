//! Live used-sample admission check.
//!
//! The boot-time `free_vram` closure stays the static budget. This module
//! samples driver used-bytes only at `place`, and only to compute the
//! external residual. A missing or self-contradictory sample stays `None`.
//! Boot occupancy is already reflected in the free budget, so the fit
//! decision uses post-boot growth, not the absolute used sample.
//! Bloomery's own process memory is subtracted from the driver total so
//! uncharged context bytes are not treated as outside growth.

use bloomery_substrate::Substrate;

use super::journal as jrnl;
use super::{Pager, PagerError, UsedVramFn};

/// Outcome of the admission-time external residual check.
pub(super) enum ExternalAdmission {
    /// Probe unwired, or residual measured and fits beside current charges.
    Proceed,
    /// Sample missing or self-contradictory: cap residency at one agent.
    UnmeasuredCap,
}

impl<S: Substrate> Pager<S> {
    /// Installs the live used-bytes probe sampled at admission.
    ///
    /// The sample is used only to compute external bytes. It does not
    /// replace [`Pager::new`]'s boot-time `free_vram` budget and is never
    /// subtracted from it.
    pub fn set_used_vram(&mut self, used_vram: UsedVramFn) {
        self.used_vram = used_vram;
        self.used_vram_wired = true;
    }

    /// Installs the live sample of bloomery's own process GPU memory.
    pub fn set_own_vram(&mut self, own_vram: UsedVramFn) {
        self.own_vram = own_vram;
    }

    /// Records the one-shot outside used-bytes sample taken at boot.
    ///
    /// `None` means that sample was missing. The admission check then
    /// cannot tell boot occupancy from later growth, so it degrades like
    /// any other unmeasured used sample.
    pub fn set_boot_used_bytes(&mut self, boot_used_bytes: Option<u64>) {
        self.boot_used_bytes = boot_used_bytes;
    }

    /// Bytes this pager has already charged: loaded effective weights plus
    /// resident reservations. The same two sums placement already uses.
    pub(super) fn charged_bytes(&self) -> u64 {
        self.loaded_weights_bytes()
            .saturating_add(self.resident_reserved_bytes())
    }

    /// Samples used bytes and decides whether this admission may proceed
    /// on the static budget, must fall back to the unmeasured cap, or
    /// must refuse because post-boot external growth leaves no room for
    /// the new demand.
    ///
    /// Does not read `memory.free`. The static budget is consulted only
    /// when growth was actually measured, and only as the boot-time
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
        let growth = match (
            outside_used_bytes((self.used_vram)(), (self.own_vram)()),
            self.boot_used_bytes,
        ) {
            (Some(external), Some(boot_external)) => Some(external.saturating_sub(boot_external)),
            _ => None,
        };
        match growth {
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
            Some(growth) => {
                if let Some(total) = self.probe_free_vram()? {
                    if growth.saturating_add(charged).saturating_add(demand) > total {
                        jrnl::scheduler_decision(&mut self.journal, id, "refuse", &[])?;
                        let free = total.saturating_sub(charged).saturating_sub(growth);
                        let detail = format!(
                            "external vram: needed {demand} B, growth {growth} B, \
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

/// Outside bytes: driver used minus bloomery's own process memory.
/// `None` when either sample is missing or own exceeds the driver total.
fn outside_used_bytes(used_bytes: Option<u64>, own_bytes: Option<u64>) -> Option<u64> {
    let used = used_bytes?;
    let own = own_bytes?;
    if used < own {
        return None;
    }
    Some(used - own)
}
