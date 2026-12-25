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
use super::unmeasured_log::UnmeasuredLog;
use super::{Pager, PagerError, UsedVramFn};

/// Outcome of the admission-time external residual check.
pub(super) enum ExternalAdmission {
    /// Outside bytes that appeared after boot. Zero when the probe is
    /// unwired or nothing grew. Placement holds these back from the budget.
    Growth(u64),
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

    /// Samples used bytes and reports post-boot external growth, or that it
    /// could not be measured.
    ///
    /// This never refuses. Growth shrinks the room placement plans against,
    /// and the planner still decides whether evicting a resident makes the
    /// request fit. Does not read `memory.free`.
    pub(super) fn sample_external_growth(&mut self) -> Result<ExternalAdmission, PagerError> {
        if !self.used_vram_wired {
            return Ok(ExternalAdmission::Growth(0));
        }
        let external = outside_used_bytes((self.used_vram)(), (self.own_vram)());
        if let (Some(external), Some(boot_external)) = (external, self.boot_used_bytes) {
            self.external_vram_unmeasured_log.measured();
            return Ok(ExternalAdmission::Growth(
                external.saturating_sub(boot_external),
            ));
        }
        // Said per stretch, and rate-limited while one goes on: see
        // `pager::unmeasured_log`. A swap that makes `nvidia-smi` fail for a
        // while is its own stretch, and shows.
        let say = self.external_vram_unmeasured_log.unmeasured((self.clock)());
        if let Some(reason) = UnmeasuredLog::sentence("external vram", &say) {
            jrnl::degraded(&mut self.journal, reason)?;
        }
        Ok(ExternalAdmission::UnmeasuredCap)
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
