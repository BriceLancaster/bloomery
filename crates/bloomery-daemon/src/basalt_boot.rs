//! Boot-time VRAM accounting for a native Basalt substrate.
//!
//! llama.cpp boots probe free VRAM before weights are loaded, then the pager
//! subtracts those weights once. A Basalt boot starts or attaches to a server
//! first, so the `nvidia-smi` free sample already excludes Basalt's resident
//! weights and preallocated buffers. Adding that occupancy back reconstructs
//! the same pre-load budget the pager expects, for both a spawned child and
//! an attached `base_url` server.

use bloomery_core::geometry::{usable_window, GeometryInput, Window};

const MIB: u64 = 1024 * 1024;

/// Bytes the pager will charge as this model's weights.
///
/// An explicit `weights_vram_mib` wins. Otherwise a positive geometry
/// measurement is used. `None` means neither was declared, and the pager
/// falls back to the pack file size.
pub fn basalt_weights_charge_bytes(
    declared_mib: Option<u64>,
    geometry_weights_vram_bytes: u64,
) -> Option<u64> {
    declared_mib
        .map(|mib| mib.saturating_mul(MIB))
        .or(if geometry_weights_vram_bytes > 0 {
            Some(geometry_weights_vram_bytes)
        } else {
            None
        })
}

/// Occupancy to credit back into the free-VRAM sample.
///
/// A positive process sample is the live card occupancy (weights plus
/// Basalt's preallocated buffers). A missing or zero sample falls back to
/// the weights charge so those weights are still not subtracted twice.
pub fn basalt_resident_bytes(process_vram_bytes: Option<u64>, weights_charge_bytes: u64) -> u64 {
    match process_vram_bytes {
        Some(bytes) if bytes > 0 => bytes,
        _ => weights_charge_bytes,
    }
}

/// Reconstruct the pager's static budget after Basalt is already resident.
///
/// `None` stays unmeasured. A measured free sample grows by the resident
/// bytes that the probe already excluded.
pub fn basalt_boot_vram_budget(probed_free: Option<u64>, resident_bytes: u64) -> Option<u64> {
    probed_free.map(|free| free.saturating_add(resident_bytes))
}

/// Daemon GPU memory plus every Basalt PID that holds the already-loaded pack.
///
/// A missing sample on either side stays unmeasured (`None`), never a
/// confident zero for a process the driver did not report.
pub fn own_vram_with_basalt(daemon_own: Option<u64>, basalt_own: Option<u64>) -> Option<u64> {
    Some(daemon_own?.saturating_add(basalt_own?))
}

/// Bytes Basalt holds right now, for the live own-memory sample.
///
/// `find_pids` is called on every sample. A GPU swap stops Basalt and starts
/// it again under a new PID, so a list captured at boot would report zero and
/// the restored server would look like another program's memory.
///
/// `identified_at_boot` keeps the live sample on the same footing as the boot
/// baseline. When boot could name Basalt, failing to name it now is unmeasured
/// (`None`). When boot could not, its bytes are already inside the external
/// baseline, so they stay there and count as zero here.
pub fn live_basalt_bytes(
    identified_at_boot: bool,
    find_pids: impl Fn() -> Vec<u32>,
    sum_bytes: impl Fn(&[u32]) -> Option<u64>,
) -> Option<u64> {
    if !identified_at_boot {
        return Some(0);
    }
    sum_bytes(&find_pids())
}

/// Parse `host:port` out of a Basalt `base_url`, falling back to `default_port`.
pub fn basalt_listen_port(base_url: Option<&str>, default_port: u16) -> u16 {
    let Some(url) = base_url else {
        return default_port;
    };
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let hostport = rest.split('/').next().unwrap_or(rest);
    hostport
        .rsplit_once(':')
        .and_then(|(_, port)| port.parse().ok())
        .unwrap_or(default_port)
}

/// Window the pager would compute from a reconstructed Basalt boot budget.
pub fn basalt_boot_window(
    probed_free: Option<u64>,
    resident_bytes: u64,
    weights_bytes: u64,
    overhead_bytes: u64,
    ctx_overhead_bytes: u64,
    kv_per_token: u64,
    training_ctx: u32,
) -> Window {
    usable_window(&GeometryInput {
        training_ctx,
        kv_per_token,
        weights_bytes,
        free_vram_bytes: basalt_boot_vram_budget(probed_free, resident_bytes),
        overhead_bytes,
        ctx_overhead_bytes,
        user_cap: None,
        measured_ceiling: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bloomery_core::geometry::BoundBy;

    const MIB: u64 = 1024 * 1024;
    /// Live RTX 5080 sample after Basalt had already loaded the pack.
    const LIVE_FREE: u64 = 642 * MIB;
    const LIVE_RESIDENT: u64 = 14_848 * MIB;
    const LIVE_WEIGHTS: u64 = 8_540 * MIB;
    const LIVE_OVERHEAD: u64 = 1024 * MIB;
    const LIVE_CTX_OVERHEAD: u64 = 384 * MIB;
    const LIVE_KV_PER_TOKEN: u64 = 20_480;
    const LIVE_TRAINING_CTX: u32 = 65_536;

    fn live_window(resident_bytes: u64, weights_bytes: u64) -> Window {
        basalt_boot_window(
            Some(LIVE_FREE),
            resident_bytes,
            weights_bytes,
            LIVE_OVERHEAD,
            LIVE_CTX_OVERHEAD,
            LIVE_KV_PER_TOKEN,
            LIVE_TRAINING_CTX,
        )
    }

    #[test]
    fn spawned_basalt_already_resident_does_not_collapse_the_window() {
        let raw = live_window(0, LIVE_WEIGHTS);
        assert_eq!(raw.tokens, 0, "the uncorrected post-load probe binds at 0");
        assert_eq!(raw.bound_by, BoundBy::Vram);

        let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), LIVE_WEIGHTS);
        let fixed = live_window(resident, LIVE_WEIGHTS);
        assert!(
            fixed.tokens > 0,
            "spawned Basalt already in VRAM must leave a real window, got {}",
            fixed.tokens
        );
        assert_eq!(
            basalt_boot_vram_budget(Some(LIVE_FREE), resident),
            Some(LIVE_FREE + LIVE_RESIDENT)
        );
    }

    #[test]
    fn attached_basalt_already_resident_does_not_collapse_the_window() {
        let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), LIVE_WEIGHTS);
        let fixed = live_window(resident, LIVE_WEIGHTS);
        assert!(
            fixed.tokens > 0,
            "attached base_url Basalt already in VRAM must leave a real window, got {}",
            fixed.tokens
        );
        assert_ne!(fixed.bound_by, BoundBy::Vram);
    }

    #[test]
    fn declared_weights_override_is_charged_once_against_the_reconstructed_budget() {
        let declared = basalt_weights_charge_bytes(Some(12_288), LIVE_WEIGHTS).unwrap();
        assert_eq!(declared, 12_288 * MIB);
        let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), declared);
        let window = live_window(resident, declared);
        assert!(
            window.tokens > 0,
            "declared weights_vram_mib must still leave a window, got {}",
            window.tokens
        );
        let remaining = (LIVE_FREE + LIVE_RESIDENT)
            .saturating_sub(declared)
            .saturating_sub(LIVE_OVERHEAD)
            .saturating_sub(LIVE_CTX_OVERHEAD);
        let vram_tokens = (remaining / LIVE_KV_PER_TOKEN) as u32;
        assert_eq!(window.tokens, vram_tokens.min(LIVE_TRAINING_CTX));
    }

    #[test]
    fn missing_process_sample_still_credits_the_weights_charge() {
        let charge = basalt_weights_charge_bytes(None, LIVE_WEIGHTS).unwrap();
        assert_eq!(basalt_resident_bytes(None, charge), LIVE_WEIGHTS);
        assert_eq!(basalt_resident_bytes(Some(0), charge), LIVE_WEIGHTS);
    }

    #[test]
    fn unmeasured_free_vram_stays_unmeasured() {
        assert_eq!(basalt_boot_vram_budget(None, LIVE_RESIDENT), None);
    }

    #[test]
    fn own_vram_adds_basalt_to_the_daemon_sample() {
        assert_eq!(
            own_vram_with_basalt(Some(0), Some(LIVE_RESIDENT)),
            Some(LIVE_RESIDENT)
        );
        assert_eq!(own_vram_with_basalt(Some(0), None), None);
        assert_eq!(own_vram_with_basalt(None, Some(LIVE_RESIDENT)), None);
    }

    #[test]
    fn live_basalt_bytes_follow_the_boot_baseline() {
        let sum = |pids: &[u32]| (!pids.is_empty()).then_some(LIVE_RESIDENT);
        assert_eq!(
            live_basalt_bytes(true, || vec![7], sum),
            Some(LIVE_RESIDENT)
        );
        assert_eq!(live_basalt_bytes(true, Vec::new, sum), None);
        assert_eq!(live_basalt_bytes(false, || vec![7], sum), Some(0));
    }

    #[test]
    fn listen_port_comes_from_base_url_or_the_configured_default() {
        assert_eq!(basalt_listen_port(None, 8082), 8082);
        assert_eq!(
            basalt_listen_port(Some("http://127.0.0.1:8099"), 8082),
            8099
        );
        assert_eq!(
            basalt_listen_port(Some("http://127.0.0.1:8099/v1"), 8082),
            8099
        );
    }
}
