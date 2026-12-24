//! Basalt boot VRAM: a post-load `nvidia-smi` free sample already excludes
//! the resident pack, so the pager budget must add that occupancy back.

use bloomery_core::gguf::GgufMeta;
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::basalt_boot::{
    basalt_boot_vram_budget, basalt_resident_bytes, basalt_weights_charge_bytes,
};
use bloomery_daemon::pager::Pager;
use bloomery_substrate::fake::FakeSubstrate;

const MIB: u64 = 1024 * 1024;
const LIVE_FREE: u64 = 642 * MIB;
const LIVE_RESIDENT: u64 = 14_848 * MIB;
const LIVE_WEIGHTS: u64 = 8_540 * MIB;

fn meta() -> GgufMeta {
    GgufMeta {
        arch: "qwen4exp".into(),
        layers: 40,
        attention_layers: 10,
        kv_heads: 2,
        head_dim: 256,
        training_ctx: 1_048_576,
        weights_bytes: 20 * 1024 * MIB,
        value_length: None,
        recurrent_state_bytes: 1024,
    }
}

fn pager_with_budget(
    budget: Option<u64>,
    weights: Option<u64>,
) -> (std::path::PathBuf, Pager<FakeSubstrate>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("bloomery-basalt-vram-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("images")).unwrap();
    let mut pager = Pager::new(
        FakeSubstrate::new(),
        journal,
        images,
        Box::new(move || budget),
    );
    pager.set_overhead_bytes(1024 * MIB);
    pager.set_ctx_overhead_bytes(384 * MIB);
    pager.set_allow_unprofiled(true);
    let pack = dir.join("qwen4.basalt");
    std::fs::write(&pack, b"pack").unwrap();
    pager.register_model("qwen4", &pack, meta(), None).unwrap();
    pager
        .apply_measured_geometry("qwen4", 20_480, 1024)
        .unwrap();
    pager.set_model_tuning("qwen4", None, weights).unwrap();
    (dir, pager)
}

#[test]
fn spawned_post_load_probe_without_credit_collapses_the_window() {
    let (dir, mut pager) = pager_with_budget(Some(LIVE_FREE), Some(LIVE_WEIGHTS));
    let agent = pager.create_agent("qwen4", 100, None, 1000).unwrap();
    assert_eq!(agent.window_tokens, 0);
    assert_eq!(agent.bound_by, "vram");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn spawned_resident_credit_restores_a_real_window() {
    let charge = basalt_weights_charge_bytes(None, LIVE_WEIGHTS);
    let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), charge.unwrap());
    let budget = basalt_boot_vram_budget(Some(LIVE_FREE), resident);
    let (dir, mut pager) = pager_with_budget(budget, charge);
    let agent = pager.create_agent("qwen4", 100, None, 1000).unwrap();
    assert!(
        agent.window_tokens > 0,
        "spawned Basalt already in VRAM must not window at 0, got {}",
        agent.window_tokens
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn attached_resident_credit_restores_a_real_window() {
    let charge = basalt_weights_charge_bytes(None, LIVE_WEIGHTS);
    let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), charge.unwrap());
    let budget = basalt_boot_vram_budget(Some(LIVE_FREE), resident);
    let (dir, mut pager) = pager_with_budget(budget, charge);
    let agent = pager.create_agent("qwen4", 100, None, 1000).unwrap();
    assert!(
        agent.window_tokens > 0,
        "attached base_url Basalt already in VRAM must not window at 0, got {}",
        agent.window_tokens
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn declared_weights_override_is_honored_after_resident_credit() {
    let charge = basalt_weights_charge_bytes(Some(12_288), LIVE_WEIGHTS);
    let resident = basalt_resident_bytes(Some(LIVE_RESIDENT), charge.unwrap());
    let budget = basalt_boot_vram_budget(Some(LIVE_FREE), resident);
    let (dir, mut pager) = pager_with_budget(budget, charge);
    let agent = pager.create_agent("qwen4", 100, None, 1000).unwrap();
    assert!(agent.window_tokens > 0, "{}", agent.window_tokens);
    assert_eq!(agent.bound_by, "vram");

    let geometry_charge = basalt_weights_charge_bytes(None, LIVE_WEIGHTS);
    let geometry_resident = basalt_resident_bytes(Some(LIVE_RESIDENT), geometry_charge.unwrap());
    let geometry_budget = basalt_boot_vram_budget(Some(LIVE_FREE), geometry_resident);
    let (dir2, mut geometry_pager) = pager_with_budget(geometry_budget, geometry_charge);
    let geometry_agent = geometry_pager
        .create_agent("qwen4", 100, None, 1000)
        .unwrap();
    assert!(
        agent.window_tokens < geometry_agent.window_tokens,
        "declared 12288 MiB must charge more than geometry's {} B: declared window {}, geometry window {}",
        LIVE_WEIGHTS,
        agent.window_tokens,
        geometry_agent.window_tokens
    );
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(dir2);
}
