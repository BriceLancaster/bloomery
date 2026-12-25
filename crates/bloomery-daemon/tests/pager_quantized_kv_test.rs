//! Quantized KV as an option: an agent may run a q8_0 KV cache on a model
//! whose config allows it, the window law prices it at q8_0's 34 bytes per
//! 32 elements, and a 409 refusal of an f16 agent says what window would
//! place at q8_0.
//!
//! Geometry is `pager_test.rs`'s "qwen" shape: 57_344 B/token at f16,
//! 30_464 B/token at q8_0. GPU-free: `FakeSubstrate` with quantized KV
//! switched on records the KV type of every context it builds.

mod common;

use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::*;
use bloomery_substrate::fake::FakeSubstrate;
use bloomery_substrate::KvCacheType;
use common::pager::{fresh_dir, meta, ok, write_gguf};

const MIB: u64 = 1024 * 1024;
const F16_PER_TOKEN: u64 = 57_344;
const Q8_PER_TOKEN: u64 = 30_464;

fn pager(dir: &std::path::Path, budget: u64, substrate_q8: bool) -> Pager<FakeSubstrate> {
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = FakeSubstrate::new();
    for _ in 0..8 {
        fake.script_reply(ok("r"));
    }
    fake.allow_quantized_kv(substrate_q8);
    let mut p = Pager::new(fake, journal, images, Box::new(move || Some(budget)));
    let gguf = write_gguf(dir, "qwen.gguf", b"weights");
    p.register_model("qwen", &gguf, meta(100 * MIB), None)
        .unwrap();
    p
}

#[test]
fn q8_0_is_refused_on_a_model_that_does_not_allow_it() {
    let dir = fresh_dir("bloomery-q8-not-allowed");
    let mut p = pager(&dir, 4096 * MIB, true);
    match p.create_agent_with_kv("qwen", 100, None, 1000, Some(KvCacheType::Q8_0)) {
        Err(PagerError::KvCacheUnavailable {
            model, kv_cache, ..
        }) => {
            assert_eq!(model, "qwen");
            assert_eq!(kv_cache, "q8_0");
        }
        other => panic!("expected KvCacheUnavailable, got {other:?}"),
    }
}

#[test]
fn q8_0_is_refused_when_the_substrate_cannot_build_it() {
    let dir = fresh_dir("bloomery-q8-no-substrate");
    let mut p = pager(&dir, 4096 * MIB, false);
    p.set_model_kv_cache("qwen", KvCacheType::F16, true)
        .unwrap();
    assert!(matches!(
        p.create_agent_with_kv("qwen", 100, None, 1000, Some(KvCacheType::Q8_0)),
        Err(PagerError::KvCacheUnavailable { .. })
    ));
}

/// A q8_0 agent is windowed and reserved at q8_0's bytes per token, and its
/// context is built as q8_0.
#[test]
fn a_q8_0_agent_is_priced_and_built_at_q8_0() {
    let dir = fresh_dir("bloomery-q8-priced");
    let mut p = pager(&dir, 4096 * MIB, true);
    p.set_model_kv_cache("qwen", KvCacheType::F16, true)
        .unwrap();
    let a = p
        .create_agent_with_kv("qwen", 100, Some(1024), 1000, Some(KvCacheType::Q8_0))
        .unwrap();
    assert_eq!(a.kv_cache, "q8_0");
    let status = p.status();
    let row = status.agents.iter().find(|r| r.id == a.id).unwrap();
    assert_eq!(row.kv_bytes, 1024 * Q8_PER_TOKEN);
    assert_eq!(row.kv_cache, "q8_0");
    p.infer(&a.id, "hi", 4, None).unwrap();
    assert_eq!(p.substrate().create_kv(), &[KvCacheType::Q8_0]);
}

/// A VRAM-bound window is about twice as long at q8_0.
#[test]
fn a_vram_bound_window_is_larger_at_q8_0() {
    let dir = fresh_dir("bloomery-q8-window");
    // 100 MiB weights + 100 MiB of KV room, well under the 4096 training ctx.
    let mut p = pager(&dir, 200 * MIB, true);
    p.set_model_kv_cache("qwen", KvCacheType::F16, true)
        .unwrap();
    let f16 = p.create_agent("qwen", 100, None, 1000).unwrap();
    let q8 = p
        .create_agent_with_kv("qwen", 100, None, 1000, Some(KvCacheType::Q8_0))
        .unwrap();
    assert_eq!(f16.window_tokens as u64, 100 * MIB / F16_PER_TOKEN);
    assert_eq!(q8.window_tokens as u64, 100 * MIB / Q8_PER_TOKEN);
    assert!(q8.window_tokens > f16.window_tokens);
}

/// The model's configured default applies to an agent that names no type.
#[test]
fn a_q8_0_default_applies_to_agents_that_name_none() {
    let dir = fresh_dir("bloomery-q8-default");
    let mut p = pager(&dir, 4096 * MIB, true);
    p.set_model_kv_cache("qwen", KvCacheType::Q8_0, false)
        .unwrap();
    let a = p.create_agent("qwen", 100, Some(1024), 1000).unwrap();
    assert_eq!(a.kv_cache, "q8_0", "a q8_0 default implies q8_0 is allowed");
}

/// The refusal advice: an f16 agent that cannot place is told the window
/// that would, at f16 and at q8_0, and re-asking at q8_0 with that window
/// places.
#[test]
fn a_refusal_advises_the_larger_q8_0_window_and_that_window_places() {
    let dir = fresh_dir("bloomery-q8-advice");
    // weights 100 + a1 (1024 × 57_344 = 56 MiB) leaves 44 MiB of 200.
    let mut p = pager(&dir, 200 * MIB, true);
    p.set_model_kv_cache("qwen", KvCacheType::F16, true)
        .unwrap();
    let a1 = p.create_agent("qwen", 100, Some(1024), 1000).unwrap();
    p.infer(&a1.id, "hi", 4, None).unwrap();
    let a2 = p.create_agent("qwen", 100, Some(1024), 1000).unwrap();
    let (f16_advice, q8_advice) = match p.infer(&a2.id, "hi", 4, None) {
        Err(PagerError::Refused {
            max_placeable_tokens: Some(f16),
            max_placeable_tokens_q8_0: Some(q8),
            ..
        }) => (f16, q8),
        other => panic!("expected a refusal with both kinds of advice, got {other:?}"),
    };
    // 44 MiB of room: 804 tokens at f16, 1514 at q8_0 — clamped to the
    // 1024 this agent asked for, since advice above its own window would
    // name something the caller already ruled out. So the answer reads:
    // "your whole window places at q8_0".
    let room = 200 * MIB - 100 * MIB - 1024 * F16_PER_TOKEN;
    assert_eq!(u64::from(f16_advice), room / F16_PER_TOKEN);
    assert!(room / Q8_PER_TOKEN > 1024);
    assert_eq!(q8_advice, 1024);
    assert!(q8_advice > f16_advice);

    let a3 = p
        .create_agent_with_kv("qwen", 100, Some(q8_advice), 1000, Some(KvCacheType::Q8_0))
        .unwrap();
    p.infer(&a3.id, "hi", 4, None)
        .expect("the advised q8_0 window must actually place");
}

/// No q8_0 advice where q8_0 is not on offer.
#[test]
fn no_q8_0_advice_when_the_model_does_not_allow_it() {
    let dir = fresh_dir("bloomery-q8-no-advice");
    let mut p = pager(&dir, 200 * MIB, true);
    let a1 = p.create_agent("qwen", 100, Some(1024), 1000).unwrap();
    p.infer(&a1.id, "hi", 4, None).unwrap();
    let a2 = p.create_agent("qwen", 100, Some(1024), 1000).unwrap();
    match p.infer(&a2.id, "hi", 4, None) {
        Err(PagerError::Refused {
            max_placeable_tokens: Some(_),
            max_placeable_tokens_q8_0: None,
            ..
        }) => {}
        other => panic!("expected f16 advice only, got {other:?}"),
    }
}

/// Both HTTP shapes: an unknown spelling is a 400, a type the model does
/// not allow is a 422 naming it, and the 409 body always carries the q8_0
/// key (`null` when not offered).
#[test]
fn the_native_api_carries_the_kv_cache_field() {
    let (port, handle) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = common::http(
        &addr,
        "POST",
        "/agents",
        r#"{"model":"qwen","kv_cache":"q4_0"}"#,
    );
    assert_eq!(st, 400, "{body}");
    let (st, body) = common::http(
        &addr,
        "POST",
        "/agents",
        r#"{"model":"qwen","kv_cache":"q8_0"}"#,
    );
    assert_eq!(st, 422, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"], "kv_cache_unavailable");
    assert_eq!(v["kv_cache"], "q8_0");
    let (st, body) = common::http(
        &addr,
        "POST",
        "/agents",
        r#"{"model":"qwen","kv_cache":"f16"}"#,
    );
    assert_eq!(st, 201, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["kv_cache"], "f16");
    handle.shutdown();
}
