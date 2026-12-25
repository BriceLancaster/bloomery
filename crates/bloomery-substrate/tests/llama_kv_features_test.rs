//! Live llama.cpp checks for the KV-cache batch: a q8_0 cache, the token
//! log (adopt after restore, re-prefill into a fresh context) and the
//! measured device footprint.
//!
//! Same gating as `llama_live_test.rs`, and its own file for the same reason
//! (the llama backend initialises once per process): `#[ignore]`d and
//! env-gated. Requires `BLOOMERY_LIVE=1`, `BLOOMERY_TEST_GGUF=/path/to/model.gguf`
//! and `--features llama` (add `,vulkan` for GPU offload). Runs on CPU too; the
//! device-footprint half then reports `None` and says so.
#![cfg(feature = "llama")]

use bloomery_substrate::{llama::LlamaSubstrate, KvCacheType, Substrate};

#[test]
#[ignore]
fn live_q8_0_token_log_and_measured_footprint() {
    if std::env::var("BLOOMERY_LIVE").as_deref() != Ok("1") {
        eprintln!("SKIPPED: BLOOMERY_LIVE unset");
        return;
    }
    let gguf = std::env::var("BLOOMERY_TEST_GGUF").expect("set BLOOMERY_TEST_GGUF");
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(std::path::Path::new(&gguf), 99).unwrap();

    // The token log grows by exactly what was decoded.
    let c = s.create_context(m, 256).unwrap();
    assert_eq!(s.context_tokens(c), Some(Vec::new()));
    let r = s.infer(c, "Hello there", 6, None).unwrap();
    let log = s.context_tokens(c).expect("a context we built has a log");
    let decoded = r.prompt_tokens.unwrap() + r.completion_tokens.unwrap();
    assert!(
        log.len() == decoded as usize || log.len() + 1 == decoded as usize,
        "log {} vs {} decoded (an end-of-generation token is counted but never fed)",
        log.len(),
        decoded
    );

    // Measured footprint: Some on a GPU, None on CPU.
    match s.context_device_bytes(c) {
        Some(bytes) => eprintln!("measured context footprint: {bytes} B"),
        None => eprintln!("no GPU device reported memory: footprint unmeasured (CPU build)"),
    }

    // Restore, then adopt the log: the right length is accepted, a wrong one
    // refused.
    let image = s.save_state(c).unwrap();
    let c2 = s.create_context(m, 256).unwrap();
    s.load_state(c2, &image).unwrap();
    assert_eq!(
        s.context_tokens(c2),
        None,
        "a restored cache's log is unknown"
    );
    assert!(s.adopt_tokens(c2, &log[1..]).is_err());
    s.adopt_tokens(c2, &log).unwrap();
    assert_eq!(s.context_tokens(c2), Some(log.clone()));

    // Re-prefill the log into a fresh context: same log, and it continues
    // exactly as the restored one does (greedy sampling, same cache).
    let c3 = s.create_context(m, 256).unwrap();
    assert!(s.prefill_tokens(c3, &log).unwrap());
    assert_eq!(s.context_tokens(c3), Some(log.clone()));
    let from_image = s.infer(c2, " and", 6, None).unwrap();
    let from_log = s.infer(c3, " and", 6, None).unwrap();
    assert_eq!(
        from_image.text, from_log.text,
        "a re-prefilled cache must continue the way the restored image does"
    );
    // A non-empty context refuses a prefill.
    assert!(s.prefill_tokens(c3, &log).is_err());

    // A q8_0 cache builds and infers.
    assert!(s.supports_kv_cache_type(KvCacheType::Q8_0));
    let q8 = s.create_context_with(m, 256, KvCacheType::Q8_0).unwrap();
    let rq = s.infer(q8, "Hello there", 6, None).unwrap();
    assert!(rq.completion_tokens.is_some());
}
