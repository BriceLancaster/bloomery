//! Live llama.cpp substrate test: lifecycle and the stats contract.
//!
//! This and `llama_semantic_test.rs` are the only tests in the workspace that
//! need a GPU, a real GGUF and the `llama` feature; everything else stays
//! GPU-free. Both are `#[ignore]`d *and* env-gated so neither `cargo test` nor
//! `cargo test -- --ignored` can run them by accident.
//!
//! Requires: `BLOOMERY_LIVE=1`, `BLOOMERY_TEST_GGUF=/path/to/model.gguf`,
//! with a chat template, and `--features llama` (add `,vulkan` for GPU offload).
//!
//! The semantic test lives in a *separate* file on purpose: `LlamaBackend`
//! initialisation is process-global, so two live tests in one binary race and
//! the loser gets `BackendAlreadyInitialized`. Cargo runs each integration
//! test binary as its own process, sequentially, which sidesteps that (and
//! frees the model's VRAM between the two).
#![cfg(feature = "llama")]

#[test]
#[ignore]
fn live_infer_reports_stats_and_state_round_trips() {
    if std::env::var("BLOOMERY_LIVE").as_deref() != Ok("1") {
        // Say so out loud: an env-gated test that silently returns reads as a
        // pass, and a green suite that never ran the GPU is a false green.
        eprintln!("SKIPPED: BLOOMERY_LIVE unset");
        return;
    }
    use bloomery_substrate::{
        llama::LlamaSubstrate, InferOptions, StopFlag, Substrate, SubstrateError,
    };
    let gguf = std::env::var("BLOOMERY_TEST_GGUF").expect("set BLOOMERY_TEST_GGUF");
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(std::path::Path::new(&gguf), 99).unwrap();
    let c = s.create_context(m, 2048).unwrap();
    let r = s.infer(c, "Reply with exactly: OK", 8, None).unwrap();
    assert!(
        r.prompt_tokens.is_some() && r.completion_tokens.is_some(),
        "real counts by construction — we count decoded tokens ourselves"
    );
    let img = s.save_state(c).unwrap();
    assert!(!img.is_empty());
    let log = s.context_tokens(c).unwrap();
    s.destroy_context(c).unwrap();
    let c2 = s.create_context(m, 2048).unwrap();
    s.load_state(c2, &img).unwrap();
    let r2 = s.infer(c2, " Again: OK", 8, None).unwrap(); // continues on restored KV
    assert!(r2.completion_tokens.unwrap() > 0);

    // A reply ended early is undone, so asking again gives the same reply,
    // and its pieces join to the text. A model with a running state cannot
    // go back, and reads its token log again instead.
    let c3 = s.create_context(m, 2048).unwrap();
    s.load_state(c3, &img).unwrap();
    s.adopt_tokens(c3, &log).unwrap();
    let flag = StopFlag::new();
    let mut hear = |_: &str| flag.stop();
    let mut opts = InferOptions::new(8);
    opts.on_text = Some(&mut hear);
    opts.stop_flag = Some(&flag);
    let stopped = s.infer_with(c3, " Again: OK", opts);
    assert!(
        matches!(stopped, Err(SubstrateError::Stopped)),
        "{stopped:?}"
    );
    assert_eq!(s.context_tokens(c3).unwrap(), log);
    assert_eq!(s.save_state(c3).unwrap().len(), img.len());
    let mut heard = String::new();
    let mut hear = |t: &str| heard.push_str(t);
    let mut opts = InferOptions::new(8);
    opts.on_text = Some(&mut hear);
    let r3 = s.infer_with(c3, " Again: OK", opts).unwrap();
    assert_eq!(r3.text, r2.text);
    assert_eq!(heard, r3.text);

    // In a plain chat what the model said before is ended first: a line
    // break and the token for it come on top of the prompt. A reply without
    // a word is undone.
    let c4 = s.create_context(m, 2048).unwrap();
    s.load_state(c4, &img).unwrap();
    s.adopt_tokens(c4, &log).unwrap();
    let mut opts = InferOptions::new(8);
    opts.plain_chat = true;
    match s.infer_with(c4, " Again: OK", opts) {
        Ok(r4) => {
            assert!(r4.prompt_tokens.unwrap() > r2.prompt_tokens.unwrap());
            let now = s.context_tokens(c4).unwrap();
            assert_eq!(now[..log.len()], log);
        }
        Err(SubstrateError::NoReply) => assert_eq!(s.context_tokens(c4).unwrap(), log),
        Err(e) => panic!("{e:?}"),
    }
    let c5 = s.create_context(m, 2048).unwrap();
    let mut first = InferOptions::new(8);
    first.plain_chat = true;
    if let Ok(r5) = s.infer_with(c5, "Reply with exactly: OK", first) {
        assert_eq!(r5.prompt_tokens, r.prompt_tokens, "nothing to end yet");
    }
}
