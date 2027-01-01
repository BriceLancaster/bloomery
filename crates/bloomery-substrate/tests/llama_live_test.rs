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
        llama::LlamaSubstrate, ChatTurn, InferOptions, Sampling, StopFlag, Substrate,
        SubstrateError,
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

    // The same seed draws the same reply, and another one another.
    let mut sampled = |seed| {
        let c = s.create_context(m, 2048).unwrap();
        let sampling = Sampling {
            temperature: 1.5,
            seed: Some(seed),
            ..Sampling::default()
        };
        let mut opts = InferOptions::new(32);
        opts.sampling = Some(&sampling);
        let reply = s.infer_with(c, "Write a short poem:", opts).unwrap();
        s.destroy_context(c).unwrap();
        reply.text
    };
    let first = sampled(7);
    assert_eq!(first, sampled(7));
    assert_ne!(first, sampled(8));

    // A chat in the model's own format. It ends the reply before it, and
    // only where there is one.
    let turns = [ChatTurn {
        role: "user",
        content: "Again: OK",
    }];
    let chat = s.format_chat(m, &turns, false).expect("a chat model");
    let after = chat.after_reply.as_deref().unwrap();
    assert!(after.ends_with(&chat.text) && after.len() > chat.text.len());
    let count = |s: &LlamaSubstrate, text: &str| s.count_tokens(m, text).unwrap().unwrap();
    let c4 = s.create_context(m, 2048).unwrap();
    for (sent, has_bos) in [(&*chat.text, true), (after, false)] {
        let mut opts = InferOptions::new(8);
        opts.after_reply = Some(after);
        let r4 = s.infer_with(c4, &chat.text, opts).unwrap();
        let bos = r4.prompt_tokens.unwrap() - count(&s, sent);
        assert!(bos <= u32::from(has_bos), "{bos}");
    }

    // Without a format a reply without a word is undone.
    let log = s.context_tokens(c4).unwrap();
    let mut opts = InferOptions::new(8);
    opts.plain_chat = true;
    match s.infer_with(c4, "user: Again\nassistant:", opts) {
        Ok(r5) => assert!(r5.completion_tokens.unwrap() > 0),
        Err(SubstrateError::NoReply) => assert_eq!(s.context_tokens(c4).unwrap(), log),
        Err(e) => panic!("{e:?}"),
    }
}
