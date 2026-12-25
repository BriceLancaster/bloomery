//! Live llama.cpp checks for the two vocabulary reads the pager and `/v1`
//! use: `count_tokens` (the prompt pre-check) and `control_tokens` (what a
//! chat message's text is defused against).
//!
//! Same gating as `llama_live_test.rs`, and its own file for the same reason
//! (the llama backend initialises once per process): `#[ignore]`d and
//! env-gated. Requires `BLOOMERY_LIVE=1`, `BLOOMERY_TEST_GGUF=/path/to/model.gguf`
//! and `--features llama`. CPU is enough.
#![cfg(feature = "llama")]

use bloomery_substrate::defuse::defuse_control_tokens;
use bloomery_substrate::{llama::LlamaSubstrate, Substrate};

#[test]
#[ignore]
fn live_count_and_control_tokens() {
    if std::env::var("BLOOMERY_LIVE").as_deref() != Ok("1") {
        eprintln!("SKIPPED: BLOOMERY_LIVE unset");
        return;
    }
    let gguf = std::env::var("BLOOMERY_TEST_GGUF").expect("set BLOOMERY_TEST_GGUF");
    let mut s = LlamaSubstrate::new().unwrap();
    let m = s.load_model(std::path::Path::new(&gguf), 0).unwrap();

    // The count is what infer decodes, minus the BOS infer adds to an empty
    // cache when the vocabulary asks for one (Qwen's does not).
    let text = "The quick brown fox jumps over the lazy dog.";
    let counted = s.count_tokens(m, text).unwrap().expect("llama can count");
    let c = s.create_context(m, 256).unwrap();
    let r = s.infer(c, text, 1, None).unwrap();
    let decoded = r.prompt_tokens.unwrap();
    assert!(
        decoded == counted || decoded == counted + 1,
        "decoded {decoded}, counted {counted}: at most a BOS apart"
    );

    // Every model has some control tokens; whatever they are, a message that
    // writes one does not tokenize to it once defused.
    let control = s.control_tokens(m);
    eprintln!(
        "{} control tokens, e.g. {:?}",
        control.len(),
        control.iter().take(5).collect::<Vec<_>>()
    );
    assert!(
        !control.is_empty(),
        "no control tokens read from the vocabulary"
    );
    for token in control
        .iter()
        .filter(|t| t.chars().nth(1).is_some())
        .take(20)
    {
        let as_is = s.count_tokens(m, token).unwrap().unwrap();
        assert_eq!(as_is, 1, "{token:?} written as text is one control token");
        let defused = defuse_control_tokens(token, &control);
        assert_ne!(&defused, token);
        let broken = s.count_tokens(m, &defused).unwrap().unwrap();
        assert!(broken > 1, "{token:?} defused still tokenized as one token");
    }

    // User-defined tokens are read too (this vocab may have none).
    eprintln!("{} user-defined tokens", s.user_defined_tokens(m).len());

    s.unload_model(m).unwrap();
    assert!(s.control_tokens(m).is_empty(), "forgotten with the model");
    assert!(
        s.user_defined_tokens(m).is_empty(),
        "forgotten with the model"
    );
}
