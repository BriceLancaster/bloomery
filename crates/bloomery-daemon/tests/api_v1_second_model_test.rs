//! Anonymous `/v1` calls to a second model while the first one's weights
//! are loaded.
//!
//! The automatic window used to count only the called model's own weights,
//! so it filled room the other model held and every call was refused (GPU
//! run, Dec 25, 2026: 13.0 GB asked for, 10.5 GB free).
//!
//! `meta` costs 57,344 bytes a token and has a 4096-token training context,
//! 224 MiB in all.

mod common;

use std::sync::Mutex;

use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::dispatch_v1_fake;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, pager_in, write_gguf};

const MIB: u64 = 1024 * 1024;

/// Models `a` and `b`, 200 MiB each.
fn two_models(tag: &str, budget: u64) -> Mutex<Pager<FakeSubstrate>> {
    let dir = fresh_dir(tag);
    let (mut p, _, _) = pager_in(&dir, 8, Some(budget));
    for name in ["a", "b"] {
        let gguf = write_gguf(&dir, &format!("{name}.gguf"), name.as_bytes());
        p.register_model(name, &gguf, meta(200 * MIB), None)
            .unwrap();
    }
    Mutex::new(p)
}

fn chat(pager: &Mutex<Pager<FakeSubstrate>>, model: &str) -> (u16, String) {
    let body = format!(
        r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}],"max_tokens":4}}"#
    );
    dispatch_v1_fake(pager, "POST", "/v1/chat/completions", &body, None)
}

fn windows(pager: &Mutex<Pager<FakeSubstrate>>) -> Vec<u32> {
    pager.lock().unwrap().substrate().create_n_ctx().to_vec()
}

#[test]
fn a_second_model_gets_a_window_that_fits_beside_the_first() {
    let pager = two_models("bloomery-v1-second-model", 500 * MIB);
    for model in ["a", "b", "a", "b"] {
        let (status, body) = chat(&pager, model);
        assert_eq!(status, 200, "{model}: {body}");
    }
    // Alone, `a` gets its training context; beside another model, each gets
    // the 100 MiB both sets of weights leave.
    assert_eq!(windows(&pager), [4096, 1828, 1828, 1828]);
}

#[test]
fn a_model_alone_keeps_its_window() {
    let pager = two_models("bloomery-v1-one-model", 500 * MIB);
    for _ in 0..2 {
        assert_eq!(chat(&pager, "a").0, 200);
    }
    assert_eq!(windows(&pager), [4096, 4096]);
}

/// No window fits: the refusal has to be about room, not about a prompt
/// that is too long for a window of zero.
#[test]
fn a_second_model_that_cannot_fit_at_all_is_refused_for_room() {
    let pager = two_models("bloomery-v1-second-model-full", 380 * MIB);
    assert_eq!(chat(&pager, "a").0, 200);
    let (status, body) = chat(&pager, "b");
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("residency_refused"), "{body}");
}

/// A created agent keeps its window for life, so it is still sized without
/// the other model, whose weights may be gone tomorrow (CARRIED-DEBT.md,
/// item 7).
#[test]
fn a_created_agent_is_still_sized_as_if_alone() {
    let pager = two_models("bloomery-second-model-agent", 500 * MIB);
    assert_eq!(chat(&pager, "a").0, 200);
    let info = pager
        .lock()
        .unwrap()
        .create_agent("b", 50, None, 10_000)
        .unwrap();
    assert_eq!(info.window_tokens, 4096);
}
