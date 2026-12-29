//! A reply that somebody hears as it is made, and one that nobody wants any
//! more (`Pager::infer_with`). GPU-free.

mod common;

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::pager::*;
use bloomery_substrate::{InferOptions, StopFlag};
use common::pager::{fresh_dir, meta, ok, pager_in, write_gguf};

#[test]
fn a_stopped_reply_costs_nothing_and_is_forgotten() {
    let dir = fresh_dir("bloomery-stop-reply");
    let (mut p, jpath, _) = pager_in(&dir, 1, Some(1 << 30));
    let gguf = write_gguf(&dir, "fake.gguf", b"w");
    p.register_model("qwen", &gguf, meta(1000), None).unwrap();
    let a = p.create_agent("qwen", 100, Some(1_000), 10_000).unwrap().id;
    p.infer(&a, "remember HERON", 16, None).unwrap();
    let spent = p.status().agents[0].budget_spent;

    p.substrate_mut().script_reply(ok("one two three"));
    let flag = StopFlag::new();
    let mut heard = String::new();
    let mut hear = |t: &str| {
        heard.push_str(t);
        flag.stop();
    };
    let mut opts = InferOptions::new(16);
    opts.on_text = Some(&mut hear);
    opts.stop_flag = Some(&flag);
    let stopped = p.infer_with(&a, "never mind", opts);
    assert!(matches!(stopped, Err(PagerError::Stopped)), "{stopped:?}");
    assert_eq!(heard, "one ");

    let status = p.status();
    assert_eq!(status.agents[0].state, "resident");
    assert!(!status.agents[0].memory_lost);
    assert_eq!(status.agents[0].budget_spent, spent);
    assert_eq!(p.substrate().ctx_history(1), Some("remember HERON"));
    let failed: Vec<_> = replay(&jpath)
        .unwrap()
        .into_iter()
        .filter_map(|e| match e {
            Event::InferFailed { error, .. } => Some(error),
            _ => None,
        })
        .collect();
    assert_eq!(failed, ["stopped"], "the started reply has its end");

    p.substrate_mut().script_reply(ok("HERON"));
    assert_eq!(p.infer(&a, "which word?", 16, None).unwrap().text, "HERON");
}
