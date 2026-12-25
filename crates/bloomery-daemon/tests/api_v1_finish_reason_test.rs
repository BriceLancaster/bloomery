//! `/v1`'s `finish_reason` says whether `max_tokens` cut the reply off.
//!
//! kvpress (Dec 25, 2026) found every reply labelled `"stop"`, including 201
//! that ran to `max_tokens`, so an OpenAI client could not tell a cut reply
//! from a whole one. The fixture's scripted replies are 4 tokens long.

use bloomery_daemon::test_support::{dispatch_v1_fake, fake_pager_for_v1};
use bloomery_substrate::Reply;

fn chat(max_tokens: u32, stream: bool) -> String {
    format!(
        r#"{{"model":"qwen","messages":[{{"role":"user","content":"hi"}}],"max_tokens":{max_tokens},"stream":{stream}}}"#
    )
}

fn finish_of(body: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    v["choices"][0]["finish_reason"]
        .as_str()
        .unwrap()
        .to_string()
}

/// The last SSE chunk before `[DONE]` carries the finish reason.
fn sse_finish_of(body: &str) -> String {
    let last = body
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .last()
        .unwrap();
    finish_of(last)
}

#[test]
fn a_reply_that_reached_max_tokens_finishes_with_length() {
    let (dir, pager) = fake_pager_for_v1();
    let (st, body) = dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &chat(4, false),
        None,
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(finish_of(&body), "length");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_reply_that_ended_under_max_tokens_finishes_with_stop() {
    let (dir, pager) = fake_pager_for_v1();
    let (st, body) = dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &chat(16, false),
        None,
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(finish_of(&body), "stop");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_streamed_final_chunk_carries_the_same_finish_reason() {
    let (dir, pager) = fake_pager_for_v1();
    let (st, body) = dispatch_v1_fake(&pager, "POST", "/v1/chat/completions", &chat(4, true), None);
    assert_eq!(st, 200, "{body}");
    assert_eq!(sse_finish_of(&body), "length");
    let (st, body) = dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &chat(16, true),
        None,
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(sse_finish_of(&body), "stop");
    let _ = std::fs::remove_dir_all(dir);
}

/// The fallback template's turn boundary landing on the last allowed token
/// is a reply that ended on its own, not one the cap cut off.
#[test]
fn a_stop_string_on_the_last_token_is_still_stop() {
    let (dir, pager) = fake_pager_for_v1();
    {
        let mut p = pager.lock().unwrap();
        // Replace the fixture's generic replies so this one is next.
        p.substrate_mut().clear_script();
        p.substrate_mut().script_reply(Reply {
            text: "done\nuser:".into(),
            prompt_tokens: Some(8),
            completion_tokens: Some(4),
            duration_ms: 1,
        });
    }
    let (st, body) = dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &chat(4, false),
        None,
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(finish_of(&body), "stop");
    let _ = std::fs::remove_dir_all(dir);
}
