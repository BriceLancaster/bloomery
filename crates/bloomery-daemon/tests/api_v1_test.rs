//! The `/v1` OpenAI-compatible shim: the surface, its usage accounting, and
//! the refusals that keep it honest.
//!
//! Every request goes over a real `TcpStream`. `usage` is always the real
//! `VerifiedReply` counts, an oversized prompt is a structured refusal rather
//! than silent truncation (law 2), and every `PagerError` maps to exactly one
//! status and envelope.
//!
//! **Split 2026-09-01** (carried-debt slice D): the unimplemented-field
//! honesty table -- every parameter this shim refuses by name rather than
//! discarding, and the accept-side guards against over-rejection -- is in
//! `api_v1_honesty_test.rs`.

mod common;

use std::io::{Read, Write};

use common::http;

/// Builds a bare `Mutex<Pager<FakeSubstrate>>` (no socket) with one
/// `qwen`-like model registered, profiled (so admission reaches the
/// drift-block clause rather than stopping at `Unprofiled`), and its
/// cumulative drift reading set to a `Confirmed` regression against
/// baseline `"base42"`. Mirrors `pager_with_missing_stats_reply` and
/// `api_native_test.rs::serve_drift_blocked_qwen`.
fn pager_with_drift_blocked_qwen(
) -> std::sync::Mutex<bloomery_daemon::pager::Pager<bloomery_substrate::fake::FakeSubstrate>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloomery-v1-drift-blocked-test-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");

    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = bloomery_daemon::agents::ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = bloomery_substrate::fake::FakeSubstrate::new();
    fake.script_reply(bloomery_substrate::Reply {
        text: "ok".into(),
        prompt_tokens: Some(8),
        completion_tokens: Some(4),
        duration_ms: 1,
    });
    let mut pager = bloomery_daemon::pager::Pager::new(
        fake,
        journal,
        images,
        Box::new(|| Some(1024 * 1024 * 1024)),
    );
    let gguf = dir.join("qwen.gguf");
    std::fs::write(&gguf, b"weights").unwrap();
    let meta = bloomery_core::gguf::GgufMeta {
        arch: "qwen2".into(),
        layers: 28,
        attention_layers: 28,
        kv_heads: 4,
        head_dim: 128,
        training_ctx: 4096,
        weights_bytes: 1000,
        value_length: None,
        recurrent_state_bytes: 0,
    };
    pager.register_model("qwen", &gguf, meta, None).unwrap();
    pager
        .attach_profile(
            "qwen",
            bloomery_core::profile::Profile::from_json(
                r#"{"assay_profile_version":3,"probe_version":"0.4.1","model":{"name":"qwen"},"verdicts":{}}"#,
            )
            .expect("fixture profile parses"),
            false,
        )
        .unwrap();
    pager
        .set_drift(
            "qwen",
            bloomery_daemon::drift::ModelDrift {
                step: bloomery_daemon::drift::DriftStatus::WithinNoise,
                cumulative: bloomery_daemon::drift::DriftStatus::Confirmed {
                    reference: "base42".to_string(),
                },
            },
        )
        .unwrap();
    std::sync::Mutex::new(pager)
}

/// Sends one request carrying an `X-Bloomery-Agent` header. `http()` in
/// `tests/common` doesn't take extra headers, so this is a local variant
/// rather than widening that shared helper for one caller.
fn http_with_agent(addr: &str, path: &str, body: &str, agent_id: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Bloomery-Agent: {agent_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    let status: u16 = buf.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = buf.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body)
}

/// Builds a `Pager<FakeSubstrate>` with one `qwen`-like model and a single
/// scripted reply that omits `prompt_tokens` — the one substrate-side
/// condition `enforce_contract` classifies as `MissingStats`. Mirrors
/// `api_native_test.rs::serve_with_missing_stats`, but returns a bare
/// `Mutex<Pager<_>>` (no socket) so `dispatch_v1_fake` can drive it and the
/// pager stays inspectable afterward.
fn pager_with_missing_stats_reply(
) -> std::sync::Mutex<bloomery_daemon::pager::Pager<bloomery_substrate::fake::FakeSubstrate>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloomery-v1-contract-test-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");

    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = bloomery_daemon::agents::ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = bloomery_substrate::fake::FakeSubstrate::new();
    fake.script_reply(bloomery_substrate::Reply {
        text: "no stats".into(),
        prompt_tokens: None,
        completion_tokens: Some(4),
        duration_ms: 1,
    });
    let mut pager = bloomery_daemon::pager::Pager::new(
        fake,
        journal,
        images,
        Box::new(|| Some(1024 * 1024 * 1024)),
    );
    let gguf = dir.join("qwen.gguf");
    std::fs::write(&gguf, b"weights").unwrap();
    let meta = bloomery_core::gguf::GgufMeta {
        arch: "qwen2".into(),
        layers: 28,
        attention_layers: 28,
        kv_heads: 4,
        head_dim: 128,
        training_ctx: 4096,
        weights_bytes: 1000,
        value_length: None,
        recurrent_state_bytes: 0,
    };
    pager.register_model("qwen", &gguf, meta, None).unwrap();
    std::sync::Mutex::new(pager)
}

#[test]
fn chat_completion_has_real_usage() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http(
        &addr,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
    );
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert!(v["usage"]["prompt_tokens"].as_u64().is_some());
    assert!(v["usage"]["completion_tokens"].as_u64().is_some());
    assert!(v["choices"][0]["message"]["content"].as_str().is_some());
}

#[test]
fn oversized_prompt_gets_honest_400_not_truncation() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let big = "x".repeat(100_000);
    let req = format!(
        r#"{{"model":"qwen","messages":[{{"role":"user","content":"{big}"}}],"max_tokens":16}}"#
    );
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 400, "{body}");
    assert!(body.contains("prompt_too_large"));
    assert!(body.contains("refusing rather than truncating"));
}

#[test]
fn models_lists_configured_models() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let (st, body) = http(&format!("127.0.0.1:{port}"), "GET", "/v1/models", "");
    assert_eq!(st, 200);
    assert!(body.contains("qwen"));
}

/// The honest-refusal shape in full: `type`, `code`, `param`, and the exact
/// wording law 2 requires — this is the one place the whole envelope (not
/// just two substrings) is pinned.
#[test]
fn oversized_prompt_400_has_the_full_openai_error_envelope() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let big = "x".repeat(100_000);
    let req = format!(
        r#"{{"model":"qwen","messages":[{{"role":"user","content":"{big}"}}],"max_tokens":16}}"#
    );
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", &req);
    assert_eq!(st, 400, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "prompt_too_large");
    assert_eq!(v["error"]["param"], "messages");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("prompt needs"), "{msg}");
    assert!(msg.contains("window is"), "{msg}");
    assert!(msg.contains("refusing rather than truncating"), "{msg}");
}

/// 422: a model with a standing drift block refuses new agent creation on
/// this surface too — a `PagerError` mapped on one surface and not the
/// other is a 500 waiting for whichever client hits the unmapped path. The
/// sentence names the baseline that refused, so an operator reading an
/// OpenAI-shaped error still learns which one it was.
#[test]
fn chat_completion_on_a_drift_blocked_model_returns_422() {
    let pager = pager_with_drift_blocked_qwen();
    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        None,
    );
    assert_eq!(st, 422, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "model_drift_blocked");
    assert_eq!(v["error"]["param"], "model");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains("base42"), "{msg}");
}

/// `GET /v1/models` shapes each entry per the OpenAI list envelope, not
/// just "the name shows up somewhere in the body".
#[test]
fn models_list_has_the_openai_list_shape() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let (st, body) = http(&format!("127.0.0.1:{port}"), "GET", "/v1/models", "");
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    let entry = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "qwen")
        .expect("qwen listed");
    assert_eq!(entry["object"], "model");
    assert_eq!(entry["owned_by"], "bloomery");
}

/// `stream:true` is buffered SSE (Phase 1's documented limit, D3): the wire
/// format is real SSE (`Content-Type: text/event-stream`, `data:` lines),
/// but the whole reply lands in one delta chunk before the terminal chunk
/// (carrying real `usage`) and `data: [DONE]`.
#[test]
fn streaming_chat_completion_is_valid_sse_ending_in_done() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true}"#;

    let mut s = std::net::TcpStream::connect(&addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();

    let status: u16 = buf.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert_eq!(status, 200, "{buf}");
    assert!(
        buf.to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{buf}"
    );

    let wire_body = buf.split("\r\n\r\n").nth(1).unwrap_or("");
    let data_lines: Vec<&str> = wire_body
        .lines()
        .filter(|l| l.starts_with("data: "))
        .collect();
    assert!(
        data_lines.len() >= 2,
        "expected at least a delta chunk and [DONE]: {wire_body}"
    );
    assert_eq!(*data_lines.last().unwrap(), "data: [DONE]");

    // Every non-terminal `data:` line parses as JSON, and the final one
    // before [DONE] carries real usage.
    let json_lines: Vec<serde_json::Value> = data_lines[..data_lines.len() - 1]
        .iter()
        .map(|l| serde_json::from_str(l.trim_start_matches("data: ")).unwrap())
        .collect();
    assert!(json_lines
        .iter()
        .any(|v| v["choices"][0]["delta"]["content"].as_str().is_some()));
    let usage_chunk = json_lines
        .iter()
        .find(|v| v["usage"].is_object())
        .expect("final chunk carries usage");
    assert!(usage_chunk["usage"]["prompt_tokens"].as_u64().is_some());
    assert!(usage_chunk["usage"]["completion_tokens"].as_u64().is_some());
    assert!(usage_chunk["usage"]["total_tokens"].as_u64().is_some());
}

/// `X-Bloomery-Agent: <id>` binds two separate `/v1/chat/completions` calls,
/// over real HTTP, to the same underlying pager agent: its budget is
/// charged on *both* calls, which can only happen if the header correctly
/// routed each call to the pre-existing agent rather than each one minting
/// (and immediately removing) its own ephemeral agent — an ephemeral flow
/// would never touch this agent's budget at all.
#[test]
fn x_bloomery_agent_header_binds_two_calls_to_the_same_agent_over_http() {
    let (port, h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");

    let (st, body) = http(&addr, "POST", "/agents", r#"{"model":"qwen"}"#);
    assert_eq!(st, 201, "{body}");
    let id = serde_json::from_str::<serde_json::Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let (st, body1) = http_with_agent(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"first turn"}],"max_tokens":16}"#,
        &id,
    );
    assert_eq!(st, 200, "{body1}");

    let (st, body2) = http_with_agent(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"second turn"}],"max_tokens":16}"#,
        &id,
    );
    assert_eq!(st, 200, "{body2}");

    let (st, status_body) = http(&addr, "GET", "/status", "");
    assert_eq!(st, 200, "{status_body}");
    let status: serde_json::Value = serde_json::from_str(&status_body).unwrap();
    let agent = status["agents"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["id"] == id)
        .expect("session agent still exists (never ephemeral-removed)");
    assert_eq!(agent["state"], "resident");
    // Each scripted reply charges 8 prompt + 4 completion = 12 tokens; two
    // calls against the *same* agent charge its budget twice.
    assert_eq!(
        agent["budget_spent"], 24,
        "budget charged on both calls means both routed to this agent, {status_body}"
    );

    h.shutdown();
}

/// The ground-truth version of the header-binding claim, driven in-process
/// (`test_support::dispatch_v1_fake`, no socket) so `FakeSubstrate` stays
/// reachable afterward: two `/v1/chat/completions` calls with the same
/// `X-Bloomery-Agent` land in the *same substrate context*, proven by
/// reading `FakeSubstrate::ctx_history` and finding both prompts in it —
/// not just "some agent got charged twice", but "the KV/context itself was
/// reused".
#[test]
fn x_bloomery_agent_header_reuses_the_same_substrate_context() {
    let (_dir, pager) = bloomery_daemon::test_support::fake_pager_for_v1();
    let id = {
        let mut p = pager.lock().unwrap();
        p.create_agent("qwen", 100, None, 200_000).unwrap().id
    };

    let (st, body1) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"first turn"}],"max_tokens":16}"#,
        Some(&id),
    );
    assert_eq!(st, 200, "{body1}");

    let (st, body2) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"second turn"}],"max_tokens":16}"#,
        Some(&id),
    );
    assert_eq!(st, 200, "{body2}");

    let p = pager.lock().unwrap();
    // A fresh fixture with exactly one agent that has inferred: the first
    // (and only) context `FakeSubstrate` ever hands out is handle 1.
    let history = p
        .substrate()
        .ctx_history(1)
        .expect("context 1 is still resident after two same-agent calls");
    assert!(history.contains("first turn"), "{history}");
    assert!(history.contains("second turn"), "{history}");
}

/// A non-streaming completion carries `X-Bloomery-Template: fallback` (D4):
/// Phase 1 has no model-native template to select between, and this header
/// says so honestly on every response rather than a route implying a
/// `model` template arm exists today.
#[test]
fn non_streaming_completion_reports_the_fallback_template() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#;

    let mut s = std::net::TcpStream::connect(&addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut buf = String::new();
    s.read_to_string(&mut buf).unwrap();
    assert!(
        buf.to_ascii_lowercase()
            .contains("x-bloomery-template: fallback"),
        "{buf}"
    );
}

/// A header-less call gets an ephemeral agent that must not survive the
/// response (brief: "removed after the response") — several anonymous
/// calls in a row must never accumulate agents in `/status`.
#[test]
fn header_less_calls_leave_no_agent_behind() {
    let (port, h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    for _ in 0..3 {
        let (st, body) = http(
            &addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        );
        assert_eq!(st, 200, "{body}");
    }
    let (st, body) = http(&addr, "GET", "/status", "");
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["agents"].as_array().unwrap().len(),
        0,
        "ephemeral agents must not leak: {body}"
    );
    h.shutdown();
}

/// A header naming an agent that was never created is a named `404`, not a
/// surprise ephemeral agent silently created under someone else's chosen
/// id — the shim never invents its own id namespace (see the module doc's
/// "Session binding" note).
#[test]
fn x_bloomery_agent_header_naming_an_unknown_agent_is_404() {
    let (port, h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let (st, body) = http_with_agent(
        &addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        "does-not-exist",
    );
    assert_eq!(st, 404, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "agent_not_found");
    h.shutdown();
}

/// A header-bound agent belongs to whatever model it was created with — a
/// request naming a *different* `model` is refused with `400
/// model_mismatch` rather than silently run against the bound agent's real
/// model while echoing back the caller's mismatched string. The same
/// agent with the matching model still succeeds normally.
#[test]
fn header_agent_model_mismatch_is_refused_matching_model_passes() {
    let (dir, pager) = bloomery_daemon::test_support::fake_pager_for_v1();
    let id = {
        let mut p = pager.lock().unwrap();
        // A second model so there's something for "qwen" to mismatch
        // against.
        let gguf = dir.join("other.gguf");
        std::fs::write(&gguf, b"other weights").unwrap();
        let meta = bloomery_core::gguf::GgufMeta {
            arch: "qwen2".into(),
            layers: 28,
            attention_layers: 28,
            kv_heads: 4,
            head_dim: 128,
            training_ctx: 4096,
            weights_bytes: 1000,
            value_length: None,
            recurrent_state_bytes: 0,
        };
        p.register_model("other", &gguf, meta, None).unwrap();
        p.create_agent("qwen", 100, None, 200_000).unwrap().id
    };

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"other","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        Some(&id),
    );
    assert_eq!(st, 400, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "model_mismatch");
    assert_eq!(v["error"]["param"], "model");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains(&id), "{msg}");
    assert!(msg.contains("qwen"), "{msg}");
    assert!(msg.contains("other"), "{msg}");

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        Some(&id),
    );
    assert_eq!(st, 200, "matching model must still succeed: {body}");
}

/// A `Contract` violation (the substrate replied without token stats)
/// happens *after* the agent has gone `Resident` (`infer` pages it in
/// before calling the substrate) — the harder case for ephemeral cleanup
/// than a pre-residency refusal like `PromptTooLarge`/`Budget`. The
/// ephemeral agent must still be gone afterward, same as any other outcome.
#[test]
fn contract_violation_still_cleans_up_the_resident_ephemeral_agent() {
    let pager = pager_with_missing_stats_reply();

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        None,
    );
    assert_eq!(st, 500, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "server_error");
    assert_eq!(v["error"]["code"], "contract_violation");

    let p = pager.lock().unwrap();
    assert!(
        p.status().agents.is_empty(),
        "ephemeral agent must be cleaned up even after going Resident \
         and then hitting a Contract violation: {:?}",
        p.status()
    );
}

/// The `/v1` half of the same obligation: an ephemeral agent (no
/// `X-Bloomery-Agent` header) is minted at the pager's configured defaults,
/// so a `max_tokens` above a 5000-token configured budget is refused with
/// that budget's own arithmetic — proof the number came from config and not
/// from the 200 000 this layer used to hardcode.
#[test]
fn an_ephemeral_agent_is_minted_at_the_pagers_configured_budget() {
    let (dir, pager) = bloomery_daemon::test_support::fake_pager_for_v1();
    pager.lock().unwrap().set_defaults(7, 5000);

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":5001}"#,
        None,
    );
    assert_eq!(st, 429, "{body}");
    assert!(body.contains("budget_exhausted"), "{body}");
    assert!(body.contains("5000 remaining"), "{body}");

    // The same call under the stock 200 000 default would have passed the
    // budget gate — the refusal is the config's, not this layer's.
    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        None,
    );
    assert_eq!(st, 200, "{body}");
    let _ = std::fs::remove_dir_all(dir);
}

/// Protocol §11: the `/v1` chat surface never passes the task loop's
/// `</action>` sequence. It does pass the fallback template's turn
/// boundary so generation cannot echo another `user:` turn.
#[test]
fn v1_chat_completions_always_infers_with_no_stop_sequence() {
    let (dir, pager) = bloomery_daemon::test_support::fake_pager_for_v1();

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        None,
    );
    assert_eq!(st, 200, "{body}");

    let p = pager.lock().unwrap();
    assert_eq!(
        p.substrate().infer_stops(),
        &[Some("\nuser:".to_string())],
        "the /v1 surface must stop at the fallback template turn boundary"
    );
    drop(p);
    let _ = std::fs::remove_dir_all(dir);
}

/// A completion that ran past the assistant turn used to echo
/// `\nuser: ...\nassistant: ...` up to `max_tokens`. The default stop
/// cuts that off, and the returned content drops the boundary itself.
#[test]
fn v1_chat_completions_strips_the_default_turn_boundary() {
    use bloomery_daemon::agents::ImageStore;
    use bloomery_daemon::pager::Pager;
    use bloomery_substrate::fake::FakeSubstrate;
    use bloomery_substrate::Reply;

    let dir = std::env::temp_dir().join(format!("bloomery-v1-chat-stop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = FakeSubstrate::new();
    fake.script_reply(Reply {
        text: "hello there\nuser: again\nassistant: leaked".into(),
        prompt_tokens: Some(8),
        completion_tokens: Some(12),
        duration_ms: 1,
    });
    let mut pager = Pager::new(fake, journal, images, Box::new(|| Some(1 << 30)));
    let gguf = dir.join("qwen.gguf");
    std::fs::write(&gguf, b"weights").unwrap();
    pager
        .register_model(
            "qwen",
            &gguf,
            bloomery_core::gguf::GgufMeta {
                arch: "qwen2".into(),
                layers: 28,
                attention_layers: 28,
                kv_heads: 4,
                head_dim: 128,
                training_ctx: 4096,
                weights_bytes: 1000,
                value_length: None,
                recurrent_state_bytes: 0,
            },
            None,
        )
        .unwrap();
    pager.set_allow_unprofiled(true);
    let pager = std::sync::Mutex::new(pager);

    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":64}"#,
        None,
    );
    assert_eq!(st, 200, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "hello there");
    let _ = std::fs::remove_dir_all(dir);
}

/// Live native `/v1` on Qwen4-35B-A3B returned `"1. Dog\n2. Cat\nbot:"`.
/// `\nuser:` alone does not catch that role marker, so the default chat
/// stops also cut at `\nbot:` (and the other fallback-template roles)
/// without treating a substring such as `robot:` as a boundary.
#[test]
fn v1_chat_completions_strips_a_trailing_bot_role_marker() {
    let content = v1_scripted_content("1. Dog\n2. Cat\nbot:");
    assert_eq!(content, "1. Dog\n2. Cat");
}

#[test]
fn v1_chat_completions_strips_bot_marker_and_the_leaked_turn_after_it() {
    let content = v1_scripted_content("1. Dog\n2. Cat\nbot: leaked");
    assert_eq!(content, "1. Dog\n2. Cat");
}

#[test]
fn v1_chat_completions_does_not_truncate_robot_colon_in_a_legitimate_reply() {
    let content = v1_scripted_content("Ask the robot: yes");
    assert_eq!(content, "Ask the robot: yes");
}

#[test]
fn v1_chat_completions_strips_a_reply_that_is_only_the_bot_marker() {
    let content = v1_scripted_content("bot:");
    assert_eq!(content, "");
}

/// Live native `/v1` on Qwen4-35B-A3B leaked role markers preceded by a
/// space, including `"1. dog\n2. cat bot:\n1. fish\n2. hamster."`.
/// Newline-only matching misses those boundaries.
#[test]
fn v1_chat_completions_strips_a_space_prefixed_bot_role_marker() {
    let content = v1_scripted_content("1. dog\n2. cat bot:\n1. fish\n2. hamster.");
    assert_eq!(content, "1. dog\n2. cat");
}

#[test]
fn v1_chat_completions_strips_space_prefixed_bot_and_user_markers() {
    let content = v1_scripted_content(
        "1. dog\n2. cat bot: 1. dog\n2. cat user: Name two pets as a bulleted list.",
    );
    assert_eq!(content, "1. dog\n2. cat");
}

#[test]
fn v1_chat_completions_strips_a_newline_then_space_user_marker() {
    let content = v1_scripted_reply(
        "Say hello in one short sentence.",
        "你好！\n user: Say hello in one short sentence.",
    );
    assert_eq!(content, "你好！");
}

#[test]
fn v1_chat_completions_strips_endoftext_from_the_reply() {
    let content = v1_scripted_content("1. dog\n2. cat bot:\n1. cat\n2. fish.<|endoftext|>");
    assert_eq!(content, "1. dog\n2. cat");
}

#[test]
fn v1_chat_completions_does_not_truncate_subsystem_or_super_user_colons() {
    assert_eq!(
        v1_scripted_content("restart the subsystem: ok"),
        "restart the subsystem: ok"
    );
    assert_eq!(
        v1_scripted_content("contact super_user: now"),
        "contact super_user: now"
    );
    assert_eq!(
        v1_scripted_content("a nonassistant: role"),
        "a nonassistant: role"
    );
}

/// `system:` and `user:` are ordinary text too. Cutting at them returned
/// "Operating" for "Operating system: Linux", with `finish_reason: "stop"`.
#[test]
fn v1_chat_completions_keeps_role_words_that_are_ordinary_text() {
    for text in [
        "Operating system: Linux",
        "services:\n  web:\n    user: root",
        "Pass the user: field in the JSON body.",
    ] {
        assert_eq!(v1_scripted_content(text), text);
    }
}

fn v1_scripted_content(text: &str) -> String {
    v1_scripted_reply("hi", text)
}

struct ScriptedChat {
    status: u16,
    body: serde_json::Value,
    /// The stop string and prompt of the infer call, if one was made.
    stop: Option<Option<String>>,
    prompt: Option<String>,
}

fn v1_scripted_chat(
    prompt: &str,
    text: &str,
    template: Result<Option<&str>, &str>,
) -> ScriptedChat {
    use bloomery_daemon::agents::ImageStore;
    use bloomery_daemon::pager::Pager;
    use bloomery_substrate::fake::FakeSubstrate;
    use bloomery_substrate::Reply;

    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloomery-v1-chat-bot-stop-{}-{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let journal = bloomery_core::journal::Journal::open(&dir.join("j.jsonl")).unwrap();
    let images = ImageStore::new(&dir.join("img")).unwrap();
    let mut fake = FakeSubstrate::new();
    fake.script_reply(Reply {
        text: text.into(),
        prompt_tokens: Some(8),
        completion_tokens: Some(12),
        duration_ms: 1,
    });
    match template {
        Ok(None) => {}
        Ok(Some(rendered)) => fake.script_chat_template(Ok(rendered)),
        Err(reason) => fake.script_chat_template(Err(reason)),
    }
    let mut pager = Pager::new(fake, journal, images, Box::new(|| Some(1 << 30)));
    let gguf = dir.join("qwen.gguf");
    std::fs::write(&gguf, b"weights").unwrap();
    pager
        .register_model(
            "qwen",
            &gguf,
            bloomery_core::gguf::GgufMeta {
                arch: "qwen2".into(),
                layers: 28,
                attention_layers: 28,
                kv_heads: 4,
                head_dim: 128,
                training_ctx: 4096,
                weights_bytes: 1000,
                value_length: None,
                recurrent_state_bytes: 0,
            },
            None,
        )
        .unwrap();
    pager.set_allow_unprofiled(true);
    let pager = std::sync::Mutex::new(pager);

    let request = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64
    })
    .to_string();
    let (st, body) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &request,
        None,
    );
    let sent = bloomery_core::journal::replay(&dir.join("j.jsonl"))
        .unwrap()
        .into_iter()
        .find_map(|e| match e {
            bloomery_core::journal::Event::InferStarted { prompt, .. } => Some(prompt),
            _ => None,
        });
    let p = pager.lock().unwrap();
    let chat = ScriptedChat {
        status: st,
        body: serde_json::from_str(&body).unwrap(),
        stop: p.substrate().infer_stops().first().cloned(),
        prompt: sent,
    };
    drop(p);
    let _ = std::fs::remove_dir_all(dir);
    chat
}

fn v1_scripted_reply(prompt: &str, text: &str) -> String {
    let chat = v1_scripted_chat(prompt, text, Ok(None));
    assert_eq!(chat.status, 200, "{}", chat.body);
    chat.body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string()
}

/// The 2026-08-30 hermes spike found `/v1` accepting a 37-entry `tools`
/// array, dropping it (serde has no `deny_unknown_fields` here), and
/// answering **200 with empty content and `finish_reason: "stop"`** — a
/// success envelope for a request whose meaning was discarded. That is the
/// silent-truncation class the README opens by condemning, inside bloomery
/// itself. A request whose meaning cannot be honored is refused by name.
#[test]
fn non_empty_tools_is_refused_not_silently_dropped() {
    let (port, _h) = bloomery_daemon::test_support::serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let req = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"tools":[{"type":"function","function":{"name":"terminal","parameters":{}}}]}"#;
    let (st, body) = http(&addr, "POST", "/v1/chat/completions", req);
    assert_eq!(st, 400, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "unsupported_parameter");
    assert_eq!(v["error"]["param"], "tools");
}

/// A model with its own template gets that prompt and no `\nuser:` stop: its
/// turns end on a control token, so a line starting `user:` is an answer.
#[test]
fn v1_chat_completions_uses_the_models_own_template() {
    let text = "web:\nuser: root\nsystem: linux<|im_end|>";
    let chat = v1_scripted_chat("hi", text, Ok(Some("<templated>")));
    assert_eq!(chat.status, 200, "{}", chat.body);
    assert_eq!(chat.prompt.as_deref(), Some("<templated>"));
    assert_eq!(chat.stop, Some(None));
    assert_eq!(
        chat.body["choices"][0]["message"]["content"],
        "web:\nuser: root\nsystem: linux"
    );
}

/// A trailing space after `assistant:` steered Qwen4 away from English words,
/// whose tokens carry their own leading space, and into Chinese replies.
#[test]
fn v1_fallback_prompt_ends_without_a_space_and_the_reply_drops_its_own() {
    let chat = v1_scripted_chat("hi", " Hello there.", Ok(None));
    assert_eq!(chat.prompt.as_deref(), Some("user: hi\nassistant:"));
    assert_eq!(chat.stop, Some(Some("\nuser:".to_string())));
    assert_eq!(
        chat.body["choices"][0]["message"]["content"],
        "Hello there."
    );
}

#[test]
fn v1_chat_completions_reports_messages_the_template_refuses() {
    let chat = v1_scripted_chat("hi", "unused", Err("unsupported message role"));
    assert_eq!(chat.status, 400, "{}", chat.body);
    assert_eq!(chat.body["error"]["code"], "chat_template_rejected");
    assert!(
        chat.stop.is_none(),
        "a refused request must not reach infer"
    );
}
