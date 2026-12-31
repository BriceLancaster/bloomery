//! What a `/v1` chat makes of its options: the ones the engine can do reach
//! it, and the ones it cannot are refused.

mod common;

use std::sync::{Arc, Mutex};

use bloomery_daemon::http::ServerHandle;
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::fake_pager_for_v1;
use bloomery_substrate::{fake::FakeSubstrate, Reply, Sampling};
use common::http;
use serde_json::{json, Value};

struct Daemon {
    addr: String,
    handle: ServerHandle,
    pager: Arc<Mutex<Pager<FakeSubstrate>>>,
}

fn serve(samples: bool, template: bool, text: &str) -> Daemon {
    let (dir, pager) = fake_pager_for_v1();
    let pager = Arc::new(pager);
    {
        let mut p = pager.lock().unwrap();
        let s = p.substrate_mut();
        s.clear_script();
        s.set_samples(samples);
        if template {
            s.script_chat_template(Ok("<|im_start|>rendered"));
        }
        for _ in 0..3 {
            s.script_reply(Reply {
                text: text.into(),
                prompt_tokens: Some(5),
                completion_tokens: Some(8),
                duration_ms: 1,
            });
        }
    }
    let (port, mut handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    handle.set_scratch_dir(dir);
    Daemon {
        addr: format!("127.0.0.1:{port}"),
        handle,
        pager,
    }
}

impl Daemon {
    fn chat(&self, path: &str, options: Value) -> (u16, String) {
        let mut body = json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]});
        let fields = body.as_object_mut().unwrap();
        fields.extend(options.as_object().unwrap().clone());
        http(&self.addr, "POST", path, &body.to_string())
    }

    fn sampling(&self) -> Option<Sampling> {
        let p = self.pager.lock().unwrap();
        p.substrate().infer_sampling().last().unwrap().clone()
    }
}

const CHAT: &str = "/v1/chat/completions";

#[test]
fn sampling_reaches_an_engine_that_samples_and_is_refused_by_one_that_does_not() {
    let options = json!({"temperature": 0.7, "top_p": 0.9, "seed": 3});
    let daemon = serve(true, true, "ok");
    let (st, body) = daemon.chat(CHAT, options.clone());
    assert_eq!(st, 200, "{body}");
    let expected = Sampling {
        temperature: 0.7,
        top_p: Some(0.9),
        seed: Some(3),
        ..Sampling::default()
    };
    assert_eq!(daemon.sampling(), Some(expected));
    daemon.handle.shutdown();

    let daemon = serve(false, true, "ok");
    let (st, body) = daemon.chat(CHAT, options);
    assert_eq!(st, 400, "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert_eq!(body["error"]["param"], "top_p");
    assert!(daemon.pager.lock().unwrap().status().agents.is_empty());
    // A temperature alone passes, as it always did.
    let (st, body) = daemon.chat(CHAT, json!({"temperature": 0.7}));
    assert_eq!(st, 200, "{body}");
    assert_eq!(daemon.sampling(), None);
    daemon.handle.shutdown();
}

/// Design law 3's one exception: only for a client that asks, and only on an
/// engine that can.
#[test]
fn json_is_held_to_a_grammar_only_where_a_client_asks() {
    let schema = json!({"type": "json_schema", "json_schema": {"name": "n",
        "schema": {"type": "object", "properties": {"a": {"type": "null"}}}}});
    let object = json!({"type": "json_object"});
    let grammars = |daemon: &Daemon| {
        let p = daemon.pager.lock().unwrap();
        p.substrate().infer_grammars().to_vec()
    };
    let daemon = serve(true, true, "{}");
    let can = |answer| {
        let mut p = daemon.pager.lock().unwrap();
        p.substrate_mut().set_json_grammar(answer);
    };
    let refused = |options: &Value| {
        let (st, body) = daemon.chat(CHAT, json!({"response_format": options}));
        assert_eq!(st, 400, "{body}");
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["param"], "response_format");
        assert!(daemon.pager.lock().unwrap().status().agents.is_empty());
        body["error"]["message"].as_str().unwrap().to_string()
    };
    // Basalt, for one.
    assert!(refused(&schema).contains("this engine"));
    assert!(refused(&object).contains("this engine"));
    can(Some(Err("`minimum` at #".to_string())));
    assert_eq!(refused(&schema), "`minimum` at #");
    assert!(grammars(&daemon).is_empty());

    can(Some(Ok("grammar for {}".to_string())));
    let probe = "/v1/probe/chat/completions";
    for (path, options) in [
        (CHAT, json!({"response_format": schema})),
        (CHAT, json!({"response_format": object, "stream": true})),
        (probe, json!({"response_format": object})),
    ] {
        let (st, body) = daemon.chat(path, options);
        assert_eq!(st, 200, "{body}");
    }
    let schema = schema["json_schema"]["schema"].to_string();
    let expected = [
        Some(format!("grammar for {schema}")),
        Some(r#"grammar for {"type":"object"}"#.to_string()),
        None,
    ];
    assert_eq!(grammars(&daemon), expected);
    daemon.handle.shutdown();
}

/// The profile of a model is measured without chance, on every engine.
#[test]
fn the_boot_probe_is_answered_greedily_whatever_it_sends() {
    let daemon = serve(true, true, "ok");
    let (st, body) = daemon.chat(
        "/v1/probe/chat/completions",
        json!({"temperature": 0.2, "top_p": 0.9, "new_field": 1, "max_tokens": 8}),
    );
    assert_eq!(st, 200, "{body}");
    assert_eq!(daemon.sampling(), None);
    // Its length still counts: the scripted reply is as long.
    assert!(body.contains(r#""finish_reason":"length""#), "{body}");
    let (st, body) = daemon.chat(CHAT, json!({"new_field": 1}));
    assert_eq!(st, 400, "{body}");
    assert!(body.contains("new_field"), "{body}");
    daemon.handle.shutdown();
}

/// A chat without the model's template refuses one: the probe scores it.
#[test]
fn the_boot_probe_hears_of_a_reply_without_a_word() {
    let daemon = serve(false, false, "");
    let mut p = daemon.pager.lock().unwrap();
    p.substrate_mut().clear_script();
    for _ in 0..2 {
        p.substrate_mut().script_reply(Reply {
            text: String::new(),
            prompt_tokens: Some(5),
            completion_tokens: Some(0),
            duration_ms: 1,
        });
    }
    drop(p);
    let (st, body) = daemon.chat("/v1/probe/chat/completions", json!({}));
    assert_eq!(st, 200, "{body}");
    let (st, body) = daemon.chat(CHAT, json!({}));
    assert_eq!(st, 422, "{body}");
    daemon.handle.shutdown();
}

#[test]
fn a_stop_string_ends_the_reply_and_is_no_part_of_it() {
    for template in [true, false] {
        for stream in [false, true] {
            let daemon = serve(false, template, "one two END three");
            let options = json!({"stop": "END", "max_completion_tokens": 8, "stream": stream});
            let (st, body) = daemon.chat(CHAT, options);
            assert_eq!(st, 200, "{body}");
            assert!(!body.contains("END") && !body.contains("three"), "{body}");
            assert!(body.contains("two"), "{body}");
            // It landed on the last token that was allowed.
            assert!(body.contains(r#""finish_reason":"stop""#), "{body}");
            let p = daemon.pager.lock().unwrap();
            assert_eq!(p.substrate().infer_stops(), [Some("END".to_string())]);
            drop(p);
            daemon.handle.shutdown();
        }
    }
}

#[test]
fn both_names_of_the_length_count() {
    let daemon = serve(false, true, "ok");
    for (options, finish) in [
        (json!({"max_completion_tokens": 8}), "length"),
        (json!({"max_completion_tokens": 9}), "stop"),
        (json!({"max_tokens": 8}), "length"),
    ] {
        let (st, body) = daemon.chat(CHAT, options.clone());
        assert_eq!(st, 200, "{body}");
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], finish, "{options}");
    }
    daemon.handle.shutdown();
}
