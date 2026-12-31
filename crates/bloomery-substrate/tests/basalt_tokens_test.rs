//! The list of tokens a Basalt session holds, kept beside it, against a
//! Basalt whose sessions are such lists.
#![cfg(feature = "basalt")]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};
use bloomery_substrate::{CtxHandle, InferOptions, Substrate, SubstrateError, SESSION_GONE};
use serde_json::{json, Value};

/// What a reply that breaks off left in the session.
#[derive(Clone, Copy, PartialEq)]
enum Broken {
    /// The turn: only the end of the answer was lost.
    Finished,
    /// Nothing: Basalt undid it.
    Undone,
    /// Nothing, and the session with it: the engine died.
    Died,
}

struct Engine {
    sessions: HashMap<String, Vec<i32>>,
    opened: usize,
    can: &'static [&'static str],
    breaks: Option<Broken>,
    asked: Vec<(String, Value)>,
}

fn basalt(can: &'static [&'static str]) -> (BasaltSubstrate, Arc<Mutex<Engine>>) {
    let engine = Arc::new(Mutex::new(Engine {
        sessions: HashMap::new(),
        opened: 0,
        can,
        breaks: None,
        asked: Vec::new(),
    }));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let serving = Arc::clone(&engine);
    thread::spawn(move || {
        for stream in listener.incoming() {
            serve(stream.unwrap(), &mut serving.lock().unwrap());
        }
    });
    let substrate = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(url),
        reply_wait: Duration::from_secs(2),
        ..BasaltConfig::default()
    });
    (substrate, engine)
}

fn serve(mut stream: TcpStream, engine: &mut Engine) {
    let mut raw = Vec::new();
    let mut buf = [0; 4096];
    let (path, body) = loop {
        let n = stream.read(&mut buf).unwrap();
        raw.extend_from_slice(&buf[..n]);
        let Some(head) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            assert!(n > 0, "half a request");
            continue;
        };
        let text = String::from_utf8_lossy(&raw[..head]).into_owned();
        let length = text
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length: ")?.parse().ok());
        if raw.len() >= head + 4 + length.unwrap_or(0) {
            let mut words = text.split_whitespace();
            let path = format!("{} {}", words.next().unwrap(), words.next().unwrap());
            break (path, raw[head + 4..].to_vec());
        }
    };
    let body: Value = serde_json::from_slice(&body).unwrap_or_default();
    engine.asked.push((path.clone(), body.clone()));
    let session = path
        .split_once("/sessions/")
        .map(|(_, rest)| rest.split('/').next().unwrap().to_string());
    let missing = session.is_some_and(|id| !engine.sessions.contains_key(&id));
    let (status, answer) = if missing {
        let gone = json!({"code": "session_not_found", "message": "unknown native session"});
        (404, json!({ "error": gone }))
    } else {
        match route(&path, &body, engine) {
            Some(answer) => (200, answer),
            None => {
                let head = "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
                let _ = write!(stream, "{head}data: {{\"text\": \"o\"}}\n\n");
                return;
            }
        }
    };
    let _ = write!(stream, "HTTP/1.0 {status} OK\r\n\r\n{answer}");
}

/// `None` is an infer that breaks off.
fn route(path: &str, body: &Value, engine: &mut Engine) -> Option<Value> {
    let id = path.split('/').nth(4).unwrap_or_default().to_string();
    let (method, action) = (path.split(' ').next().unwrap(), path.rsplit('/').next());
    Some(match (method, action.unwrap()) {
        (_, "health") => json!({"loaded": true}),
        ("GET", "sessions") => {
            let listed = engine.sessions.iter();
            let listed = listed.map(|(id, held)| json!({"session_id": id, "tokens": held.len()}));
            json!({"sessions": listed.collect::<Vec<_>>()})
        }
        ("POST", "sessions") => {
            engine.opened += 1;
            let id = format!("s{}", engine.opened);
            engine.sessions.insert(id.clone(), Vec::new());
            json!({ "session_id": id })
        }
        ("POST", "tokens") => {
            let ids = body["tokens"].as_array().unwrap();
            let ids = ids.iter().map(|t| t.as_i64().unwrap() as i32).collect();
            engine.sessions.insert(id, ids);
            Value::Null
        }
        ("POST", "infer") => {
            let prompt = body["prompt"].as_str().unwrap();
            let added: Vec<i32> = prompt.bytes().map(i32::from).chain([1, 2]).collect();
            let broken = engine.breaks.take();
            if broken == Some(Broken::Died) {
                engine.sessions.clear();
            } else if broken != Some(Broken::Undone) {
                engine.sessions.get_mut(&id).unwrap().extend(&added);
            }
            if broken.is_some() {
                return None;
            }
            let mut answer = json!({"text": "ok", "prompt_tokens": 1, "completion_tokens": 2});
            if body["return_tokens"] == true {
                answer["tokens"] = json!(added);
            }
            answer
        }
        ("DELETE", _) => {
            engine.sessions.remove(&id);
            Value::Null
        }
        ("PUT", "state") => Value::Null,
        _ if path.contains("/geometry") => {
            json!({"kv_bytes_per_token": 16, "running_bytes": 0, "infer": engine.can})
        }
        _ => json!({}),
    })
}

fn open(s: &mut BasaltSubstrate) -> CtxHandle {
    let m = s.load_model(std::path::Path::new("m.basalt"), 0).unwrap();
    s.create_context(m, 128).unwrap()
}

const TELLS: &[&str] = &["sampling", "stream", "tokens"];

#[test]
fn the_list_grows_with_the_session_and_brings_it_back() {
    let (mut s, engine) = basalt(TELLS);
    let c = open(&mut s);
    assert_eq!(s.context_tokens(c), Some(vec![]));
    s.infer(c, "ab", 8, None).unwrap();
    s.infer(c, "c", 8, None).unwrap();
    let list = vec![97, 98, 1, 2, 99, 1, 2];
    assert_eq!(s.context_tokens(c), Some(list.clone()));

    engine.lock().unwrap().sessions.clear();
    let lost = s.infer(c, "d", 8, None);
    assert!(matches!(lost, Err(SubstrateError::Infer(e)) if e.contains(SESSION_GONE)));
    assert_eq!(s.context_tokens(c), Some(list.clone()), "it outlives them");

    let c = open(&mut s);
    assert!(s.prefill_tokens(c, &list).unwrap());
    assert_eq!(s.context_tokens(c), Some(list.clone()));
    assert_eq!(engine.lock().unwrap().sessions["s2"], list);
}

/// After a reply that broke off, only Basalt knows whether the turn counts.
#[test]
fn a_reply_that_breaks_off_leaves_no_wrong_list() {
    for (broken, fits) in [
        (Broken::Undone, true),
        (Broken::Died, true),
        (Broken::Finished, false),
    ] {
        let (mut s, engine) = basalt(TELLS);
        let c = open(&mut s);
        s.infer(c, "a", 8, None).unwrap();
        engine.lock().unwrap().breaks = Some(broken);
        s.infer(c, "b", 8, None).unwrap_err();
        assert_eq!(s.context_tokens(c), fits.then(|| vec![97, 1, 2]));
        // Without the start of its list, a session has none any more.
        if !fits {
            s.infer(c, "c", 8, None).unwrap();
            assert_eq!(s.context_tokens(c), None);
        }
    }
}

#[test]
fn a_loaded_image_has_the_list_it_was_saved_with_or_none() {
    let (mut s, _) = basalt(TELLS);
    let c = open(&mut s);
    s.infer(c, "a", 8, None).unwrap();
    s.load_state(c, b"image").unwrap();
    assert_eq!(s.context_tokens(c), None);
    s.adopt_tokens(c, &[5, 6]).unwrap();
    s.infer(c, "a", 8, None).unwrap();
    assert_eq!(s.context_tokens(c), Some(vec![5, 6, 97, 1, 2]));
}

#[test]
fn a_basalt_that_does_not_tell_tokens_is_not_asked() {
    let (mut s, engine) = basalt(&["sampling"]);
    let c = open(&mut s);
    s.infer(c, "a", 8, None).unwrap();
    engine.lock().unwrap().breaks = Some(Broken::Undone);
    s.infer(c, "b", 8, None).unwrap_err();
    s.adopt_tokens(c, &[5]).unwrap();
    assert!(!s.prefill_tokens(c, &[5]).unwrap());
    assert_eq!(s.context_tokens(c), None);
    let engine = engine.lock().unwrap();
    let infers = engine.asked.iter().filter(|(p, _)| p.ends_with("/infer"));
    assert!(infers
        .clone()
        .all(|(_, body)| body["return_tokens"].is_null()));
    assert!(!engine.asked.iter().any(|(p, _)| p.ends_with("/tokens")));
    // Once at the load, for sessions of dead daemons.
    let lists = engine
        .asked
        .iter()
        .filter(|(p, _)| p == "GET /v1/native/sessions");
    assert_eq!(lists.count(), 1);
}

/// A chat that repeats what the session holds takes its place, and what stood
/// before it stays.
#[test]
fn a_prompt_can_replace_the_end_of_a_session() {
    let (mut s, engine) = basalt(TELLS);
    let c = open(&mut s);
    assert!(s.can_replace());
    s.infer(c, "ab", 4, None).unwrap();
    let kept = s.context_tokens(c).unwrap();
    let say = |s: &mut BasaltSubstrate, prompt: &str| {
        let mut opts = InferOptions::new(4);
        opts.replaces_from = Some(kept.len());
        s.infer_with(c, prompt, opts).unwrap();
        let held = s.context_tokens(c).unwrap();
        let sessions = &engine.lock().unwrap().sessions;
        assert_eq!(sessions.values().next().unwrap(), &held, "both agree");
        assert_eq!(held[..kept.len()], kept[..]);
        held.len() - kept.len()
    };
    // Each reply adds two tokens to its prompt.
    assert_eq!(say(&mut s, "cd"), 4);
    assert_eq!(say(&mut s, "cdef"), 6);
    // Only the second had something to take back.
    let asked = &engine.lock().unwrap().asked;
    let given = asked.iter().filter(|(path, _)| path.ends_with("/tokens"));
    assert_eq!(given.count(), 1);
}
