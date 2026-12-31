//! Replies sent while they are made, on `/v1` and for agents.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::{mpsc::Sender, Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_daemon::http::ServerHandle;
use bloomery_daemon::pager::Pager;
use bloomery_daemon::test_support::fake_pager_for_v1;
use bloomery_substrate::{fake::FakeSubstrate, Reply};
use common::http;
use serde_json::Value;

struct Daemon {
    port: u16,
    handle: ServerHandle,
    pager: Arc<Mutex<Pager<FakeSubstrate>>>,
    agent: String,
    dir: std::path::PathBuf,
}

/// Serves one model with a template of its own and one agent, with replies
/// that take `word` for each of their words.
fn serve(word: Duration, replies: &[&str]) -> Daemon {
    let (dir, pager) = fake_pager_for_v1();
    let pager = Arc::new(pager);
    let agent = {
        let mut p = pager.lock().unwrap();
        let s = p.substrate_mut();
        s.clear_script();
        for text in replies {
            s.script_reply(Reply {
                text: text.to_string(),
                prompt_tokens: Some(5),
                completion_tokens: Some(3),
                duration_ms: 1,
            });
        }
        s.script_chat_template(Ok("<|im_start|>rendered"));
        s.set_word_takes(word);
        p.create_agent("qwen", 50, None, 1_000_000).unwrap().id
    };
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    Daemon {
        port,
        handle,
        pager,
        agent,
        dir,
    }
}

impl Daemon {
    /// Each reply waits after each of its words until it is told to go on.
    fn hold_words(&self) -> Sender<()> {
        self.pager.lock().unwrap().substrate_mut().hold_words()
    }

    fn chat(&self) -> Stream {
        let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":true}"#;
        self.ask("/v1/chat/completions", body)
    }

    fn infer(&self) -> Stream {
        let path = format!("/agents/{}/infer", self.agent);
        self.ask(&path, r#"{"prompt":"hi","max_tokens":16,"stream":true}"#)
    }

    fn ask(&self, path: &str, body: &str) -> Stream {
        let mut client = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            client,
            "POST {path} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reader = BufReader::new(client);
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            reader.read_line(&mut head).unwrap();
        }
        Stream {
            head: head.to_ascii_lowercase(),
            reader,
        }
    }

    fn end(self) {
        self.handle.shutdown();
        let _ = std::fs::remove_dir_all(self.dir);
    }
}

struct Stream {
    head: String,
    reader: BufReader<TcpStream>,
}

impl Stream {
    /// The data of the next event, or `None` at the end and after five
    /// seconds without one.
    fn next(&mut self) -> Option<String> {
        loop {
            let mut line = String::new();
            // A broken connection ends it like a finished one, for a reader.
            if self.reader.read_line(&mut line).unwrap_or(0) == 0 {
                return None;
            }
            if let Some(data) = line.trim_end().strip_prefix("data: ") {
                return Some(data.to_string());
            }
        }
    }

    fn rest(mut self) -> Vec<Value> {
        let mut events = Vec::new();
        while let Some(data) = self.next() {
            events.push(serde_json::from_str(&data).unwrap_or(Value::String(data)));
        }
        events
    }
}

#[test]
fn a_chat_is_sent_word_by_word_and_ends_as_openai_ends_it() {
    let daemon = serve(Duration::ZERO, &["Paris is big. <|im_end|>"]);
    let go_on = daemon.hold_words();
    let mut stream = daemon.chat();
    assert!(stream.head.contains(" 200 "), "{}", stream.head);
    assert!(stream.head.contains("content-type: text/event-stream"));
    assert!(stream.head.contains("x-bloomery-template: model"));
    // Each word is here before the next one is made.
    let mut said = Vec::new();
    for word in ["Paris", " is", " big."] {
        let event: Value = serde_json::from_str(&stream.next().unwrap()).unwrap();
        assert_eq!(event["choices"][0]["delta"]["content"], word);
        said.push(event);
        go_on.send(()).unwrap();
    }
    assert_eq!(said[0]["choices"][0]["delta"]["role"], "assistant");
    drop(go_on);

    let mut events = stream.rest();
    assert_eq!(events.pop().unwrap(), "[DONE]");
    let last = events.pop().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["usage"]["total_tokens"], 8);
    said.extend(events);
    let mut text = String::new();
    for event in &said {
        assert_eq!(event["id"], last["id"]);
        assert_eq!(event["choices"][0]["finish_reason"], Value::Null);
        text.push_str(event["choices"][0]["delta"]["content"].as_str().unwrap());
    }
    assert_eq!(text, "Paris is big.");
    daemon.end();
}

#[test]
fn an_agent_reply_streams_when_asked_and_shows_no_end_token_either_way() {
    let daemon = serve(Duration::ZERO, &["one two <|im_end|>", "three <|im_end|>"]);
    let go_on = daemon.hold_words();
    let mut stream = daemon.infer();
    // It is here before the second word is made.
    assert_eq!(stream.next().unwrap(), r#"{"text":"one"}"#);
    drop(go_on);
    let mut events = stream.rest();
    let last = events.pop().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["prompt_tokens"], 5);
    assert_eq!(last["completion_tokens"], 3);
    assert_eq!(events, [serde_json::json!({"text": " two"})]);

    let (st, body) = http(
        &format!("127.0.0.1:{}", daemon.port),
        "POST",
        &format!("/agents/{}/infer", daemon.agent),
        r#"{"prompt":"hi","max_tokens":16}"#,
    );
    assert_eq!(st, 200, "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["text"], "three");
    daemon.end();
}

/// A reply without any text still has the shape of one, and a refusal before
/// the first piece still has its status.
#[test]
fn nothing_to_say_and_nothing_said_yet() {
    let daemon = serve(Duration::ZERO, &["<|im_end|>", "<|im_end|>"]);
    let events = daemon.chat().rest();
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(events[0]["choices"][0]["delta"]["content"], "");
    let events = daemon.infer().rest();
    assert_eq!(events.len(), 1, "{events:?}");

    // The script is used up now.
    let stream = daemon.chat();
    assert!(!stream.head.contains(" 200 "), "{}", stream.head);
    assert!(stream.head.contains("content-type: application/json"));
    let stream = daemon.infer();
    assert!(!stream.head.contains(" 200 "), "{}", stream.head);
    daemon.end();
}

/// A failure after the first piece can only be told in the stream.
#[test]
fn a_reply_that_fails_halfway_says_so_and_is_not_marked_done() {
    let daemon = serve(Duration::ZERO, &[]);
    for _ in 0..2 {
        // Without counts it is no reply, and that shows at its end.
        daemon
            .pager
            .lock()
            .unwrap()
            .substrate_mut()
            .script_reply(Reply {
                text: "one two".into(),
                prompt_tokens: None,
                completion_tokens: None,
                duration_ms: 1,
            });
    }
    let chat = daemon.chat();
    assert!(chat.head.contains(" 200 "));
    let events = chat.rest();
    assert!(
        events.last().unwrap()["error"]["message"].is_string(),
        "{events:?}"
    );
    let events = daemon.infer().rest();
    assert_eq!(events[0]["text"], "one");
    assert!(events.last().unwrap()["error"].is_string(), "{events:?}");
    daemon.end();
}

/// The reply goes on in the daemon and does not wait for whoever reads it,
/// so nobody else waits either.
#[test]
fn a_client_that_does_not_read_holds_nobody_up() {
    let long = "word ".repeat(400_000);
    let daemon = serve(Duration::ZERO, &[&long, "next"]);
    let unread = daemon.infer();
    let started = Instant::now();
    let (st, body) = http(
        &format!("127.0.0.1:{}", daemon.port),
        "POST",
        &format!("/agents/{}/infer", daemon.agent),
        r#"{"prompt":"hi","max_tokens":16}"#,
    );
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("next"), "{body}");
    assert!(started.elapsed() < Duration::from_secs(20));
    drop(unread);
    daemon.end();
}

#[test]
fn a_streamed_reply_stops_when_its_client_leaves() {
    let long = "word ".repeat(2_000);
    let daemon = serve(Duration::from_millis(5), &[&long]);
    let mut stream = daemon.infer();
    stream.next().unwrap();
    drop(stream);
    let left = Instant::now();
    let p = loop {
        match daemon.pager.try_lock() {
            Ok(p) => break p,
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
        assert!(left.elapsed() < Duration::from_secs(2), "it runs on");
    };
    assert_eq!(p.status().agents[0].budget_spent, 0);
    drop(p);
    daemon.end();
}
