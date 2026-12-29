//! A client that hangs up ends its work: the running reply stops and is
//! undone, and one that still waits for its turn never starts.

mod common;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_daemon::pager::Pager;
use bloomery_daemon::passthrough::PassthroughConfig;
use bloomery_daemon::test_support::{fake_pager_for_v1, serve_fake_with_passthrough};
use bloomery_substrate::{fake::FakeSubstrate, Reply};
use common::http;

fn send(port: u16, path: &str, body: &str) -> TcpStream {
    let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        client,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    client
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(Instant::now() < end, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn infers(pager: &Mutex<Pager<FakeSubstrate>>) -> usize {
    let p = pager.lock().unwrap();
    let calls = p.substrate().calls();
    calls.iter().filter(|c| c.starts_with("infer:")).count()
}

#[test]
fn a_running_reply_stops_when_its_client_leaves() {
    let (dir, pager) = fake_pager_for_v1();
    let pager = Arc::new(pager);
    let agent = {
        let mut p = pager.lock().unwrap();
        p.substrate_mut().clear_script();
        // Long enough that only a stop ends it in time.
        for (text, tokens) in [("word ".repeat(10_000), 10_000), ("after".to_string(), 1)] {
            p.substrate_mut().script_reply(Reply {
                text,
                prompt_tokens: Some(5),
                completion_tokens: Some(tokens),
                duration_ms: 1,
            });
        }
        p.substrate_mut().set_word_takes(Duration::from_millis(5));
        p.create_agent("qwen", 50, None, 1_000_000).unwrap().id
    };
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    let addr = format!("127.0.0.1:{port}");
    let path = format!("/agents/{agent}/infer");

    let client = send(port, &path, r#"{"prompt":"long","max_tokens":500}"#);
    let status = || http(&addr, "GET", "/status", "").1;
    until("the reply never started", || {
        status().contains(&format!("infer {agent}"))
    });
    drop(client);
    let left = Instant::now();
    // This one waits for the pager, which the stopped reply lets go.
    let (st, body) = http(&addr, "POST", &path, r#"{"prompt":"next","max_tokens":20}"#);
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("after"), "{body}");
    assert!(left.elapsed() < Duration::from_secs(1));

    let p = pager.lock().unwrap();
    let spent = p.status().agents[0].budget_spent;
    assert_eq!(spent, 6, "only the reply that was given is charged");
    drop(p);
    handle.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_waiting_request_whose_client_left_is_skipped() {
    let (dir, pager) = fake_pager_for_v1();
    let pager = Arc::new(pager);
    let agent = {
        let mut p = pager.lock().unwrap();
        p.create_agent("qwen", 50, None, 1_000_000).unwrap().id
    };
    let (port, handle) = bloomery_daemon::http::serve_shared(Arc::clone(&pager), 0);
    let busy = pager.lock().unwrap();
    let waiting = [
        send(
            port,
            &format!("/agents/{agent}/infer"),
            r#"{"prompt":"x","max_tokens":20}"#,
        ),
        send(
            port,
            "/v1/chat/completions",
            r#"{"model":"qwen","messages":[{"role":"user","content":"x"}]}"#,
        ),
    ];
    std::thread::sleep(Duration::from_millis(200));
    drop(waiting);
    std::thread::sleep(Duration::from_millis(200));
    drop(busy);
    // Waits for every job, also those nobody waits for.
    assert!(handle.drain(Instant::now() + Duration::from_secs(5)));
    assert_eq!(infers(&pager), 0);
    let p = pager.lock().unwrap();
    assert_eq!(p.status().agents.len(), 1, "no agent for the chat");
    drop(p);
    handle.shutdown();
    let _ = std::fs::remove_dir_all(dir);
}

/// An engine that takes chats and never answers them, and says when their
/// connection ends.
#[test]
fn a_forwarded_chat_is_hung_up_when_its_client_leaves() {
    for head in [
        "",
        "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {}\n\n",
    ] {
        let engine = TcpListener::bind("127.0.0.1:0").unwrap();
        let engine_port = engine.local_addr().unwrap().port();
        let (say, events) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for client in engine.incoming() {
                let mut client = client.unwrap();
                let mut buf = [0; 4096];
                // The daemon first connects just to see whether anyone answers.
                if client.read(&mut buf).unwrap_or(0) == 0 {
                    continue;
                }
                client.write_all(head.as_bytes()).unwrap();
                say.send("asked").unwrap();
                while client.read(&mut buf).unwrap_or(0) > 0 {}
                say.send("hung up").unwrap();
            }
        });
        let (port, handle) = serve_fake_with_passthrough(PassthroughConfig {
            enabled: true,
            base_url: format!("http://127.0.0.1:{engine_port}/v1"),
            model: "m".into(),
            lock_path: std::env::temp_dir().join(format!("bloomery-leave-{}", std::process::id())),
            ..PassthroughConfig::default()
        });
        let chat = r#"{"model":"m","messages":[]}"#;
        let running = send(port, "/v1/chat/completions", chat);
        let wait = Duration::from_secs(5);
        assert_eq!(events.recv_timeout(wait), Ok("asked"));
        // Behind the first, and gone before its turn.
        drop(send(port, "/v1/chat/completions", chat));
        std::thread::sleep(Duration::from_millis(100));
        drop(running);
        assert_eq!(events.recv_timeout(wait), Ok("hung up"));
        assert!(handle.drain(Instant::now() + wait));
        assert!(events.try_recv().is_err(), "the second was sent on");
        handle.shutdown();
    }
}
