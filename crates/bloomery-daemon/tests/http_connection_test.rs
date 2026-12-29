//! What one connection may do to the others, over the real daemon.
//! `http/listen.rs` tests the limits themselves with short ones.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use bloomery_daemon::passthrough::PassthroughConfig;
use bloomery_daemon::test_support::{serve_fake, serve_fake_with_passthrough};
use common::http;

const AGENT: &str = r#"{"model":"qwen","priority":50,"budget_tokens":1000}"#;

/// Four uploads that stop halfway used to hold all four workers for good,
/// and nothing was answered from then on.
#[test]
fn stalled_uploads_do_not_keep_other_requests_waiting() {
    let (port, handle) = serve_fake();
    let addr = format!("127.0.0.1:{port}");
    let stalled: Vec<_> = (0..4)
        .map(|_| {
            let mut client = TcpStream::connect(&addr).unwrap();
            write!(
                client,
                "POST /agents HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\n\r\n{}",
                AGENT.len(),
                &AGENT[..10]
            )
            .unwrap();
            client
        })
        .collect();
    std::thread::sleep(Duration::from_millis(100));

    let started = Instant::now();
    assert_eq!(http(&addr, "GET", "/status", "").0, 200);
    assert_eq!(http(&addr, "POST", "/agents", AGENT).0, 201);
    let took = started.elapsed();
    assert!(took < Duration::from_secs(2), "took {took:?}");

    // One that goes on after all is answered.
    let mut late = &stalled[0];
    late.write_all(&AGENT.as_bytes()[10..]).unwrap();
    let mut status = String::new();
    BufReader::new(late).read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 201"), "{status}");
    drop(stalled);
    handle.shutdown();
}

#[test]
fn a_connection_serves_one_request_after_another() {
    let (port, handle) = serve_fake();
    let client = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut reader = BufReader::new(client.try_clone().unwrap());
    let mut ask = |request: &str| {
        (&client).write_all(request.as_bytes()).unwrap();
        let (mut status, mut length) = (String::new(), 0);
        reader.read_line(&mut status).unwrap();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = n.trim().parse().unwrap();
            }
            if line == "\r\n" {
                break;
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        (status, body)
    };
    for _ in 0..3 {
        let (status, body) = ask("GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        assert!(serde_json::from_slice::<serde_json::Value>(&body).is_ok());
        let (status, _) = ask("GET /nothing HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status.starts_with("HTTP/1.1 404"), "{status}");
    }
    drop(client);
    handle.shutdown();
}

/// An engine that dies in the middle of a reply must not look like one that
/// finished it.
#[test]
fn a_forwarded_reply_that_breaks_off_reaches_the_client_as_broken() {
    let engine = TcpListener::bind("127.0.0.1:0").unwrap();
    let engine_port = engine.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for client in engine.incoming() {
            let mut client = client.unwrap();
            let mut request = [0; 4096];
            // The daemon first connects just to see whether anyone answers.
            if client.read(&mut request).unwrap_or(0) > 0 {
                let _ = client.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                      Transfer-Encoding: chunked\r\n\r\nb\r\ndata: half\n\r\n",
                );
            }
        }
    });
    let (port, handle) = serve_fake_with_passthrough(PassthroughConfig {
        enabled: true,
        base_url: format!("http://127.0.0.1:{engine_port}/v1"),
        model: "m".into(),
        lock_path: std::env::temp_dir().join(format!("bloomery-broken-{}", std::process::id())),
        ..PassthroughConfig::default()
    });
    let body = r#"{"model":"m","messages":[]}"#;
    let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut answer = Vec::new();
    let _ = client.read_to_end(&mut answer);
    let answer = String::from_utf8_lossy(&answer);
    assert!(answer.contains("data: half"), "{answer}");
    assert!(!answer.ends_with("0\r\n\r\n"), "{answer}");
    handle.shutdown();
}
