//! `[passthrough] tools_only`: chats that use tools go to Basalt, which
//! implements them, and everything else stays on the native pager.
//! `chats_only`: every chat that names no agent goes there.
//!
//! Without it a native daemon refused every Hermes request, because Hermes
//! sends its tools each turn (Dec 25, 2026).

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bloomery_daemon::http::ServerHandle;
use bloomery_daemon::passthrough::PassthroughConfig;
use bloomery_daemon::test_support::serve_fake_with_passthrough;

/// The model `serve_fake` registers.
const MODEL: &str = "qwen";
const UPSTREAM: &str = r#"{"served_by":"basalt"}"#;
const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"generate_image"}}]"#;

struct Rig {
    port: u16,
    handle: ServerHandle,
    lock_path: PathBuf,
    /// Every request the fake Basalt got: path and body.
    seen: Arc<Mutex<Vec<(String, String)>>>,
}

/// Reads one request and returns its path and its body.
fn read_request(stream: &TcpStream) -> Option<(String, String)> {
    let mut reader = BufReader::new(stream);
    let mut first = String::new();
    reader.read_line(&mut first).ok()?;
    let path = first.split_whitespace().nth(1)?.to_string();
    let mut len = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        if line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().ok()?;
            }
        }
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body).ok()?;
    Some((path, String::from_utf8(body).ok()?))
}

fn rig(tag: &str) -> Rig {
    rig_with(tag, |cfg| cfg.tools_only = true)
}

fn rig_with(tag: &str, choose: impl FnOnce(&mut PassthroughConfig)) -> Rig {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let basalt = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            // A bare connect is the daemon checking that Basalt is up.
            let Some(request) = read_request(&stream) else {
                continue;
            };
            log.lock().unwrap().push(request);
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{UPSTREAM}",
                UPSTREAM.len()
            );
        }
    });
    let lock_path = std::env::temp_dir().join(format!("bloomery-{tag}-{}", std::process::id()));
    let mut cfg = PassthroughConfig {
        enabled: true,
        base_url: format!("http://127.0.0.1:{basalt}/v1"),
        model: MODEL.into(),
        lock_path: lock_path.clone(),
        hold_secs: 8,
        ..PassthroughConfig::default()
    };
    choose(&mut cfg);
    let (port, handle) = serve_fake_with_passthrough(cfg);
    Rig {
        port,
        handle,
        lock_path,
        seen,
    }
}

fn http(port: u16, method: &str, path: &str, headers: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let status = raw.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = raw.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    (status, body.to_string())
}

/// A chat with `messages` and, after them, `extra` fields.
fn chat(messages: &str, extra: &str) -> String {
    format!(r#"{{"model":"{MODEL}","messages":[{messages}]{extra}}}"#)
}

const HI: &str = r#"{"role":"user","content":"hi"}"#;

#[test]
fn chats_that_use_tools_reach_basalt_unchanged() {
    let r = rig("tools-forward");
    let call = r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1"}]}"#;
    let result = r#"{"role":"tool","tool_call_id":"c1","content":"done"}"#;
    let bodies = [
        chat(HI, &format!(r#",{TOOLS},"stream":true,"temperature":0.7"#)),
        // Later turns carry tool history even when no tools are offered.
        chat(&format!("{HI},{call}"), ""),
        chat(&format!("{HI},{result}"), ""),
        chat(HI, r#","functions":[{"name":"f"}]"#),
    ];
    for body in &bodies {
        let got = http(r.port, "POST", "/v1/chat/completions", "", body);
        assert_eq!(got, (200, UPSTREAM.to_string()), "{body}");
    }
    let seen = r.seen.lock().unwrap().clone();
    let want: Vec<_> = bodies
        .iter()
        .map(|b| ("/v1/chat/completions".to_string(), b.clone()))
        .collect();
    assert_eq!(seen, want);
    r.handle.shutdown();
}

#[test]
fn everything_else_stays_native() {
    let r = rig("tools-native");
    for body in [
        chat(HI, ""),
        // Asks for nothing, so there is nothing Basalt is needed for.
        chat(HI, r#","tools":[],"tool_choice":"none""#),
    ] {
        let (status, reply) = http(r.port, "POST", "/v1/chat/completions", "", &body);
        assert_eq!(status, 200, "{reply}");
        assert!(!reply.contains("basalt"), "{reply}");
    }
    // Not about tools, so still refused by name.
    let body = chat(HI, r#","n":2"#);
    assert_eq!(
        http(r.port, "POST", "/v1/chat/completions", "", &body).0,
        400
    );
    for path in ["/v1/models", "/health", "/status"] {
        assert_eq!(http(r.port, "GET", path, "", "").0, 200, "{path}");
    }
    assert_eq!(*r.seen.lock().unwrap(), []);
    r.handle.shutdown();
}

/// Basalt knows nothing of the pager's agents: forwarding would answer
/// without that agent's conversation or budget.
#[test]
fn a_named_agent_is_refused_rather_than_forwarded() {
    let r = rig("tools-agent");
    let body = chat(HI, &format!(",{TOOLS}"));
    let agent = "X-Bloomery-Agent: a1\r\n";
    let (status, reply) = http(r.port, "POST", "/v1/chat/completions", agent, &body);
    assert_eq!(status, 400, "{reply}");
    assert!(reply.contains("unsupported_parameter"), "{reply}");
    assert_eq!(*r.seen.lock().unwrap(), []);
    r.handle.shutdown();
}

#[test]
fn another_models_tools_are_still_refused() {
    let r = rig("tools-other");
    let body = chat(HI, &format!(",{TOOLS}")).replace(MODEL, "other");
    assert_eq!(
        http(r.port, "POST", "/v1/chat/completions", "", &body).0,
        400
    );
    assert_eq!(*r.seen.lock().unwrap(), []);
    r.handle.shutdown();
}

#[test]
fn a_tool_chat_waits_out_a_gpu_swap() {
    let r = rig("tools-swap");
    let lock = File::create(&r.lock_path).unwrap();
    let rc = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);
    let (port, body) = (r.port, chat(HI, &format!(",{TOOLS}")));
    let held = thread::spawn(move || http(port, "POST", "/v1/chat/completions", "", &body));
    thread::sleep(Duration::from_millis(400));
    assert!(!held.is_finished());
    drop(lock);
    assert_eq!(held.join().unwrap(), (200, UPSTREAM.to_string()));
    let _ = std::fs::remove_file(&r.lock_path);
    r.handle.shutdown();
}

#[test]
fn chats_only_forwards_every_chat_without_an_agent_and_nothing_else() {
    let journal = std::env::temp_dir().join(format!("bloomery-chats-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&journal);
    let row = journal.clone();
    let r = rig_with("chats-only", |cfg| {
        cfg.chats_only = true;
        cfg.journal = Some(row);
    });
    let bodies = [
        chat(HI, ""),
        chat(HI, &format!(r#",{TOOLS},"stream":true"#)),
        // Native `/v1` refuses this one; Basalt can say for itself.
        chat(HI, r#","n":2"#),
    ];
    for body in &bodies {
        let got = http(r.port, "POST", "/v1/chat/completions", "", body);
        assert_eq!(got, (200, UPSTREAM.to_string()), "{body}");
    }

    // An agent, another model and every other route stay with the daemon.
    let created = http(r.port, "POST", "/agents", "", r#"{"model":"qwen"}"#).1;
    let created: serde_json::Value = serde_json::from_str(&created).unwrap();
    let agent = format!("X-Bloomery-Agent: {}\r\n", created["id"].as_str().unwrap());
    let reply = http(r.port, "POST", "/v1/chat/completions", &agent, &bodies[0]);
    assert_eq!(reply.0, 200, "{}", reply.1);
    let other = bodies[0].replace(MODEL, "other");
    assert_ne!(
        http(r.port, "POST", "/v1/chat/completions", "", &other).1,
        UPSTREAM
    );
    for path in ["/v1/models", "/health", "/status"] {
        assert_eq!(http(r.port, "GET", path, "", "").0, 200, "{path}");
    }
    // Without tools a chat goes with thinking off, as native `/v1` answers it.
    let off = r#","enable_thinking":false"#;
    let sent = [
        chat(HI, off),
        bodies[1].clone(),
        chat(HI, &format!(r#","n":2{off}"#)),
    ];
    let seen = r.seen.lock().unwrap().clone();
    assert_eq!(seen.into_iter().map(|s| s.1).collect::<Vec<_>>(), sent);
    r.handle.shutdown();

    let rows = std::fs::read_to_string(&journal).unwrap();
    assert_eq!(rows.lines().count(), bodies.len(), "{rows}");
    assert!(
        rows.lines().all(|row| row.contains(r#""status":200"#)),
        "{rows}"
    );
    assert!(!rows.contains("hi"), "{rows}");
    let _ = std::fs::remove_file(&journal);
}

/// With `chats_only` the boot probe's one-token chats reached Basalt, which
/// spent the token on thinking and answered no text. The probe failed, and
/// every new agent was refused as unprofiled (Dec 26, 2026).
#[test]
fn the_boot_probes_chats_stay_native_except_those_with_tools() {
    for (tag, chats_only) in [("probe-chats", true), ("probe-tools", false)] {
        let r = rig_with(tag, |cfg| {
            cfg.chats_only = chats_only;
            cfg.tools_only = !chats_only;
        });
        let probe = "/v1/probe/chat/completions";
        let (status, reply) = http(r.port, "POST", probe, "", &chat(HI, r#","max_tokens":1"#));
        assert_eq!(status, 200, "{tag}: {reply}");
        assert!(!reply.contains("basalt"), "{tag}: {reply}");
        assert_eq!(*r.seen.lock().unwrap(), [], "{tag}");

        // Native `/v1` refuses tools, so the profile says what Basalt does.
        let tools = chat(HI, &format!(",{TOOLS}"));
        let got = http(r.port, "POST", probe, "", &tools);
        assert_eq!(got, (200, UPSTREAM.to_string()), "{tag}");
        let seen = r.seen.lock().unwrap().clone();
        assert_eq!(seen, [("/v1/chat/completions".to_string(), tools)], "{tag}");
        r.handle.shutdown();
    }
}
