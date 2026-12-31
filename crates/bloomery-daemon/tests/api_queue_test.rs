//! The line for the model, over the socket: who goes first, who is refused,
//! and who does not have to wait in it at all.

mod common;

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_core::journal::{replay, Event};
use bloomery_daemon::http::{serve_shared, ServerHandle};
use bloomery_daemon::pager::Pager;
use bloomery_daemon::queue::QueueConfig;
use bloomery_daemon::test_support::fake_pager_for_v1;
use bloomery_substrate::fake::FakeSubstrate;
use bloomery_substrate::Reply;
use common::http;

struct Daemon {
    dir: PathBuf,
    pager: Arc<Mutex<Pager<FakeSubstrate>>>,
    addr: String,
    handle: ServerHandle,
}

fn daemon(queue: QueueConfig) -> Daemon {
    let (dir, pager) = fake_pager_for_v1();
    {
        let mut p = pager.lock().unwrap();
        p.set_queue(queue);
        p.set_defaults(100, 1_000_000);
        for _ in 0..20 {
            p.substrate_mut().script_reply(Reply {
                text: "ok".to_string(),
                prompt_tokens: Some(1),
                completion_tokens: Some(1),
                duration_ms: 1,
            });
        }
    }
    let pager = Arc::new(pager);
    let (port, handle) = serve_shared(Arc::clone(&pager), 0);
    Daemon {
        dir,
        pager,
        addr: format!("127.0.0.1:{port}"),
        handle,
    }
}

impl Daemon {
    fn agent(&self, priority: u8) -> String {
        let body = format!(r#"{{"model":"qwen","priority":{priority}}}"#);
        let (status, body) = http(&self.addr, "POST", "/agents", &body);
        assert_eq!(status, 201, "{body}");
        let agent: serde_json::Value = serde_json::from_str(&body).unwrap();
        agent["id"].as_str().unwrap().to_string()
    }

    fn send(&self, method: &str, path: &str, header: &str, body: &str) -> TcpStream {
        let mut client = TcpStream::connect(&self.addr).unwrap();
        write!(
            client,
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
             {header}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        client
    }

    fn infer(&self, agent: &str, header: &str, prompt: &str) -> TcpStream {
        let body = format!(r#"{{"prompt":"{prompt}","max_tokens":20}}"#);
        self.send("POST", &format!("/agents/{agent}/infer"), header, &body)
    }

    fn queue(&self) -> serde_json::Value {
        let (_, body) = http(&self.addr, "GET", "/status", "");
        serde_json::from_str::<serde_json::Value>(&body).unwrap()["queue"].clone()
    }

    fn until_waiting(&self, many: usize) {
        let end = Instant::now() + Duration::from_secs(10);
        loop {
            let queue = self.queue();
            if queue["busy"] == true && queue["waiting"] == many {
                return;
            }
            assert!(Instant::now() < end, "never {many} in line: {queue}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn over(self) {
        self.handle.shutdown();
        let _ = std::fs::remove_dir_all(self.dir);
    }
}

fn answer(mut client: TcpStream) -> (u16, String) {
    let mut answer = String::new();
    client.read_to_string(&mut answer).unwrap();
    let status = answer.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = answer.split_once("\r\n\r\n").unwrap().1.to_string();
    (status, body)
}

/// What the model was asked, in the order it was asked.
fn prompts(dir: &Path) -> Vec<String> {
    replay(&dir.join("j.jsonl"))
        .unwrap()
        .into_iter()
        .filter_map(|event| match event {
            Event::InferStarted { prompt, .. } => Some(prompt),
            _ => None,
        })
        .collect()
}

#[test]
fn replies_go_by_priority_and_then_by_who_came_first() {
    let daemon = daemon(QueueConfig::default());
    let (low, high, plain) = (daemon.agent(10), daemon.agent(200), daemon.agent(100));
    let parked = daemon.agent(1);
    let busy = daemon.pager.lock().unwrap();
    let mut clients = vec![daemon.infer(&plain, "", "running")];
    daemon.until_waiting(0);
    let suspend = format!("/agents/{parked}/suspend");
    for (n, (agent, header, prompt)) in [
        (&low, "", "low"),
        (&plain, "", "first"),
        (&high, "", "high"),
        (&plain, "", "second"),
        (&low, "X-Bloomery-Priority: 250\r\n", "low, but urgent"),
    ]
    .into_iter()
    .enumerate()
    {
        clients.push(daemon.infer(agent, header, prompt));
        daemon.until_waiting(n + 1);
    }
    // It stands before them all, and a chat without an agent has the default.
    clients.push(daemon.send("POST", &suspend, "", ""));
    daemon.until_waiting(6);
    let chat = r#"{"model":"qwen","messages":[{"role":"user","content":"third"}]}"#;
    clients.push(daemon.send("POST", "/v1/chat/completions", "", chat));
    daemon.until_waiting(7);
    let queue = daemon.queue();
    assert!(queue["longest_wait_ms"].as_u64().is_some(), "{queue}");
    drop(busy);

    for client in clients {
        let (status, body) = answer(client);
        assert!(status < 300, "{status} {body}");
    }
    let asked = prompts(&daemon.dir);
    assert_eq!(
        asked,
        [
            "running",
            "low, but urgent",
            "high",
            "first",
            "second",
            "user: third\nassistant:",
            "low"
        ]
    );
    let queue = daemon.queue();
    assert_eq!(
        (&queue["busy"], &queue["waiting"]),
        (&false.into(), &0.into())
    );
    daemon.over();
}

#[test]
fn whoever_cannot_wait_is_told_so_and_can_try_again() {
    let daemon = daemon(QueueConfig {
        max_waiting: 1,
        max_wait_secs: 900,
    });
    let agent = daemon.agent(100);
    let busy = daemon.pager.lock().unwrap();
    let running = daemon.infer(&agent, "", "running");
    daemon.until_waiting(0);

    let hurried = daemon.infer(&agent, "X-Bloomery-Max-Wait-Ms: 40\r\n", "hurried");
    let (status, body) = answer(hurried);
    assert_eq!(status, 503, "{body}");
    assert!(body.contains(r#""error":"queue_timeout""#), "{body}");
    daemon.until_waiting(0);

    let waits = daemon.infer(&agent, "", "waits");
    daemon.until_waiting(1);
    let (status, body) = answer(daemon.infer(&agent, "", "too many"));
    assert_eq!(status, 503, "{body}");
    assert!(body.contains(r#""error":"queue_full""#), "{body}");
    let chat = r#"{"model":"qwen","messages":[{"role":"user","content":"too many"}]}"#;
    let (status, body) = answer(daemon.send("POST", "/v1/chat/completions", "", chat));
    assert_eq!(status, 503, "{body}");
    let error = &serde_json::from_str::<serde_json::Value>(&body).unwrap()["error"];
    assert_eq!(error["code"], "queue_full");
    assert_eq!(error["type"], "server_error");
    drop(busy);

    assert_eq!(answer(running).0, 200);
    assert_eq!(answer(waits).0, 200);
    assert_eq!(answer(daemon.infer(&agent, "", "again")).0, 200);
    assert_eq!(prompts(&daemon.dir), ["running", "waits", "again"]);
    daemon.over();
}

#[test]
fn a_wrong_request_hears_so_before_its_turn() {
    let daemon = daemon(QueueConfig::default());
    let agent = daemon.agent(100);
    let busy = daemon.pager.lock().unwrap();
    let running = daemon.infer(&agent, "", "running");
    daemon.until_waiting(0);

    let infer = format!("/agents/{agent}/infer");
    for (path, header, body) in [
        (infer.as_str(), "", "{"),
        (infer.as_str(), "X-Bloomery-Priority: 300\r\n", "{}"),
        ("/v1/chat/completions", "", "{"),
        (
            "/v1/chat/completions",
            "X-Bloomery-Max-Wait-Ms: soon\r\n",
            "{}",
        ),
    ] {
        let (status, answer) = answer(daemon.send("POST", path, header, body));
        assert_eq!(status, 400, "{path} {header}{body}: {answer}");
    }
    drop(busy);
    assert_eq!(answer(running).0, 200);
    daemon.over();
}

/// What only looks at the pager waits for the reply that runs, and for none
/// of those in line.
#[test]
fn a_quick_request_does_not_stand_in_line() {
    let daemon = daemon(QueueConfig::default());
    let agent = daemon.agent(100);
    let go = daemon.pager.lock().unwrap().substrate_mut().hold_words();
    let running = daemon.infer(&agent, "", "running");
    daemon.until_waiting(0);
    let waits = daemon.infer(&agent, "", "waits");
    daemon.until_waiting(1);

    let quick = [
        ("GET", "/v1/models", ""),
        ("POST", "/agents", r#"{"model":"qwen"}"#),
        ("GET", "/no/such/route", ""),
    ]
    .map(|(method, path, body)| daemon.send(method, path, "", body));
    // Until they are there: nothing shows it.
    std::thread::sleep(Duration::from_millis(300));
    go.send(()).unwrap();
    assert_eq!(answer(running).0, 200);
    // The next reply cannot end before `go` is dropped.
    let statuses = quick.map(|client| {
        client
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        answer(client).0
    });
    assert_eq!(statuses, [200, 201, 404]);
    drop(go);
    assert_eq!(answer(waits).0, 200);
    daemon.over();
}
