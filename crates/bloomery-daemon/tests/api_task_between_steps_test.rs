//! What gets in between two steps of a running task, and how a task is
//! cancelled. GPU-free, over HTTP.
//!
//! Most of these tests hold a task inside a `run` step, whose command waits
//! for a file. The pager is free for exactly that long.

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_core::gguf::GgufMeta;
use bloomery_daemon::config::EnvelopeLens;
use bloomery_daemon::http::{serve_shared_with_swap_gate, ServerHandle};
use bloomery_daemon::pager::CodecGateResult;
use bloomery_daemon::stop::stop;
use bloomery_daemon::swap_gate::SwapGateConfig;
use bloomery_swap::lock::SwapLock;
use common::http;
use common::pager::{fresh_dir, meta, ok, pager_in, write_gguf};
use common::task::{done_reply, wait_for_terminal, FakePager};
use serde_json::{json, Value};

/// Waits for `go`, leaves its own process id in `started`, and says `done`.
const HELD: &str = "echo $$ > started; while [ ! -e go ]; do sleep 0.02; done; echo done";

struct Daemon {
    addr: String,
    handle: ServerHandle,
    pager: Arc<Mutex<FakePager>>,
    sandbox: PathBuf,
    swap_lock: PathBuf,
}

/// Serves one model with `replies` in the script, in the order they are
/// asked for, whoever asks.
fn serve(name: &str, replies: &[&str], tune: impl FnOnce(&mut FakePager)) -> Daemon {
    let dir = fresh_dir(&format!("bloomery-between-steps-{name}"));
    let (mut pager, _, _) = pager_in(&dir, 0, Some(8 << 30));
    for text in replies {
        pager.substrate_mut().script_reply(ok(text));
    }
    pager.set_tasks_enabled(true);
    pager.set_task_journal_path(dir.join("tasks.jsonl"));
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    let meta = GgufMeta {
        training_ctx: 8192,
        ..meta(1000)
    };
    pager.register_model("qwen", &gguf, meta, None).unwrap();
    // Without a passed codec gate a task may not run commands.
    pager.set_codec_gate("qwen", passed_gate()).unwrap();
    tune(&mut pager);
    let sandbox = dir.join("sandbox");
    std::fs::create_dir_all(&sandbox).unwrap();
    let sandbox = std::fs::canonicalize(&sandbox).unwrap();
    let swap_lock = dir.join("swap.lock");
    let gate = SwapGateConfig {
        lock_path: swap_lock.clone(),
        hold_secs: 30,
        health_origin: None,
        start_basalt: false,
    };
    let pager = Arc::new(Mutex::new(pager));
    let (port, handle) = serve_shared_with_swap_gate(Arc::clone(&pager), 0, gate);
    Daemon {
        addr: format!("127.0.0.1:{port}"),
        handle,
        pager,
        sandbox,
        swap_lock,
    }
}

fn passed_gate() -> CodecGateResult {
    CodecGateResult {
        fixture_set: "codec-tasks-v1".to_string(),
        codec: bloomery_core::action::PatchCodec::SearchReplace,
        landed: 20,
        n: 20,
        interval95: (0.84, 1.0),
        provisional: false,
        mutating_verbs: true,
    }
}

impl Daemon {
    fn ask(&self, method: &str, path: &str, body: &Value) -> (u16, Value) {
        let body = match body {
            Value::Null => String::new(),
            body => body.to_string(),
        };
        let (status, answer) = http(&self.addr, method, path, &body);
        (status, serde_json::from_str(&answer).unwrap_or_default())
    }

    fn agent(&self) -> String {
        let (status, made) = self.ask("POST", "/agents", &json!({"model": "qwen"}));
        assert_eq!(status, 201, "{made}");
        made["id"].as_str().unwrap().to_string()
    }

    fn task(&self, agent: &str) -> String {
        let root = self.sandbox.to_str().unwrap();
        let body = json!({
            "goal": "do it",
            "grants": {"read_roots": [root], "write_roots": [root], "commands": [["sh"]]},
            "max_steps": 6,
        });
        let (status, made) = self.ask("POST", &format!("/agents/{agent}/task"), &body);
        assert_eq!(status, 202, "{made}");
        made["task_id"].as_str().unwrap().to_string()
    }

    fn poll(&self, agent: &str, task: &str) -> Value {
        self.ask("GET", &format!("/agents/{agent}/task/{task}"), &Value::Null)
            .1
    }

    fn end_of(&self, agent: &str, task: &str) -> Value {
        serde_json::from_str(&wait_for_terminal(&self.addr, agent, task)).unwrap()
    }

    fn infer(&self, agent: &str) -> (u16, Value) {
        let body = json!({"prompt": "hi", "max_tokens": 16});
        self.ask("POST", &format!("/agents/{agent}/infer"), &body)
    }

    fn cancel(&self, agent: &str, task: &str) -> (u16, Value) {
        let path = format!("/agents/{agent}/task/{task}/cancel");
        self.ask("POST", &path, &Value::Null)
    }

    /// The process id of the command that waits for `go`, once it runs.
    fn held_command(&self) -> i32 {
        let mut pid = None;
        until("the command never started", || {
            let started = std::fs::read_to_string(self.sandbox.join("started"));
            pid = started.ok().and_then(|text| text.trim().parse().ok());
            pid.is_some()
        });
        pid.unwrap()
    }

    fn go(&self) {
        std::fs::write(self.sandbox.join("go"), "").unwrap();
    }
}

fn run(script: &str) -> String {
    format!(
        "<action verb=\"run\">\n{}\n</action>",
        json!(["sh", "-c", script])
    )
}

fn done() -> String {
    done_reply("all good").text
}

fn until(what: &str, mut is_so: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(10);
    while !is_so() {
        assert!(Instant::now() < end, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Gone, or a zombie that its parent has not collected yet.
fn is_dead(pid: i32) -> bool {
    match std::fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat")) {
        Ok(stat) => stat.contains(") Z "),
        Err(_) => true,
    }
}

#[test]
fn another_agent_and_a_chat_are_answered_while_a_task_runs_a_command() {
    let d = serve("chat", &[&run(HELD), "hello", "a chat", &done()], |_| {});
    let (worker, other) = (d.agent(), d.agent());
    let task = d.task(&worker);
    d.held_command();

    let (status, reply) = d.infer(&other);
    assert_eq!((status, &reply["text"]), (200, &json!("hello")), "{reply}");
    let body = json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]});
    let (status, reply) = d.ask("POST", "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    assert_eq!(d.poll(&worker, &task)["status"], "Running");
    let (_, seen) = d.ask("GET", "/status", &Value::Null);
    assert_eq!(seen["stale"], false, "{seen}");

    d.go();
    let end = d.end_of(&worker, &task);
    assert_eq!(end["status"], "Done", "{end}");
    assert_eq!(end["steps"][0]["outcome"], "ran sh exit 0", "{end}");
    d.handle.shutdown();
}

#[test]
fn a_request_that_waits_gets_in_between_two_replies() {
    // Not an action, so the task asks for its next reply at once.
    let d = serve("queue", &["hm"; 19], |p| {
        p.substrate_mut().set_word_takes(Duration::from_millis(40));
    });
    let (worker, other) = (d.agent(), d.agent());
    let task = d.task(&worker);
    until("the task never started", || {
        let (_, seen) = d.ask("GET", "/status", &Value::Null);
        seen["busy_with"] == json!(format!("infer {worker}"))
    });

    assert_eq!(d.infer(&other).0, 200);
    let seen = d.poll(&worker, &task);
    assert_eq!(
        seen["status"], "Running",
        "it had to wait for the whole task"
    );
    assert_eq!(d.end_of(&worker, &task)["status"], "StepsExhausted");
    d.handle.shutdown();
}

#[test]
fn the_agent_of_a_running_task_takes_no_other_prompt() {
    let d = serve("busy", &[&run(HELD), &done(), "hello"], |_| {});
    let worker = d.agent();
    let task = d.task(&worker);
    d.held_command();

    let (status, refused) = d.infer(&worker);
    assert_eq!(status, 409, "{refused}");
    assert_eq!(refused["error"], "agent_busy");
    assert_eq!(refused["task_id"], json!(task));
    let pager = Arc::clone(&d.pager);
    let chat = json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]});
    let (status, refused) = bloomery_daemon::test_support::dispatch_v1_fake(
        &pager,
        "POST",
        "/v1/chat/completions",
        &chat.to_string(),
        Some(&worker),
    );
    assert_eq!(status, 409, "{refused}");
    assert!(refused.contains("agent_busy"), "{refused}");

    d.go();
    assert_eq!(d.end_of(&worker, &task)["status"], "Done");
    let (status, reply) = d.infer(&worker);
    assert_eq!((status, &reply["text"]), (200, &json!("hello")), "{reply}");
    d.handle.shutdown();
}

#[test]
fn a_swap_that_starts_during_a_step_is_waited_out_before_the_next() {
    let d = serve("swap", &[&run(HELD), &done()], |_| {});
    let worker = d.agent();
    let task = d.task(&worker);
    d.held_command();

    let swap = SwapLock::acquire(&d.swap_lock).unwrap();
    // What the swap asks for first. It used to wait for the whole task.
    let (status, freed) = d.ask("POST", "/gpu/release", &json!({}));
    assert_eq!(status, 200, "{freed}");
    assert_eq!(freed["saved"], json!([worker]), "{freed}");
    let infers = |d: &Daemon| {
        let pager = d.pager.lock().unwrap();
        let calls = pager.substrate().calls();
        calls.iter().filter(|c| c.starts_with("infer:")).count()
    };
    d.go();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(d.poll(&worker, &task)["status"], "Running");
    assert_eq!(infers(&d), 1, "a reply was started during the swap");

    drop(swap);
    let end = d.end_of(&worker, &task);
    assert_eq!(end["status"], "Done", "{end}");
    d.handle.shutdown();
}

/// With one place on the card, an agent that got in between has it when the
/// next step comes. The task waits its turn as any request may, and goes on.
#[test]
fn a_task_whose_place_was_taken_gets_it_back() {
    let d = serve("place", &[&run(HELD), "hello", &done()], |p| {
        p.set_engine_limits(Some(1), None);
        p.set_time_share_quantum_ms(150);
    });
    let (worker, other) = (d.agent(), d.agent());
    let task = d.task(&worker);
    d.held_command();
    until("the other agent never got the place", || {
        let (status, answer) = d.infer(&other);
        assert!(status == 200 || status == 409, "{answer}");
        status == 200
    });

    d.go();
    let end = d.end_of(&worker, &task);
    assert_eq!(end["status"], "Done", "{end}");
    d.handle.shutdown();
}

#[test]
fn tasks_run_one_after_another_in_the_order_they_came() {
    let d = serve("order", &[&run(HELD), &done(), &done(), &done()], |_| {});
    let agents = [d.agent(), d.agent(), d.agent()];
    let first = d.task(&agents[0]);
    d.held_command();
    let second = d.task(&agents[1]);
    let third = d.task(&agents[2]);
    std::thread::sleep(Duration::from_millis(100));
    let waits = d.poll(&agents[1], &second);
    assert_eq!(
        (&waits["status"], &waits["steps"]),
        (&json!("Running"), &json!([]))
    );

    // One that waits can be cancelled, and is over at once.
    assert_eq!(d.cancel(&agents[1], &second).0, 202);
    assert_eq!(d.end_of(&agents[1], &second)["status"], "Cancelled");
    assert_eq!(d.poll(&agents[2], &third)["status"], "Running");

    d.go();
    assert_eq!(d.end_of(&agents[0], &first)["status"], "Done");
    assert_eq!(d.end_of(&agents[2], &third)["status"], "Done");
    d.handle.shutdown();
}

#[test]
fn cancelling_kills_the_command_and_frees_the_agent() {
    let d = serve("cancel-run", &[&run(HELD), "hello"], |_| {});
    let (worker, other) = (d.agent(), d.agent());
    let task = d.task(&worker);
    let command = d.held_command();

    assert_eq!(
        d.cancel(&other, &task).0,
        404,
        "it is not that agent's task"
    );
    assert_eq!(d.cancel(&worker, "task-99").0, 404);
    assert_eq!(d.poll(&worker, &task)["status"], "Running");
    assert_eq!(d.cancel(&worker, &task), (202, json!({"task_id": task})));

    let end = d.end_of(&worker, &task);
    assert_eq!(end["status"], "Cancelled", "{end}");
    let step = &end["steps"][0];
    assert_eq!(
        step["outcome"], "ran sh until the task was cancelled",
        "{end}"
    );
    assert_eq!(step["failed"], true);
    until("the command outlived its task", || is_dead(command));

    let (status, over) = d.cancel(&worker, &task);
    assert_eq!(
        (status, &over["error"]),
        (409, &json!("task_over")),
        "{over}"
    );
    assert_eq!(over["status"], "Cancelled");
    assert_eq!(d.infer(&worker).0, 200);
    d.handle.shutdown();
}

#[test]
fn cancelling_ends_a_reply_and_undoes_its_turn() {
    cancel_within_a_reply(EnvelopeLens::V1);
}

#[test]
fn cancelling_ends_a_reply_that_is_still_being_thought_about() {
    cancel_within_a_reply(EnvelopeLens::V7);
}

fn cancel_within_a_reply(envelope: EnvelopeLens) {
    let endless = "word ".repeat(2_000);
    let name = format!("cancel-reply-{envelope:?}");
    let d = serve(&name, &[&endless, "hello"], |p| {
        let fake = p.substrate_mut();
        fake.set_word_takes(Duration::from_millis(10));
        fake.set_chat_format(true);
        fake.enable_token_log(true);
        fake.set_replaces(true, true);
        p.set_model_envelope("qwen", envelope).unwrap();
    });
    let worker = d.agent();
    let task = d.task(&worker);
    until("the reply never started", || {
        let (_, seen) = d.ask("GET", "/status", &Value::Null);
        seen["busy_with"] == json!(format!("infer {worker}"))
    });

    assert_eq!(d.cancel(&worker, &task).0, 202);
    let end = d.end_of(&worker, &task);
    assert_eq!(end["status"], "Cancelled", "{end}");
    assert_eq!(end["steps"], json!([]));
    let (_, seen) = d.ask("GET", "/status", &Value::Null);
    assert_eq!(seen["agents"][0]["budget_spent"], 0, "{seen}");
    assert_eq!(d.infer(&worker).0, 200);
    d.handle.shutdown();
}

#[test]
fn a_stopping_daemon_ends_its_tasks_and_their_commands() {
    let d = serve("stop", &[&run(HELD)], |_| {});
    let worker = d.agent();
    d.task(&worker);
    let command = d.held_command();

    let asked = Instant::now();
    assert!(stop(&d.handle, &d.pager, asked + Duration::from_secs(20)));
    assert!(asked.elapsed() < Duration::from_secs(10));
    until("the command outlived the daemon", || is_dead(command));
}
