//! Looking after agents and tasks over HTTP: who is there, more budget, and
//! clearing what nobody uses. GPU-free.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bloomery_daemon::http::{serve_shared, ServerHandle};
use bloomery_daemon::task::registry::KEPT_RESULTS;
use common::http;
use common::pager::{fresh_dir, meta, ok, pager_in, write_gguf};
use common::task::{done_reply, FakePager};
use serde_json::{json, Value};

const DAY: u64 = 24 * 60 * 60;
const FIND: &str = "<action verb=\"find\" pattern=\"x\" path=\".\">\n</action>";

struct Daemon {
    addr: String,
    handle: ServerHandle,
    pager: Arc<Mutex<FakePager>>,
    sandbox: PathBuf,
}

fn serve(name: &str, replies: &[&str]) -> Daemon {
    let dir = fresh_dir(&format!("bloomery-look-after-{name}"));
    let (mut pager, _, _) = pager_in(&dir, 0, Some(8 << 30));
    for text in replies {
        pager.substrate_mut().script_reply(ok(text));
    }
    pager.set_tasks_enabled(true);
    pager.set_task_journal_path(dir.join("tasks.jsonl"));
    let gguf = write_gguf(&dir, "qwen.gguf", b"weights");
    pager
        .register_model("qwen", &gguf, meta(1000), None)
        .unwrap();
    let sandbox = dir.join("sandbox");
    std::fs::create_dir_all(&sandbox).unwrap();
    let pager = Arc::new(Mutex::new(pager));
    let (port, handle) = serve_shared(Arc::clone(&pager), 0);
    Daemon {
        addr: format!("127.0.0.1:{port}"),
        handle,
        pager,
        sandbox,
    }
}

impl Daemon {
    fn ask(&self, method: &str, path: &str, body: &Value) -> (u16, Value) {
        let (status, body) = http(&self.addr, method, path, &body.to_string());
        (status, serde_json::from_str(&body).unwrap_or(Value::Null))
    }

    fn get(&self, path: &str) -> (u16, Value) {
        self.ask("GET", path, &Value::Null)
    }

    fn agent(&self, budget: u64) -> String {
        let body = json!({"model": "qwen", "window_cap": 2048, "budget_tokens": budget});
        let (status, agent) = self.ask("POST", "/agents", &body);
        assert_eq!(status, 201, "{agent}");
        agent["id"].as_str().unwrap().to_string()
    }

    fn infer(&self, id: &str) -> (u16, Value) {
        let body = json!({"prompt": "hi", "max_tokens": 8});
        self.ask("POST", &format!("/agents/{id}/infer"), &body)
    }

    fn age(&self, id: &str, secs: u64) {
        self.pager.lock().unwrap().age_agent(id, secs);
    }

    fn start_task(&self, id: &str) -> String {
        let grants = json!({"read_roots": [self.sandbox], "write_roots": [], "commands": []});
        let body = json!({"goal": "g", "grants": grants, "max_steps": 5});
        let (status, task) = self.ask("POST", &format!("/agents/{id}/task"), &body);
        assert_eq!(status, 202, "{task}");
        task["task_id"].as_str().unwrap().to_string()
    }

    fn wait_for(&self, id: &str, task: &str) -> Value {
        let over = common::task::wait_for_terminal(&self.addr, id, task);
        serde_json::from_str(&over).unwrap()
    }

    fn ids(&self) -> Vec<String> {
        let (_, all) = self.get("/agents");
        let rows = all["agents"].as_array().unwrap();
        rows.iter()
            .map(|a| a["id"].as_str().unwrap().to_string())
            .collect()
    }
}

#[test]
fn agents_are_listed_and_each_can_be_asked_about() {
    let d = serve("list", &[]);
    assert_eq!(d.get("/agents").1["agents"], json!([]));
    let (a, b) = (d.agent(1000), d.agent(2000));
    let (status, all) = d.get("/agents");
    assert_eq!(status, 200);
    assert_eq!(all["stale"], false);
    assert_eq!(all.as_object().unwrap().len(), 2, "{all}");
    assert_eq!(d.ids(), [a.clone(), b.clone()]);

    let (status, one) = d.get(&format!("/agents/{b}"));
    assert_eq!(status, 200);
    assert_eq!(one, all["agents"][1]);
    assert_eq!(one["budget_granted"], 2000);
    assert_eq!(one["task_id"], Value::Null);
    assert!(one["last_used"].as_u64().unwrap() > 1_700_000_000);

    let (status, none) = d.get("/agents/nobody");
    assert_eq!((status, &none["error"]), (404, &json!("unknown_agent")));
    d.handle.shutdown();
}

/// The list is there while a reply is being made, like `/status`.
#[test]
fn the_list_does_not_wait_for_a_reply() {
    let d = serve("busy", &[]);
    let a = d.agent(1000);
    d.get("/agents");
    let held = d.pager.lock().unwrap();
    let (status, all) = d.get("/agents");
    assert_eq!((status, &all["stale"]), (200, &json!(true)));
    assert_eq!(d.get(&format!("/agents/{a}")).0, 200);
    drop(held);
    d.handle.shutdown();
}

#[test]
fn a_spent_budget_can_be_topped_up() {
    let d = serve("budget", &["one", "two"]);
    let a = d.agent(10);
    let budget = format!("/agents/{a}/budget");
    assert_eq!(d.infer(&a).0, 200);
    let (status, refused) = d.infer(&a);
    assert_eq!(
        (status, &refused["error"]),
        (402, &json!("budget_exhausted"))
    );

    let (status, after) = d.ask("POST", &budget, &json!({"add_tokens": 90}));
    assert_eq!((status, &after["budget_granted"]), (200, &json!(100)));
    let spent = after["budget_spent"].as_u64().unwrap();
    assert!(spent > 0);
    assert_eq!(after["remaining"], 100 - spent);
    assert_eq!(d.infer(&a).0, 200);

    assert_eq!(d.ask("POST", &budget, &json!({"add_tokens": 0})).0, 400);
    assert_eq!(d.ask("POST", &budget, &json!({})).0, 400);
    let nobody = d.ask("POST", "/agents/nobody/budget", &json!({"add_tokens": 1}));
    assert_eq!(nobody.0, 404);
    d.handle.shutdown();
}

#[test]
fn only_agents_unused_for_long_enough_are_cleared() {
    let d = serve("clear", &["hello"]);
    let (old, older, used, new) = (d.agent(100), d.agent(100), d.agent(100), d.agent(100));
    d.age(&old, 8 * DAY);
    d.age(&older, 30 * DAY);
    d.age(&used, 30 * DAY);
    assert_eq!(d.infer(&used).0, 200);

    let week = json!({"unused_secs": 7 * DAY, "dry_run": true});
    let (status, would) = d.ask("POST", "/agents/clear", &week);
    assert_eq!(status, 200);
    let ids = |answer: &Value| -> Vec<String> {
        let rows = answer["cleared"].as_array().unwrap();
        rows.iter()
            .map(|a| a["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(ids(&would), [older.clone(), old.clone()]);
    assert_eq!(would["dry_run"], true);
    assert_eq!(d.ids().len(), 4, "a dry run removes nobody");

    let (_, gone) = d.ask("POST", "/agents/clear", &json!({"unused_secs": 7 * DAY}));
    assert_eq!(ids(&gone), [older, old]);
    assert_eq!(gone["failed"], json!([]));
    assert_eq!(d.ids(), [used, new]);

    // How old is old has to be said.
    assert_eq!(d.ask("POST", "/agents/clear", &json!({})).0, 400);
    assert_eq!(d.ids().len(), 2);
    d.handle.shutdown();
}

/// While a reply holds the pager, lists come from what it said last.
#[test]
fn an_agent_that_is_gone_is_not_listed_while_the_pager_is_busy() {
    let d = serve("gone", &[]);
    let (cleared, deleted, stays) = (d.agent(100), d.agent(100), d.agent(100));
    d.age(&cleared, 8 * DAY);
    assert_eq!(d.ids().len(), 3);
    let while_busy = || {
        let _busy = d.pager.lock().unwrap();
        d.ids()
    };

    d.ask("POST", "/agents/clear", &json!({"unused_secs": 7 * DAY}));
    assert_eq!(while_busy(), [deleted.clone(), stays.clone()]);
    let path = format!("/agents/{deleted}");
    assert_eq!(d.ask("DELETE", &path, &Value::Null).0, 204);
    assert_eq!(while_busy(), [stays]);
    d.handle.shutdown();
}

#[test]
fn an_agent_with_a_task_is_not_cleared() {
    let d = serve(
        "task",
        &[FIND, &done_reply("ok").text, &done_reply("ok").text],
    );
    let (a, b) = (d.agent(100_000), d.agent(100_000));
    d.pager
        .lock()
        .unwrap()
        .substrate_mut()
        .set_word_takes(Duration::from_millis(100));
    let first = d.start_task(&a);
    // It waits for the first one, so it has not taken its agent yet.
    let second = d.start_task(&b);
    d.age(&a, 30 * DAY);
    d.age(&b, 30 * DAY);
    let (_, gone) = d.ask("POST", "/agents/clear", &json!({"unused_secs": 0}));
    assert_eq!(gone["cleared"], json!([]));
    d.wait_for(&a, &first);
    d.wait_for(&b, &second);
    let (_, gone) = d.ask("POST", "/agents/clear", &json!({"unused_secs": 0}));
    assert_eq!(gone["cleared"].as_array().unwrap().len(), 2);
    d.handle.shutdown();
}

#[test]
fn a_running_task_shows_its_steps_and_the_agent_its_task() {
    let d = serve("steps", &[FIND, &done_reply("ok").text]);
    let a = d.agent(100_000);
    let go_on = d.pager.lock().unwrap().substrate_mut().hold_words();
    let task = d.start_task(&a);
    let path = format!("/agents/{a}/task/{task}");
    let running = d.get(&path).1;
    assert_eq!(
        (&running["status"], &running["steps"]),
        (&json!("Running"), &json!([]))
    );

    // The first reply, word by word, and none of the second one's.
    for _ in 0..FIND.split_inclusive(' ').count() {
        go_on.send(()).unwrap();
    }
    let step = loop {
        let now = d.get(&path).1;
        assert_eq!(now["status"], "Running", "{now}");
        if let Some(step) = now["steps"].as_array().unwrap().first() {
            break step.clone();
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(step["verb"], "find");
    assert_eq!(d.get(&format!("/agents/{a}")).1["task_id"], task.as_str());
    let (status, refused) = d.ask("DELETE", &path, &Value::Null);
    assert_eq!((status, &refused["error"]), (409, &json!("task_running")));

    drop(go_on);
    let over = d.wait_for(&a, &task);
    assert_eq!(over["steps"].as_array().unwrap().len(), 2);
    assert_eq!(over["steps"][0], step);
    assert_eq!(d.get(&format!("/agents/{a}")).1["task_id"], Value::Null);
    d.handle.shutdown();
}

#[test]
fn finished_tasks_are_listed_forgotten_and_not_kept_for_ever() {
    let done = done_reply("ok").text;
    let d = serve("results", &vec![done.as_str(); KEPT_RESULTS + 3]);
    let a = d.agent(10_000_000);
    let first = d.start_task(&a);
    d.wait_for(&a, &first);
    let tasks = format!("/agents/{a}/task");
    let one = json!({"task_id": first, "status": "Done", "steps": 1, "summary": "ok"});
    assert_eq!(d.get(&tasks).1, json!({"tasks": [one]}));
    assert_eq!(d.get("/agents/other/task").1, json!({"tasks": []}));

    let path = format!("{tasks}/{first}");
    let others = d.ask(
        "DELETE",
        &format!("/agents/other/task/{first}"),
        &Value::Null,
    );
    assert_eq!(others.0, 404);
    assert_eq!(d.ask("DELETE", &path, &Value::Null).0, 204);
    assert_eq!(d.get(&path).0, 404);
    assert_eq!(d.ask("DELETE", &path, &Value::Null).0, 404);

    let ids: Vec<_> = (0..KEPT_RESULTS + 2)
        .map(|_| {
            let task = d.start_task(&a);
            d.wait_for(&a, &task);
            task
        })
        .collect();
    // The oldest went when the last one came in.
    assert_eq!(d.get(&format!("{tasks}/{}", ids[0])).0, 404);
    assert_eq!(d.get(&format!("{tasks}/{}", ids[1])).0, 200);
    let left = d.get(&tasks).1["tasks"].as_array().unwrap().len();
    assert_eq!(left, KEPT_RESULTS + 1);
    d.handle.shutdown();
}
