//! Looking after agents over HTTP:
//!
//! | route | answer |
//! |-------|--------|
//! | `GET /agents` | `200 {"agents": [...]}`, the rows of `/status` |
//! | `GET /agents/{id}` | `200` with one of them, or `404` |
//! | `POST /agents/{id}/budget` `{"add_tokens"}` | `200` with the new budget |
//! | `POST /agents/clear` `{"unused_secs", "dry_run"?}` | `200` with what went |
//!
//! The first two do not wait for a running reply, as `/status` does not.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use bloomery_substrate::Substrate;

use crate::api_native::{
    bad_request, bad_request_message, lock_pager, lock_pager_for_gpu, map_error, status, ApiResult,
};
use crate::http::client::Client;
use crate::pager::{Pager, StatusBoard, UnusedAgent};
use crate::queue::{Turn, Using};
use crate::task::TaskRegistry;

/// `None` for a path that is not one of these routes.
pub(crate) fn dispatch<S: Substrate + Send + 'static>(
    pager: &Mutex<Pager<S>>,
    board: Option<&StatusBoard>,
    registry: &Arc<TaskRegistry>,
    method: &str,
    segments: &[String],
    body: &str,
    client: &Client,
) -> Option<ApiResult> {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    match (method, parts.as_slice()) {
        ("GET", ["agents"]) => Some(list(pager, board)),
        ("GET", ["agents", id]) => Some(one(pager, board, id)),
        ("POST", ["agents", "clear"]) => Some(clear(pager, registry, body, client)),
        ("POST", ["agents", id, "budget"]) => Some(top_up(pager, id, body)),
        _ => None,
    }
}

/// The agents as `/status` has them, with what it says about their age.
fn list<S: Substrate>(pager: &Mutex<Pager<S>>, board: Option<&StatusBoard>) -> ApiResult {
    let (code, Some(mut status)) = status(pager, board, None) else {
        unreachable!("/status always has a body");
    };
    if code != 200 {
        return (code, Some(status));
    }
    let mut answer = json!({});
    for key in ["agents", "stale", "snapshot_age_ms", "busy_with"] {
        if let Some(value) = status.get_mut(key) {
            answer[key] = value.take();
        }
    }
    (200, Some(answer))
}

fn one<S: Substrate>(pager: &Mutex<Pager<S>>, board: Option<&StatusBoard>, id: &str) -> ApiResult {
    let (code, Some(mut answer)) = list(pager, board) else {
        unreachable!("the list always has a body");
    };
    if code != 200 {
        return (code, Some(answer));
    }
    let rows = answer["agents"].as_array_mut();
    match rows.and_then(|rows| rows.iter_mut().find(|row| row["id"] == id)) {
        Some(row) => (200, Some(row.take())),
        None => (404, Some(json!({"error": "unknown_agent", "agent": id}))),
    }
}

#[derive(serde::Deserialize)]
struct TopUpReq {
    add_tokens: u64,
}

fn top_up<S: Substrate>(pager: &Mutex<Pager<S>>, id: &str, body: &str) -> ApiResult {
    let req: TopUpReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => return bad_request(e),
    };
    if req.add_tokens == 0 {
        return bad_request_message("add_tokens is 0".to_string());
    }
    let mut p = match lock_pager(pager) {
        Ok(p) => p,
        Err(poisoned) => return poisoned,
    };
    match p.top_up_budget(id, req.add_tokens) {
        Ok(budget) => (
            200,
            Some(json!({
                "budget_granted": budget.granted(),
                "budget_spent": budget.spent(),
                "remaining": budget.remaining(),
            })),
        ),
        Err(e) => map_error(&e),
    }
}

#[derive(serde::Deserialize)]
struct ClearReq {
    /// No default: whoever deletes says how old is old.
    unused_secs: u64,
    /// Only says which agents would go.
    #[serde(default)]
    dry_run: bool,
}

fn clear<S: Substrate>(
    pager: &Mutex<Pager<S>>,
    registry: &TaskRegistry,
    body: &str,
    client: &Client,
) -> ApiResult {
    let req: ClearReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => return bad_request(e),
    };
    // Which ones go is decided under the lock they go under, so nobody can
    // start using one in between.
    let locked = if req.dry_run {
        lock_pager(pager).map(|p| Using::new(p, Turn::unlimited()))
    } else {
        lock_pager_for_gpu(pager, client)
    };
    let mut p = match locked {
        Ok(p) => p,
        Err(fault) => return fault,
    };
    let mut unused = p.unused_agents(req.unused_secs);
    // A task that waits behind another has not taken its agent yet.
    unused.retain(|agent| !registry.is_needed(&agent.id));
    let mut cleared: Vec<UnusedAgent> = Vec::new();
    let mut failed: Vec<Value> = Vec::new();
    for agent in unused {
        let why = format!("cleared by request, unused for {} s", agent.unused_secs);
        let removed = if req.dry_run {
            Ok(())
        } else {
            p.remove_agent(&agent.id, &why)
        };
        match removed {
            Ok(()) => cleared.push(agent),
            Err(e) => failed.push(json!({"id": agent.id, "message": e.to_string()})),
        }
    }
    if !req.dry_run {
        // Else `/status` lists them for as long as the lock is busy.
        p.publish_status(None);
    }
    (
        200,
        Some(json!({"cleared": cleared, "failed": failed, "dry_run": req.dry_run})),
    )
}
