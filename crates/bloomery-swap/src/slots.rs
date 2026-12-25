//! Keeping llama-server's conversation slots across a swap.
//!
//! A swap stops llama.cpp outright, so every passthrough conversation's KV
//! cache is gone when it comes back, and the next turn of each one pays a
//! full prefill. llama-server can write a slot's cache to disk and read it
//! back (`POST /slots/{id}?action=save|restore`, which needs the server
//! started with `--slot-save-path`), so the swap saves every slot just
//! before it stops the server and restores them once the restarted server
//! reports healthy.
//!
//! Off unless `[llama] save_slots = true`. Every failure here is reported
//! and never stops the swap: without it the slots are lost anyway, which is
//! exactly the behaviour before this existed.

use crate::error::SwapError;
use crate::http;
use std::time::{Duration, Instant};

/// One slot written to llama-server's slot-save directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedSlot {
    pub id: u32,
    /// File name inside the server's `--slot-save-path` directory.
    pub filename: String,
    /// Tokens llama-server said it saved.
    pub n_saved: u64,
}

/// The file a slot is saved to. One fixed name per slot id, so the next
/// swap overwrites the last one's files instead of piling them up.
pub fn slot_filename(id: u32) -> String {
    format!("bloomery-swap-slot-{id}.bin")
}

/// Slot ids in a `GET /slots` body (a JSON array of objects with `id`).
pub fn parse_slot_ids(body: &str) -> Result<Vec<u32>, SwapError> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| SwapError::Host(format!("GET /slots: not JSON: {e}")))?;
    let slots = value
        .as_array()
        .ok_or_else(|| SwapError::Host("GET /slots: expected a JSON array".into()))?;
    slots
        .iter()
        .map(|slot| {
            slot.get("id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| SwapError::Host("GET /slots: a slot has no numeric id".into()))
        })
        .collect()
}

/// A numeric field of a slot action's JSON reply.
fn reply_count(body: &str, field: &str, what: &str) -> Result<u64, SwapError> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| SwapError::Host(format!("{what}: not JSON: {e}")))?;
    value
        .get(field)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| SwapError::Host(format!("{what}: reply has no {field}")))
}

/// `POST` a slot action and return its body, or a named error with the
/// server's own message when it refuses (e.g. no `--slot-save-path`).
fn slot_action(
    host: &str,
    port: u16,
    id: u32,
    action: &str,
    filename: &str,
    timeout: Duration,
) -> Result<String, SwapError> {
    let body = serde_json::json!({ "filename": filename }).to_string();
    let path = format!("/slots/{id}?action={action}");
    let resp = http::request(host, port, "POST", &path, Some(&body), timeout)?;
    if resp.status != 200 {
        return Err(SwapError::Host(format!(
            "slot {id} {action} refused ({}): {}",
            resp.status,
            resp.body.trim()
        )));
    }
    Ok(resp.body)
}

/// Saves every slot the server lists. Slots holding nothing (`n_saved` 0)
/// are left out, since there is nothing to restore.
pub fn save_slots(host: &str, port: u16, timeout: Duration) -> Result<Vec<SavedSlot>, SwapError> {
    let resp = http::request(host, port, "GET", "/slots", None, timeout)?;
    if resp.status != 200 {
        return Err(SwapError::Host(format!(
            "GET /slots refused ({}): {}",
            resp.status,
            resp.body.trim()
        )));
    }
    let mut saved = Vec::new();
    for id in parse_slot_ids(&resp.body)? {
        let filename = slot_filename(id);
        let body = slot_action(host, port, id, "save", &filename, timeout)?;
        let n_saved = reply_count(&body, "n_saved", "slot save")?;
        if n_saved > 0 {
            saved.push(SavedSlot {
                id,
                filename,
                n_saved,
            });
        }
    }
    Ok(saved)
}

/// Waits until `GET /health` answers 200. llama-server listens before its
/// model is loaded and answers 503 until then, and a restore before that
/// has nowhere to go.
pub fn wait_healthy(
    host: &str,
    port: u16,
    wait: Duration,
    poll: Duration,
) -> Result<(), SwapError> {
    let deadline = Instant::now() + wait;
    loop {
        if let Ok(resp) = http::request(
            host,
            port,
            "GET",
            "/health",
            None,
            poll.max(Duration::from_millis(200)),
        ) {
            if resp.status == 200 {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(SwapError::Host(format!(
                "llama-server did not report healthy within {} s",
                wait.as_secs()
            )));
        }
        std::thread::sleep(poll);
    }
}

/// Restores each saved slot; returns how many came back. The first failure
/// stops the rest and is returned with the count so far in its message.
pub fn restore_slots(
    host: &str,
    port: u16,
    saved: &[SavedSlot],
    timeout: Duration,
) -> Result<usize, SwapError> {
    let mut restored = 0;
    for slot in saved {
        let body =
            slot_action(host, port, slot.id, "restore", &slot.filename, timeout).map_err(|e| {
                SwapError::Host(format!("{e} (restored {restored} of {})", saved.len()))
            })?;
        reply_count(&body, "n_restored", "slot restore")?;
        restored += 1;
    }
    Ok(restored)
}
