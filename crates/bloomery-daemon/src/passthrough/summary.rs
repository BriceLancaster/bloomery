//! The one journal row a forwarded chat leaves.
//!
//! The pager never sees these chats, so its journal has nothing about them.
//! The row says that the chat happened, how it ended and what it cost, and
//! holds none of its text.

use std::path::Path;
use std::time::Instant;

use bloomery_core::journal::{Event, Journal};

/// How much of the reply's end is kept to find its token counts in. The
/// counts are its last or next to last event.
const TAIL_BYTES: usize = 4096;

pub(super) struct ChatSummary {
    model: String,
    started: Instant,
    head: Vec<u8>,
    tail: Vec<u8>,
}

impl ChatSummary {
    pub(super) fn new(model: String) -> Self {
        ChatSummary {
            model,
            started: Instant::now(),
            head: Vec::new(),
            tail: Vec::new(),
        }
    }

    /// Takes in the next bytes of the engine's answer, headers included.
    pub(super) fn see(&mut self, bytes: &[u8]) {
        // `HTTP/1.1 200`, which no engine sends in more than a few pieces.
        let missing = 12usize.saturating_sub(self.head.len());
        self.head
            .extend_from_slice(&bytes[..missing.min(bytes.len())]);
        self.tail.extend_from_slice(bytes);
        let over = self.tail.len().saturating_sub(TAIL_BYTES);
        self.tail.drain(..over);
    }

    fn event(self, error: Option<String>) -> Event {
        let status = std::str::from_utf8(&self.head)
            .ok()
            .and_then(|line| line.get(9..12)?.parse().ok());
        let tail = String::from_utf8_lossy(&self.tail);
        let usage = tail.rfind("\"usage\"").map(|at| &tail[at..]);
        let count = |key| usage.and_then(|usage| number_after(usage, key));
        Event::ChatForwarded {
            status,
            prompt_tokens: count("\"prompt_tokens\""),
            completion_tokens: count("\"completion_tokens\""),
            duration_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            model: self.model,
            error,
        }
    }

    /// Writes the row to `journal`, a file of its own: the pager writes to
    /// the boot journal without knowing of a second writer. A row that
    /// cannot be written costs the chat nothing.
    pub(super) fn write(self, journal: &Path, error: Option<String>) {
        let event = self.event(error);
        if let Err(e) = Journal::open(journal).and_then(|mut j| j.append(&event)) {
            eprintln!(
                "bloomery-daemon: could not journal a forwarded chat in {}: {e}",
                journal.display()
            );
        }
    }
}

/// The number that follows `key` and its colon.
fn number_after(text: &str, key: &str) -> Option<u32> {
    let rest = &text[text.find(key)? + key.len()..];
    let digits = rest.trim_start().strip_prefix(':')?.trim_start();
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    digits[..end].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event_of(pieces: &[&str], error: Option<String>) -> serde_json::Value {
        let mut summary = ChatSummary::new("m".into());
        for piece in pieces {
            summary.see(piece.as_bytes());
        }
        let mut row = serde_json::to_value(summary.event(error)).unwrap();
        row.as_object_mut().unwrap().remove("duration_ms");
        row
    }

    #[test]
    fn a_reply_leaves_its_counts_and_none_of_its_text() {
        let long = "secret ".repeat(2_000);
        let row = event_of(
            &[
                "HTTP/1.",
                "1 200 OK\r\n\r\n",
                &long,
                "data: {\"choices\":[],\"usage\": {\"prompt_tokens\": 4210,",
                "\"completion_tokens\":17,\"total_tokens\":4227}}\n\ndata: [DONE]\n\n",
            ],
            None,
        );
        assert_eq!(
            row,
            serde_json::json!({
                "event": "ChatForwarded", "model": "m", "status": 200,
                "prompt_tokens": 4210, "completion_tokens": 17, "error": null,
            })
        );
    }

    #[test]
    fn what_the_engine_did_not_say_stays_unknown() {
        let row = event_of(&["HTTP/1.1 503 X\r\n\r\n{\"usage\":null}"], None);
        assert_eq!(row["status"], 503);
        assert_eq!(row["prompt_tokens"], serde_json::Value::Null);

        let row = event_of(&[], Some("Basalt is not reachable".into()));
        assert_eq!(row["status"], serde_json::Value::Null);
        assert_eq!(row["error"], "Basalt is not reachable");
    }
}
