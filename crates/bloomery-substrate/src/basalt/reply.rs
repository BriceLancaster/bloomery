//! Reading a reply while Basalt makes it, and ending it early.

use std::io::Read;
use std::time::{Duration, Instant};

use serde::Deserialize;

use super::{
    error_message, http_bytes, http_open, infer_error, no_answer, session_missing, split_http,
    timed_out, BasaltSubstrate, NOT_LISTENING,
};
use crate::{InferOptions, SubstrateError, SESSION_GONE};

/// The answer to an infer: the whole of an unstreamed one, or the last event
/// of a stream, whose text came before it.
#[derive(Debug, Default, Deserialize)]
pub(super) struct InferReply {
    #[serde(default)]
    pub(super) text: String,
    pub(super) prompt_tokens: Option<u32>,
    pub(super) completion_tokens: Option<u32>,
    /// The tokens the turn added to the session, prompt and all.
    pub(super) tokens: Option<Vec<i32>>,
    /// Ended early, with the session as it was before.
    #[serde(default)]
    stopped: bool,
}

/// How long a stop flag may go unseen.
const LOOK_AT_FLAG: Duration = Duration::from_millis(50);

/// How long Basalt may take to end a reply it was asked to stop: at most a
/// chunk of the prompt, and putting the session's state back.
const STOP_WAIT: Duration = Duration::from_secs(60);

impl BasaltSubstrate {
    /// Asks for a reply and reads it as it comes. A set stop flag is passed
    /// on to Basalt, which undoes the turn and says so in its last event.
    /// That event, and not the asking, decides whether the turn counts: the
    /// reply may have been finished first.
    pub(super) fn read_reply(
        &self,
        session_id: &str,
        payload: &serde_json::Value,
        opts: &mut InferOptions<'_>,
    ) -> Result<InferReply, SubstrateError> {
        let path = format!("/v1/native/sessions/{session_id}/infer");
        let payload = payload.to_string();
        let origin = self.origin();
        let json = Some("application/json");
        let mut stream = http_open("POST", &origin, &path, Some(payload.as_bytes()), json)
            .map_err(|e| {
                if e.contains(NOT_LISTENING) {
                    SubstrateError::Infer(format!("{SESSION_GONE}: {e}"))
                } else {
                    SubstrateError::Infer(e)
                }
            })?;
        stream.set_read_timeout(Some(LOOK_AT_FLAG)).ok();

        let mut wait = self.cfg.reply_wait;
        let mut asked_to_stop = false;
        let mut heard = Instant::now();
        let mut raw = Vec::new();
        let mut events: Option<Events> = None;
        let mut buf = [0u8; 16 * 1024];
        loop {
            if !asked_to_stop && opts.is_stopped() {
                asked_to_stop = true;
                wait = wait.min(STOP_WAIT);
                heard = Instant::now();
                // A Basalt without this route finishes the reply.
                let stop = format!("/v1/native/sessions/{session_id}/stop");
                let _ = http_bytes("POST", &origin, &stop, Some(b"{}"), json, STOP_WAIT);
            }
            let n = match stream.read(&mut buf) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if timed_out(&e) && heard.elapsed() < wait => continue,
                Err(e) if timed_out(&e) => return Err(SubstrateError::Infer(no_answer(wait))),
                Err(e) => return Err(SubstrateError::Infer(format!("read response: {e}"))),
            };
            if n == 0 {
                break;
            }
            heard = Instant::now();
            raw.extend_from_slice(&buf[..n]);
            if events.is_none() {
                events = Events::start(&mut raw);
            }
            if let Some(events) = &mut events {
                if let Some(reply) = events.take(&mut raw, opts)? {
                    return finished(reply);
                }
            }
        }
        if events.is_some() {
            return Err(SubstrateError::Infer(
                "Basalt ended the connection in the middle of a reply".to_string(),
            ));
        }
        let (status, body) = split_http(&raw).map_err(SubstrateError::Infer)?;
        let text = String::from_utf8_lossy(&body);
        if status != 200 {
            return Err(refused(status, &text));
        }
        let reply: InferReply = serde_json::from_str(&text)
            .map_err(|e| SubstrateError::Infer(format!("infer JSON: {e}")))?;
        opts.say(&reply.text);
        finished(reply)
    }
}

fn finished(reply: InferReply) -> Result<InferReply, SubstrateError> {
    if reply.stopped {
        Err(SubstrateError::Stopped)
    } else {
        Ok(reply)
    }
}

fn refused(status: u16, text: &str) -> SubstrateError {
    if session_missing(status, text) {
        let why = error_message(text);
        SubstrateError::Infer(format!("{SESSION_GONE}: HTTP {status}: {why}"))
    } else {
        infer_error(status, text)
    }
}

/// A reply that comes as server-sent events.
#[derive(Default)]
struct Events {
    text: String,
}

#[derive(Deserialize)]
struct Event {
    /// A piece of the reply.
    text: Option<String>,
    #[serde(default)]
    done: bool,
    error: Option<EventError>,
}

#[derive(Deserialize)]
struct EventError {
    code: Option<String>,
}

impl Events {
    /// Starts once `raw` holds the whole head of an answer that streams, and
    /// takes the head off it.
    fn start(raw: &mut Vec<u8>) -> Option<Events> {
        let end = raw.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
        let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
        let streams = head.lines().any(|line| {
            line.split_once(':').is_some_and(|(name, value)| {
                name == "content-type" && value.trim().starts_with("text/event-stream")
            })
        });
        streams.then(|| {
            raw.drain(..end);
            Events::default()
        })
    }

    /// Takes the whole lines off `raw` and passes their text on. Returns the
    /// reply once its last event is there.
    fn take(
        &mut self,
        raw: &mut Vec<u8>,
        opts: &mut InferOptions<'_>,
    ) -> Result<Option<InferReply>, SubstrateError> {
        while let Some(end) = raw.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = raw.drain(..=end).collect();
            // The other lines are empty, or comments that show life.
            let Some(data) = line.strip_prefix(b"data: ") else {
                continue;
            };
            let bad = |e| SubstrateError::Infer(format!("infer event JSON: {e}"));
            let event: Event = serde_json::from_slice(data).map_err(bad)?;
            if let Some(error) = event.error {
                // The status the same error has when it comes before the
                // stream: no session, or no engine that could have it.
                let status = match error.code.as_deref() {
                    Some("session_not_found") => 404,
                    Some("engine_unavailable") => 503,
                    _ => 500,
                };
                return Err(refused(status, String::from_utf8_lossy(data).trim()));
            }
            if event.done {
                let mut reply: InferReply = serde_json::from_slice(data).map_err(bad)?;
                reply.text = std::mem::take(&mut self.text);
                return Ok(Some(reply));
            }
            if let Some(text) = event.text {
                self.text.push_str(&text);
                opts.say(&text);
            }
        }
        Ok(None)
    }
}
