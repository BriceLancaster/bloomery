//! The tokens each session holds, kept on this side.
//!
//! A session dies with its engine, and what it had read with it. Its tokens
//! are small, about half a megabyte for the largest window, and reading them
//! again gives the same session back: slower than loading an image, but
//! without one. Basalt names the tokens every reply added (`return_tokens`)
//! and takes a list for a session to hold (`POST .../tokens`).
//!
//! A list that does not match its session would bring back a conversation
//! that never took place, so one that may not match is dropped.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::reply::InferReply;
use super::{error_message, http_bytes, state_fault, BasaltSubstrate, NOT_LISTENING};
use crate::{CtxHandle, SubstrateError, SESSION_GONE};

/// How long the session list may take: it waits for a reply that runs.
const LIST_WAIT: Duration = Duration::from_secs(10);

#[derive(Deserialize)]
struct SessionList {
    sessions: Vec<ListedSession>,
}

#[derive(Deserialize)]
struct ListedSession {
    session_id: String,
    tokens: usize,
}

impl BasaltSubstrate {
    /// Whether this Basalt says which tokens a reply added, and takes them
    /// back. An older one ignores the question instead of refusing it.
    pub(super) fn tells_tokens(&self) -> bool {
        let geometry = self.geometry.as_ref();
        geometry.is_some_and(|geo| geo.infer.iter().any(|what| what == "tokens"))
    }

    /// Adds what a reply added to `c`'s list, and passes the reply on.
    pub(super) fn log_turn(
        &mut self,
        c: CtxHandle,
        reply: Result<InferReply, SubstrateError>,
    ) -> Result<InferReply, SubstrateError> {
        let slot = self.ctxs.get_mut(&c);
        let Some(mut known) = slot.and_then(|slot| slot.tokens.take()) else {
            return reply;
        };
        let fits = match &reply {
            Ok(reply) => {
                known.extend_from_slice(reply.tokens.as_deref().unwrap_or_default());
                reply.tokens.is_some()
            }
            Err(e) => self.is_as_before(c, known.len(), e),
        };
        if let Some(slot) = self.ctxs.get_mut(&c).filter(|_| fits) {
            slot.tokens = Some(known);
        }
        reply
    }

    /// Whether `c`'s session still holds just the `known` tokens it held
    /// before a reply that failed. Basalt undoes such a reply, so it does,
    /// unless the reply was finished and only its last words were lost.
    fn is_as_before(&self, c: CtxHandle, known: usize, failure: &SubstrateError) -> bool {
        match failure {
            SubstrateError::Stopped => return true,
            // Basalt said so itself, or is gone and the list is all there is.
            SubstrateError::Infer(e) if e.contains("HTTP ") || e.contains(SESSION_GONE) => {
                return true
            }
            _ => {}
        }
        let Some(slot) = self.ctxs.get(&c) else {
            return false;
        };
        let held = self.session_tokens(&slot.session_id);
        held.is_ok_and(|held| held.is_none_or(|held| held == known))
    }

    /// How many tokens Basalt says `session_id` holds, `None` when it has no
    /// such session or no engine.
    fn session_tokens(&self, session_id: &str) -> Result<Option<usize>, String> {
        let path = "/v1/native/sessions";
        let (status, text) = match http_bytes("GET", &self.origin(), path, None, None, LIST_WAIT) {
            Err(e) if e.contains(NOT_LISTENING) => return Ok(None),
            answer => answer?,
        };
        let text = String::from_utf8_lossy(&text);
        match status {
            200 => {}
            503 => return Ok(None),
            _ => return Err(format!("HTTP {status}: {}", error_message(&text))),
        }
        let list: SessionList = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut sessions = list.sessions.into_iter();
        Ok(sessions
            .find(|s| s.session_id == session_id)
            .map(|s| s.tokens))
    }

    /// Takes `tokens` as the list of the image that was just loaded into `c`.
    /// Both were saved together. Asking Basalt for their number would mean
    /// waiting for whichever chat it answers by now.
    pub(super) fn adopt(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<(), SubstrateError> {
        let tells = self.tells_tokens();
        let slot = self
            .ctxs
            .get_mut(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        slot.tokens = tells.then(|| tokens.to_vec());
        Ok(())
    }

    /// Leaves `c`'s session its first `keep` tokens. Without a list of them
    /// it stays as it is, and the prompt is added to its end.
    pub(super) fn take_back(&mut self, c: CtxHandle, keep: usize) -> Result<(), SubstrateError> {
        let held = self.ctx(c)?.tokens.as_deref().unwrap_or_default();
        if let Some(kept) = held.get(..keep).filter(|_| keep < held.len()) {
            let kept = kept.to_vec();
            self.give_tokens(c, &kept)?;
        }
        Ok(())
    }

    /// Makes `tokens` what `c`'s session holds. Basalt reads them with the
    /// next reply. `false` from one that cannot.
    pub(super) fn give_tokens(
        &mut self,
        c: CtxHandle,
        tokens: &[i32],
    ) -> Result<bool, SubstrateError> {
        if !self.tells_tokens() {
            return Ok(false);
        }
        let body = json!({ "tokens": tokens }).to_string();
        let (status, answer) = self
            .session_call(
                "POST",
                &self.ctx(c)?.session_id,
                "/tokens",
                Some(body.as_bytes()),
                Some("application/json"),
            )
            .map_err(state_fault)?;
        if status != 200 && status != 204 {
            let text = String::from_utf8_lossy(&answer);
            return Err(SubstrateError::State(format!(
                "HTTP {status}: {}",
                error_message(&text)
            )));
        }
        if let Some(slot) = self.ctxs.get_mut(&c) {
            slot.tokens = Some(tokens.to_vec());
        }
        Ok(true)
    }
}
