//! The pager's error surface.
//!
//! The variants are fixed by the Task 13 brief because Tasks 14–15 map them
//! onto HTTP status codes and refusal JSON. Two infrastructure failures the
//! pager owns rather than the substrate — an unreadable `.gguf` at
//! registration and an unwritable journal — therefore surface as
//! [`PagerError::Substrate`], the enum's infrastructure catch-all. They are
//! never downgraded to a degraded success: a pager that cannot identify its
//! weights, or cannot record what it did, is broken, not merely degraded.

use bloomery_substrate::SubstrateError;

#[derive(Debug)]
pub enum PagerError {
    UnknownModel(String),
    UnknownAgent(String),
    /// A task is using the agent, and what is said to it now would land in
    /// the middle of that task's conversation.
    AgentBusy {
        agent: String,
        task_id: String,
    },
    /// The agent's context vanished with its engine, and this is the one
    /// request that is told so. The next one starts empty
    /// (`pager::memory_loss`).
    AgentMemoryLost(String),
    /// What is kept of the agent for the next start could not be removed, so
    /// it would have come back. It is still there, as it was.
    NotDeleted {
        agent: String,
        reason: String,
    },
    /// Model has no profile and `allow_unprofiled=false` (the daemon's call
    /// in Task 16 — the pager itself accepts `profile: None`).
    Unprofiled(String),
    /// Model has a profile, and this boot's cumulative drift comparison
    /// settled `Confirmed` against the blessed baseline named here
    /// (design §2). Distinct from `Unprofiled`: something WAS measured,
    /// and what it measured was a reproduced regression.
    DriftBlocked {
        model: String,
        reference: String,
    },
    /// Residency arithmetic, in bytes.
    Refused {
        needed: u64,
        free: u64,
        reclaimable: u64,
        /// The largest window that WOULD place right now, so a refused caller
        /// can re-ask instead of guessing — carried-debt item 7's "third
        /// half" complains that a refusal leaves "no smaller window to fall
        /// back to and no recovery", and this is the recovery.
        ///
        /// Assumes maximum reclamation (every resident this request may
        /// evict); `reclaimable` sits beside it so that assumption is
        /// visible. `Some(0)` means nothing places even then. `None` means no
        /// window is advisable — either VRAM is unmeasured, so the refusal is
        /// residency-count-shaped rather than byte-shaped, or `kv_per_token`
        /// is 0 and no VRAM-bound window exists. Never a confident zero for
        /// a number nobody computed.
        max_placeable_tokens: Option<u32>,
        /// The same advice for a q8_0 KV cache, offered only when this agent
        /// is f16, its model allows q8_0 and the substrate can build it —
        /// `None` otherwise, and `None` exactly when `max_placeable_tokens`
        /// is for the same reasons. A q8_0 token costs 34/64 of an f16 one,
        /// so this is often the larger window: re-asking with
        /// `kv_cache = "q8_0"` and this `window_cap` places.
        max_placeable_tokens_q8_0: Option<u32>,
        /// How long until the pager's own rules could place this same
        /// request, when they can: the equal-priority time-share's quantum
        /// still to run, or a held resident's hold still to lapse (timed
        /// priority). A retry after this long can succeed, though another
        /// request may still take the room first. `None` when nothing the
        /// pager will do by itself frees room: only a smaller window
        /// (`max_placeable_tokens`), or someone else leaving, can then.
        ///
        /// The other half of the advice: `max_placeable_tokens` is what fits
        /// now, this is when the same window fits. kvpress (Dec 25, 2026)
        /// saw every 409 clear on retry within 6 to 35 s while the body
        /// said nothing was reclaimable.
        retry_after_ms: Option<u64>,
    },
    /// The agent asked for a KV element type its model or substrate cannot
    /// give it. The request is at fault, not the daemon.
    KvCacheUnavailable {
        model: String,
        kv_cache: String,
        reason: String,
    },
    PromptTooLarge {
        needed_tokens: u64,
        window_tokens: u32,
    },
    Budget {
        remaining: u64,
        requested: u64,
    },
    Contract(String),
    /// Nobody waits for this reply any more. The unfinished turn is undone.
    Stopped,
    /// The model ended its reply before the first word. The turn is undone.
    NoReply,
    /// The model's chat template refused the request's messages.
    ChatTemplate(String),
    /// The engine cannot use the grammar for the JSON a client asked for.
    Grammar(String),
    Substrate(String),
}

impl std::fmt::Display for PagerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PagerError::UnknownModel(m) => write!(f, "unknown model: {m}"),
            PagerError::UnknownAgent(a) => write!(f, "unknown agent: {a}"),
            PagerError::AgentBusy { agent, task_id } => write!(
                f,
                "agent {agent} is working on {task_id}; wait until that task ends or cancel it"
            ),
            PagerError::AgentMemoryLost(a) => write!(
                f,
                "agent {a}'s memory was lost when its engine stopped; its next request starts empty"
            ),
            PagerError::NotDeleted { agent, reason } => {
                write!(f, "agent {agent} is not deleted: {reason}")
            }
            PagerError::Unprofiled(m) => write!(f, "model {m} has no capability profile"),
            PagerError::DriftBlocked { model, reference } => write!(
                f,
                "model {model} is drift-blocked: cumulative comparison confirmed a regression against baseline {reference}"
            ),
            PagerError::Refused {
                needed,
                free,
                reclaimable,
                max_placeable_tokens,
                max_placeable_tokens_q8_0,
                retry_after_ms,
            } => {
                write!(
                    f,
                    "residency refused: needed {needed} B, free {free} B, reclaimable {reclaimable} B"
                )?;
                // Omitted rather than rendered as "none": a caller reading
                // this line should see advice or nothing, never a word it has
                // to interpret as an absent number.
                if let Some(tokens) = max_placeable_tokens {
                    write!(f, "; largest placeable window {tokens} tokens")?;
                }
                if let Some(tokens) = max_placeable_tokens_q8_0 {
                    write!(f, " ({tokens} with a q8_0 KV cache)")?;
                }
                match retry_after_ms {
                    Some(ms) => write!(f, "; a retry can place it in {ms} ms"),
                    None => Ok(()),
                }
            }
            PagerError::KvCacheUnavailable {
                model,
                kv_cache,
                reason,
            } => write!(f, "model {model} cannot use a {kv_cache} KV cache: {reason}"),
            PagerError::PromptTooLarge {
                needed_tokens,
                window_tokens,
            } => write!(
                f,
                "prompt needs ~{needed_tokens} tokens, window is {window_tokens}"
            ),
            PagerError::Budget {
                remaining,
                requested,
            } => write!(f, "budget exhausted: {remaining} left, {requested} asked"),
            PagerError::Contract(m) => write!(f, "substrate contract violation: {m}"),
            PagerError::Stopped => write!(f, "the reply was stopped; its turn is undone"),
            PagerError::NoReply => write!(
                f,
                "the model ended its reply without a word; the message is not kept"
            ),
            PagerError::ChatTemplate(m) => write!(f, "chat template refused the messages: {m}"),
            PagerError::Grammar(m) => write!(f, "no JSON to this schema: {m}"),
            PagerError::Substrate(m) => write!(f, "substrate error: {m}"),
        }
    }
}

impl std::error::Error for PagerError {}

/// The message inside any [`SubstrateError`], whatever its shape.
///
/// The pager matches on message *content* in exactly one place (the
/// `STATE_SIZE_MISMATCH` marker), so it needs the text without caring which
/// variant carried it.
pub(crate) fn substrate_msg(e: &SubstrateError) -> String {
    match e {
        SubstrateError::ModelLoad(m)
        | SubstrateError::Context(m)
        | SubstrateError::Infer(m)
        | SubstrateError::State(m)
        | SubstrateError::Template(m)
        | SubstrateError::Grammar(m) => m.clone(),
        SubstrateError::Stopped => "stopped".to_string(),
        SubstrateError::NoReply => "no reply".to_string(),
    }
}

pub(crate) fn sub(e: SubstrateError) -> PagerError {
    match e {
        SubstrateError::Template(m) => PagerError::ChatTemplate(m),
        SubstrateError::Grammar(m) => PagerError::Grammar(m),
        SubstrateError::Stopped => PagerError::Stopped,
        SubstrateError::NoReply => PagerError::NoReply,
        other => PagerError::Substrate(substrate_msg(&other)),
    }
}
