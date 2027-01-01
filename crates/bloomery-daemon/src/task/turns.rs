//! How a running task gets the pager for its model turns.
//!
//! The codec probe measures a model with the pager in hand from the first
//! step to the last ([`Held`]), so that nothing can come between. A task
//! that a client asked for must not keep every chat and every GPU swap
//! waiting while it reads files and runs commands, so it takes the pager for
//! one turn at a time ([`Shared`]).
//!
//! Letting go has a price: when the next turn comes, a swap may have the
//! card, or another agent the room. Both are waited out, because the task
//! did nothing wrong and its work so far is worth keeping.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_substrate::contract::VerifiedReply;
use bloomery_substrate::{ChatTurn, InferOptions, StopFlag, Substrate};

use crate::chat_prompt::{chat_prompt, Template};
use crate::pager::{Pager, PagerError};
use crate::queue::TurnQueue;
use crate::swap_gate::{lock_when_clear_or, LockFault, Patience};
use crate::task::registry::panic_message;
use crate::task::thinking;
use crate::task::TaskStepRecord;

/// How long a task stays away from the lock before its next turn, for code
/// that locks the pager without a word to [`crate::queue`]. A `Mutex` goes to
/// whoever asks first: a thread that asked again 20 µs after letting go got it
/// before one that had been waiting in 194 of 200 tries, and between two
/// re-asks a task has little more to do than that.
const LET_OTHERS_IN: Duration = Duration::from_millis(5);

/// How long one turn waits for room on the card, as long as a request waits
/// for a GPU swap by default.
const ROOM_WAIT: Duration = Duration::from_secs(900);

/// How often a task looks again when the pager cannot say when there will be
/// room.
const LOOK_AGAIN: Duration = Duration::from_secs(5);

/// How soon a pause notices that the task was cancelled.
const NOTICE: Duration = Duration::from_millis(50);

/// Why there was no reply.
#[derive(Debug)]
pub(crate) enum TurnError {
    Pager(PagerError),
    /// The pager could not be had, or it panicked under this turn.
    Broken(String),
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TurnError::Pager(e) => e.fmt(f),
            TurnError::Broken(why) => f.write_str(why),
        }
    }
}

/// What one turn asks the model.
#[derive(Clone, Copy)]
pub(crate) enum Ask<'a> {
    /// A text, added to what the agent holds.
    Text(&'a str),
    /// The task's whole conversation so far: what the system says, the goal,
    /// then a reply and its result for each turn already taken.
    Chat {
        turns: &'a [ChatTurn<'a>],
        /// Whether the model thinks before it replies.
        thinks: bool,
    },
}

/// A turn that opens its task's conversation has these messages and no more.
const OPENING: usize = 2;

/// One turn of a conversation, in the chat format of the agent's model. With
/// `thinks` it thinks first ([`thinking`]), and what comes back is the reply
/// alone.
fn infer_chat<S: Substrate>(
    pager: &mut Pager<S>,
    agent_id: &str,
    turns: &[ChatTurn<'_>],
    thinks: bool,
    max_tokens: u32,
    stop: Option<&str>,
    stop_flag: &StopFlag,
) -> TurnResult {
    let unusable = |why: &str| {
        let version = if thinks { "v7" } else { "v6" };
        Err(TurnError::Broken(format!(
            "envelope {version} cannot be used: {why}"
        )))
    };
    if !pager.can_replace() {
        return unusable("this engine adds to a conversation and never replaces it");
    }
    let (template, mut prompt) =
        chat_prompt(pager, agent_id, turns, thinks).map_err(TurnError::Pager)?;
    if matches!(template, Template::Fallback) {
        return unusable("this model's chat format is not known");
    }
    let mut goes_on = turns.len() > OPENING;
    if thinks {
        let Some(close) = thinking::close_for(&prompt.text) else {
            return unusable("this model's chat format opens no <think> block");
        };
        let mut opts = InferOptions::new(thinking::MOST_TOKENS)
            .with_stop(Some(thinking::THINK_END))
            .with_stop_flag(stop_flag);
        opts.after_reply = prompt.after_reply.as_deref();
        opts.sampling = pager.samples().then_some(&thinking::SAMPLING);
        let thought = pager
            .infer_task_chat(agent_id, &prompt.text, &turns[0], goes_on, opts)
            .map_err(TurnError::Pager)?;
        let vocab = pager
            .chat_control_tokens(agent_id)
            .map_err(TurnError::Pager)?;
        let closed = thinking::closed(&thought, close, &vocab);
        prompt.text.push_str(&closed);
        if let Some(after_reply) = &mut prompt.after_reply {
            after_reply.push_str(&closed);
        }
        // An engine may hold a little more than it gave out, so the thinking
        // is read back rather than added to.
        goes_on = true;
    }
    let mut opts = InferOptions::new(max_tokens)
        .with_stop(stop)
        .with_stop_flag(stop_flag);
    opts.after_reply = prompt.after_reply.as_deref();
    pager
        .infer_task_chat(agent_id, &prompt.text, &turns[0], goes_on, opts)
        .map_err(TurnError::Pager)
}

/// Where a task's model turns come from.
pub(crate) trait Turns {
    fn infer(
        &mut self,
        agent_id: &str,
        ask: Ask<'_>,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> Result<VerifiedReply, TurnError>;

    /// Set once the task was cancelled.
    fn cancelled(&self) -> &StopFlag;

    /// Told of each step as soon as it is over.
    fn recorded(&mut self, _step: &TaskStepRecord) {}
}

/// A pager that its caller holds for the whole task.
pub(crate) struct Held<'a, S: Substrate> {
    pager: &'a mut Pager<S>,
    never: StopFlag,
}

impl<'a, S: Substrate> Held<'a, S> {
    pub(crate) fn new(pager: &'a mut Pager<S>) -> Self {
        Held {
            pager,
            never: StopFlag::new(),
        }
    }
}

impl<S: Substrate> Turns for Held<'_, S> {
    fn infer(
        &mut self,
        agent_id: &str,
        ask: Ask<'_>,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> Result<VerifiedReply, TurnError> {
        match ask {
            Ask::Text(prompt) => self
                .pager
                .infer(agent_id, prompt, max_tokens, stop)
                .map_err(TurnError::Pager),
            Ask::Chat { turns, thinks } => infer_chat(
                self.pager,
                agent_id,
                turns,
                thinks,
                max_tokens,
                stop,
                &self.never,
            ),
        }
    }

    fn cancelled(&self) -> &StopFlag {
        &self.never
    }
}

/// The daemon's pager, locked for one turn at a time. The agent has to be
/// kept for the task (`Pager::put_on_task`).
pub(crate) struct Shared<'a, S: Substrate> {
    pager: &'a Mutex<Pager<S>>,
    cancelled: &'a StopFlag,
    /// Whether the agent has been on the card for this task. From then on,
    /// room that is gone was taken from it, and is waited for.
    was_placed: bool,
    /// Told of each step ([`Turns::recorded`]).
    on_step: &'a mut dyn FnMut(&TaskStepRecord),
    /// The line for the model and the agent's priority in it, once known.
    line: Option<(Arc<TurnQueue>, u8)>,
}

impl<'a, S: Substrate> Shared<'a, S> {
    pub(crate) fn new(
        pager: &'a Mutex<Pager<S>>,
        cancelled: &'a StopFlag,
        on_step: &'a mut dyn FnMut(&TaskStepRecord),
    ) -> Self {
        Shared {
            pager,
            cancelled,
            was_placed: false,
            on_step,
            line: None,
        }
    }

    /// One turn under the lock. A panic is caught while the guard is still
    /// alive, so that the guard is dropped in the ordinary way: an unwind
    /// through it would poison the pager for every request to come.
    fn once(
        &self,
        agent_id: &str,
        ask: Ask<'_>,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> TurnResult {
        let patience = Patience {
            unwanted: self.cancelled.clone(),
            until: None,
        };
        let mut pager = lock_when_clear_or(self.pager, &patience).map_err(|fault| match fault {
            LockFault::GaveUp => TurnError::Pager(PagerError::Stopped),
            fault => TurnError::Broken(fault.reason()),
        })?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match ask {
            Ask::Text(prompt) => {
                let opts = InferOptions::new(max_tokens)
                    .with_stop(stop)
                    .with_stop_flag(self.cancelled);
                pager
                    .infer_on_task(agent_id, prompt, opts)
                    .map_err(TurnError::Pager)
            }
            Ask::Chat { turns, thinks } => infer_chat(
                &mut pager,
                agent_id,
                turns,
                thinks,
                max_tokens,
                stop,
                self.cancelled,
            ),
        }))
        .map_err(|payload| TurnError::Broken(panic_message(payload.as_ref())))?
    }

    fn pause(&self, how_long: Duration) {
        let until = Instant::now() + how_long;
        while !self.cancelled.is_stopped() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(NOTICE));
        }
    }
}

type TurnResult = Result<VerifiedReply, TurnError>;

impl<S: Substrate> Turns for Shared<'_, S> {
    fn infer(
        &mut self,
        agent_id: &str,
        ask: Ask<'_>,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> TurnResult {
        self.pause(LET_OTHERS_IN);
        let started = Instant::now();
        let (queue, priority) = match &self.line {
            Some(line) => line.clone(),
            None => {
                let Ok(pager) = self.pager.lock() else {
                    return Err(TurnError::Broken(LockFault::Poisoned.reason()));
                };
                let priority = pager.agent_priority(agent_id).unwrap_or(0);
                self.line.insert((pager.queue(), priority)).clone()
            }
        };
        loop {
            if self.cancelled.is_stopped() {
                return Err(TurnError::Pager(PagerError::Stopped));
            }
            let result = match queue.wait_for_step(priority, self.cancelled) {
                Some(_turn) => self.once(agent_id, ask, max_tokens, stop),
                None => return Err(TurnError::Pager(PagerError::Stopped)),
            };
            let wait = match &result {
                Ok(_) => {
                    self.was_placed = true;
                    return result;
                }
                Err(TurnError::Pager(PagerError::Refused { retry_after_ms, .. })) => {
                    match retry_after_ms {
                        Some(ms) => Duration::from_millis(*ms),
                        None if self.was_placed => LOOK_AGAIN,
                        None => return result,
                    }
                }
                Err(_) => return result,
            };
            if started.elapsed() + wait > ROOM_WAIT {
                return result;
            }
            self.pause(wait);
        }
    }

    fn cancelled(&self) -> &StopFlag {
        self.cancelled
    }

    fn recorded(&mut self, step: &TaskStepRecord) {
        (self.on_step)(step);
    }
}
