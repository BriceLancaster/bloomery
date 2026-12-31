//! Where a turn starts reading: at the end of what the context holds, or, for
//! a prompt that is a whole conversation, at the first token that differs.
//!
//! A chat request carries its whole conversation, and all of it but the last
//! turn was in the last request too. The last reply is written a little
//! differently each time (a template leaves the skipped thinking out of an
//! older reply), so going on means to take the end of the cache back first.
//!
//! Attention cells can be dropped from any position on. A model with a
//! running state (the hybrid ones) keeps only its newest, so one is set aside
//! shortly before the end of each such prompt, where the next one still
//! agrees. llama.cpp's own server does the same.

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::LlamaStateSeqFlags;

use super::{tokenize, LlamaSubstrate, SEQ_ID};
use crate::{CtxHandle, InferOptions, SubstrateError, WINDOW_EXCEEDED};

/// How far before the end of a prompt the running state is set aside. What
/// opens a reply is shorter in every known format, thinking skipped or not.
const CHECKPOINT_BEFORE_END: usize = 16;

/// What a turn has to read, and how much of its prompt that is.
pub(super) struct Start {
    /// Never empty: the last one is what the reply is sampled from.
    pub(super) tokens: Vec<LlamaToken>,
    /// The whole prompt, with what the context held already.
    pub(super) prompt_tokens: u32,
    /// Set the running state aside after this many of `tokens`. 0 is before
    /// the first of them.
    pub(super) checkpoint_at: Option<usize>,
}

/// The running state of a context that holds `held` tokens.
pub(super) struct Checkpoint {
    held: usize,
    state: Vec<u8>,
}

impl Checkpoint {
    /// `None` when llama.cpp does not give it: then the next turn reads more.
    pub(super) fn take(ctx: &LlamaContext<'_>, held: i32) -> Option<Checkpoint> {
        let flags = LlamaStateSeqFlags::PARTIAL_ONLY;
        let size = ctx.state_seq_get_size_ext(SEQ_ID, flags);
        if size == 0 {
            return None;
        }
        let mut state = vec![0u8; size];
        // SAFETY: `state` has the `size > 0` bytes that llama.cpp just said
        // it writes for this sequence and these flags.
        let written = unsafe { ctx.state_seq_get_data_ext(state.as_mut_ptr(), SEQ_ID, flags) };
        (written == size).then_some(Checkpoint {
            held: usize::try_from(held).ok()?,
            state,
        })
    }

    fn put_back(&self, ctx: &mut LlamaContext<'_>) -> bool {
        // SAFETY: the wrapper passes the length of `state` on, and llama.cpp
        // reads no further.
        unsafe { ctx.state_seq_set_data_ext(&self.state, SEQ_ID, LlamaStateSeqFlags::PARTIAL_ONLY) }
    }
}

/// How many tokens both lists begin with.
pub(super) fn common(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl LlamaSubstrate {
    /// Makes `c` ready for a turn and says what is left to read. A refusal
    /// leaves it as it was.
    pub(super) fn start_turn(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        opts: &InferOptions<'_>,
    ) -> Result<Start, SubstrateError> {
        // Without a log nobody can say what the prompt repeats.
        let held = self.ctx_tokens.get(&c).map(Vec::len);
        let replaces = opts
            .replaces_from
            .zip(held)
            .map(|(from, held)| from.min(held));
        if replaces != Some(0) {
            self.read_again(c)?;
        }
        let log = self.ctx_tokens.get(&c);
        let before = replaces.map_or(log.map(Vec::as_slice), |from| log.map(|l| &l[..from]));
        let last = before.map(|before| before.last().copied());
        let same = log.map(|log| &log[replaces.unwrap_or(log.len())..]);
        let same = same.unwrap_or_default().to_vec();

        let arena = self.ctx_arena(c)?;
        let (tokens, at, window, runs) = arena.with_dependent_mut(|model, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            // Authoritative rather than remembered: what is in the cache
            // decides where a prompt that adds to it goes, and whether a BOS
            // is due. A context restored from an image reports its restored
            // length here.
            let at = replaces.unwrap_or_else(|| {
                usize::try_from(ctx.kv_cache_seq_pos_max(SEQ_ID) + 1).unwrap_or(0)
            });
            let is_open = match last {
                Some(last) => last.is_some_and(|t| !model.vocab().is_eog(t)),
                // Nobody can say how it ended, and a reply is never fed its
                // end.
                None => at > 0,
            };
            let prompt = opts.after_reply.filter(|_| is_open).unwrap_or(prompt);
            let tokens = tokenize(model, prompt, at == 0);
            Ok::<_, SubstrateError>((tokens, at, ctx.n_ctx(), has_running_state(model)))
        })?;
        if tokens.is_empty() {
            return Err(SubstrateError::Infer(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        let prompt_tokens = u32::try_from(tokens.len()).map_err(|_| {
            SubstrateError::Infer(format!("prompt of {} tokens is absurd", tokens.len()))
        })?;

        // Law 2: refuse, never truncate. The kernel gates on an estimate;
        // this is the backstop that knows the real tokenization and the real
        // window. Read the window back rather than trusting what was
        // requested: llama.cpp pads it (a request for 64 came back as 256 on
        // this box).
        //
        // The message carries `WINDOW_EXCEEDED` so the refusal survives the
        // trip across the trait boundary *as a refusal*: see that const.
        let max_tokens = opts.max_tokens;
        let needed = u64::try_from(at).unwrap_or(u64::MAX)
            + u64::from(prompt_tokens)
            + u64::from(max_tokens);
        if needed > u64::from(window) {
            return Err(SubstrateError::Infer(format!(
                "refusing: {at} cached + {prompt_tokens} prompt + {max_tokens} requested = \
                 {needed} tokens {WINDOW_EXCEEDED} of {window} tokens"
            )));
        }

        let mut start = Start {
            tokens,
            prompt_tokens,
            checkpoint_at: None,
        };
        if replaces.is_some() {
            if opts.is_stopped() {
                return Err(SubstrateError::Stopped);
            }
            // The last token is read in any case, for its logits.
            let shared = common(&same, &start.tokens).min(start.tokens.len() - 1);
            let keep = at + shared;
            let is_there = held == Some(keep) && !self.unread.contains(&c);
            let reached = if is_there {
                keep
            } else {
                self.go_back(c, at, keep)?
            };
            start.tokens.drain(..reached - at);
            opts.say_reused(reached - at);
            let before_end = start.tokens.len().saturating_sub(CHECKPOINT_BEFORE_END);
            start.checkpoint_at = runs.then_some(before_end);
        }
        Ok(start)
    }

    /// Undoes a turn that began to replace what `c` holds from `from` on, and
    /// that this model cannot drop from its end. `false` when only emptying
    /// it is left.
    pub(super) fn undo_to_checkpoint(&mut self, c: CtxHandle, from: usize) -> bool {
        let point = self.checkpoints.get(&c).map(|point| point.held);
        point
            .filter(|held| *held >= from)
            .is_some_and(|held| self.go_back(c, from, held).is_ok())
    }

    /// Takes back what `c` holds after its first `keep` tokens, or more where
    /// the model cannot stop there, but never the first `floor`. Returns how
    /// many it holds then.
    fn go_back(
        &mut self,
        c: CtxHandle,
        floor: usize,
        keep: usize,
    ) -> Result<usize, SubstrateError> {
        // Emptied already, and only its list was left.
        let was_emptied = self.unread.remove(&c);
        let checkpoint = self
            .checkpoints
            .remove(&c)
            .filter(|point| point.held <= keep);
        let arena = self.ctx_arena(c)?;
        let mut reached = arena.with_dependent_mut(|model, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            let runs = has_running_state(model);
            let target = if runs {
                let put_back = checkpoint.as_ref().filter(|point| point.put_back(ctx));
                put_back.map_or(0, |point| point.held)
            } else {
                keep
            };
            let target = if was_emptied { 0 } else { target };
            let whole = drop_from(ctx, target) && (runs || ctx.kv_cache_seq_pos_min(SEQ_ID) == 0);
            let reached = if whole { target } else { 0 };
            if reached > floor {
                return Ok(reached);
            }
            // Nothing usable is left: a cache that keeps a sliding part of a
            // conversation has lost its start, say.
            if reached < floor || reached == 0 {
                ctx.clear_kv_cache();
                return Ok(0);
            }
            Ok::<_, SubstrateError>(reached)
        })?;
        if let Some(point) = checkpoint.filter(|point| point.held <= reached) {
            self.checkpoints.insert(c, point);
        }
        if let Some(log) = self.ctx_tokens.get_mut(&c) {
            log.truncate(reached.max(floor));
        }
        if reached < floor {
            self.unread.insert(c);
            self.read_again(c)?;
            reached = floor;
        }
        Ok(reached)
    }
}

/// Whether the model keeps a state that only goes forward.
pub(super) fn has_running_state(model: &LlamaModel) -> bool {
    model.is_recurrent() || model.is_hybrid()
}

/// Drops all cells from position `keep` on. `false` when it could not, or
/// nothing would be left.
fn drop_from(ctx: &mut LlamaContext<'_>, keep: usize) -> bool {
    let Ok(from) = u32::try_from(keep) else {
        return false;
    };
    keep > 0
        && ctx.kv_cache_seq_rm(SEQ_ID, Some(from), None).is_ok()
        && usize::try_from(ctx.kv_cache_seq_pos_max(SEQ_ID) + 1) == Ok(keep)
}
