// bloomery — an operating layer for local LLMs.
// Copyright (C) 2026 Brice Lancaster
//
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU Affero General Public License, version 3, as
// published by the Free Software Foundation.
//
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License
// for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//
// Commercial licensing is available as an alternative to the AGPL — see
// LICENSING.md.

//! The boundary between the bloomery kernel and inference.
//!
//! `Substrate` is the trait every inference backend implements: llama.cpp
//! (the `llama` feature), native Basalt (the `basalt` feature), and a scripted
//! `FakeSubstrate` for GPU-free testing everywhere else. `Reply` carries token counts as `Option<u32>` on purpose: a
//! substrate that returns a reply without stats is an infrastructure
//! failure, never a model failure (project law 4). The `contract` module
//! turns that into a first-class, catchable error via `enforce_contract`.

#[cfg(feature = "basalt")]
pub mod basalt;
pub(crate) mod chat_format;
pub mod contract;
pub mod defuse;
pub mod fake;
pub mod infer;
#[cfg(feature = "llama")]
pub mod llama;
/// The envelope-v3 stop-sequence scan (protocol §11), split out so it can be
/// unit-tested GPU-free even though its only caller (`llama::generate_from`)
/// is compiled solely under the `llama` feature — see its own doc comment.
pub(crate) mod stop_scan;

pub use infer::{InferOptions, Sampling, StopFlag};

/// The substring every KV-image rejection carries in its
/// [`SubstrateError::State`] message.
///
/// A cross-task contract, not decoration: the pager treats a state error
/// containing this as *image invalidated* — cold-start the agent, do not fail
/// the request. It is a `const` so both sides of that contract reference the
/// same symbol instead of retyping a string that could silently drift apart.
pub const STATE_SIZE_MISMATCH: &str = "size mismatch";

/// The substring every *window* refusal carries in its
/// [`SubstrateError::Infer`] message.
///
/// The same kind of cross-task contract as [`STATE_SIZE_MISMATCH`], for law
/// 2 rather than law 3. The kernel gates on a pre-tokenization estimate; a
/// substrate that knows the real tokenization and the real (post-padding)
/// window is the backstop that catches what the estimate let through. That
/// backstop is still a *refusal*, so it has to survive the trip across the
/// trait boundary as one instead of decaying into a generic infer failure —
/// the pager matches on this marker to keep it classified as
/// "too large for the window", never "the model broke".
///
/// `N tokens` before it says how many the engine counted
/// ([`exceeding_tokens`]).
pub const WINDOW_EXCEEDED: &str = "exceed the window";

/// The count in a refusal that carries [`WINDOW_EXCEEDED`]: the prompt, what
/// was cached and the reply asked for. `None` when the engine gave none.
pub fn exceeding_tokens(refusal: &str) -> Option<u64> {
    let (before, _) = refusal.split_once(WINDOW_EXCEEDED)?;
    let count = before.trim_end().strip_suffix("tokens")?.trim_end();
    count.rsplit(' ').next()?.parse().ok()
}

/// The substring a native Basalt substrate uses when the session behind a
/// context is gone: the engine that held it crashed, or a GPU swap stopped it.
///
/// The pager matches on this marker to free the agent's reservation and to
/// tell its next request that the memory is lost, instead of treating it as a
/// hard substrate fault or answering from an empty session.
pub const SESSION_GONE: &str = "session gone";

/// The element type a context's KV cache is stored in.
///
/// `F16` is what every bloomery context used before this type existed and
/// is still the default. `Q8_0` stores K and V in llama.cpp's 8-bit blocks
/// (32 elements in 34 bytes), roughly halving the cache. Quality is a
/// per-model question assay has to answer, so the daemon only offers it for
/// a model whose config allows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum KvCacheType {
    #[default]
    F16,
    Q8_0,
}

impl KvCacheType {
    /// The stable spelling used in config, the API and the journal.
    pub const fn as_str(self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
        }
    }

    /// Parses `"f16"` or `"q8_0"`; anything else is named back.
    pub fn parse(raw: &str) -> Result<KvCacheType, String> {
        match raw {
            "f16" => Ok(KvCacheType::F16),
            "q8_0" => Ok(KvCacheType::Q8_0),
            other => Err(format!(
                "invalid kv cache type {other:?}: valid values are \"f16\", \"q8_0\""
            )),
        }
    }
}

/// Opaque handle to a loaded model, minted by [`Substrate::load_model`].
pub type ModelHandle = u64;

/// Opaque handle to an inference context, minted by [`Substrate::create_context`].
pub type CtxHandle = u64;

/// A single inference reply.
///
/// `prompt_tokens` and `completion_tokens` are `Option` because the
/// substrate might fail to report them; `None` is not "zero tokens", it is
/// "the substrate didn't tell us". [`contract::enforce_contract`] is the
/// only place that is allowed to treat a missing count as an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub text: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub duration_ms: u64,
}

/// One message of a chat request, as [`Substrate::render_chat`] takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTurn<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Chat messages in a model's own format, from [`Substrate::format_chat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatPrompt {
    pub text: String,
    /// The same where the context stands in a reply that nothing ended: its
    /// end comes first. For [`InferOptions::after_reply`].
    pub after_reply: Option<String>,
}

/// How a prompt compares with what a context holds, in tokens. From
/// [`Substrate::shared_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPrefix {
    /// What both begin with.
    pub shared: usize,
    /// All that the context holds.
    pub held: usize,
    /// The whole prompt.
    pub prompt: usize,
}

/// Errors a [`Substrate`] implementation can raise.
#[derive(Debug)]
pub enum SubstrateError {
    ModelLoad(String),
    Context(String),
    Infer(String),
    State(String),
    /// The model's chat template refused these messages, for example an
    /// unknown role. The request is at fault, not the substrate.
    Template(String),
    /// The engine cannot use [`InferOptions::grammar`]. The request is at
    /// fault, and the context holds what it held before the call.
    Grammar(String),
    /// The caller's [`StopFlag`] ended the generation. The context holds
    /// what it held before the call.
    Stopped,
    /// The model ended its reply before the first word of it. Only for a
    /// [`InferOptions::plain_chat`]; the context holds what it held before.
    NoReply,
}

/// The kernel/inference boundary.
///
/// Implementations own model and context lifecycle, run inference, and
/// snapshot/restore per-context state so the daemon can suspend and resume
/// contexts without losing conversation history.
pub trait Substrate {
    fn load_model(
        &mut self,
        path: &std::path::Path,
        n_gpu_layers: u32,
    ) -> Result<ModelHandle, SubstrateError>;

    fn unload_model(&mut self, m: ModelHandle) -> Result<(), SubstrateError>;

    fn create_context(&mut self, m: ModelHandle, n_ctx: u32) -> Result<CtxHandle, SubstrateError>;

    /// [`Self::create_context`] with the KV cache stored as `kv`.
    ///
    /// The default only knows f16 — what `create_context` has always built —
    /// and refuses anything else by name rather than quietly building an f16
    /// cache the pager would then mis-charge.
    fn create_context_with(
        &mut self,
        m: ModelHandle,
        n_ctx: u32,
        kv: KvCacheType,
    ) -> Result<CtxHandle, SubstrateError> {
        match kv {
            KvCacheType::F16 => self.create_context(m, n_ctx),
            other => Err(SubstrateError::Context(format!(
                "this substrate cannot store a {} KV cache",
                other.as_str()
            ))),
        }
    }

    /// Whether [`Self::create_context_with`] can build a `kv` cache.
    fn supports_kv_cache_type(&self, kv: KvCacheType) -> bool {
        kv == KvCacheType::F16
    }

    /// Whether reloading a model's weights is worth trying when it cannot
    /// create a context on a card no agent is using.
    fn reload_recovers_contexts(&self) -> bool {
        false
    }

    fn destroy_context(&mut self, c: CtxHandle) -> Result<(), SubstrateError>;

    /// Whether loaded weights sit in this process, so that only
    /// [`Self::unload_model`] can give their GPU memory back. `false` for an
    /// engine that is a process of its own, which a GPU swap stops itself.
    fn weights_in_process(&self) -> bool {
        true
    }

    /// Releases what would outlive this process. Called once, when the
    /// daemon stops; every handle is void afterwards. Nothing to do for an
    /// engine that ends with the process.
    fn close(&mut self) {}

    /// Whether the backend still holds context `c`. `false` only when it is
    /// certain that the context, and what it remembered, is gone.
    ///
    /// The pager asks before it refuses an agent for want of room, so a dead
    /// context cannot keep a reservation. A context in this process cannot
    /// disappear by itself, hence the default.
    fn context_alive(&mut self, _c: CtxHandle) -> bool {
        true
    }

    /// Continues context `c` with `prompt` and generates a reply.
    ///
    /// `opts.stop`, when `Some`, is a literal stop string (protocol §11's
    /// action-terminated envelope-v3, Amendment 3): generation terminates at
    /// the first occurrence of `stop` in the accumulated completion, the
    /// occurrence is INCLUDED in the returned text, and `completion_tokens`
    /// still counts every token actually generated (never fudged down to
    /// match the truncated text). `None` is today's behavior, unchanged —
    /// generation runs to `max_tokens` or an end-of-generation token.
    ///
    /// The law-3 ruling (protocol §11): a stop string is *termination, not
    /// constraint* — the model's distribution is untouched up to the tag,
    /// the same class as `max_tokens` and chat-template stop tokens, never
    /// grammar-forced decoding. The law's one exception is
    /// [`InferOptions::grammar`].
    ///
    /// `opts.stop_flag` ends it early: the call answers
    /// [`SubstrateError::Stopped`] and the unfinished turn is undone, so the
    /// context is as it was before. A backend looks at the flag as often as
    /// it can, at least before it starts.
    fn infer_with(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        opts: InferOptions<'_>,
    ) -> Result<Reply, SubstrateError>;

    /// Whether [`Self::infer_with`] applies [`InferOptions::sampling`]. One
    /// that does not always takes the likeliest token.
    fn samples(&self) -> bool {
        false
    }

    /// The grammar that holds a reply to `schema`, a JSON schema, for
    /// [`InferOptions::grammar`]. An error names what in the schema a reply
    /// cannot be held to. `None` is an engine that cannot do this at all.
    fn json_grammar(&self, _schema: &str) -> Option<Result<String, String>> {
        None
    }

    /// Whether [`Self::infer_with`] applies [`InferOptions::replaces_from`].
    fn can_replace(&self) -> bool {
        false
    }

    /// How much of `prompt`, a whole conversation, context `c` holds from its
    /// first token on. Only from a backend that then reads the rest alone:
    /// `None` says that keeping `c` for the conversation's next turn saves
    /// nothing, or that nobody knows what is in it.
    fn shared_prefix(&self, _c: CtxHandle, _prompt: &str) -> Option<SharedPrefix> {
        None
    }

    /// The same for a context that is gone, held `tokens`
    /// ([`Self::context_tokens`]) and can come back from its image. `None`
    /// also where such a context could not go back to where the two part.
    fn shared_prefix_of(
        &self,
        _m: ModelHandle,
        _tokens: &[i32],
        _prompt: &str,
    ) -> Option<SharedPrefix> {
        None
    }

    /// [`Self::infer_with`] with nobody listening and nothing to end it early.
    fn infer(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        max_tokens: u32,
        stop: Option<&str>,
    ) -> Result<Reply, SubstrateError> {
        self.infer_with(c, prompt, InferOptions::new(max_tokens).with_stop(stop))
    }

    /// Renders `turns` with the served model's own chat template, ready for
    /// [`Self::infer`]. `Ok(None)` means this substrate has no template and
    /// the caller must build a prompt itself.
    ///
    /// Control tokens written inside a message must come back as ordinary
    /// text: a message must not be able to open a turn of its own.
    ///
    /// `thinking` asks for a prompt that lets the model think before it
    /// answers. Where a format opens the thinking itself, the prompt ends in
    /// what opens it.
    fn render_chat(
        &mut self,
        _turns: &[ChatTurn<'_>],
        _thinking: bool,
    ) -> Result<Option<String>, SubstrateError> {
        Ok(None)
    }

    /// Writes `turns` in the format of the loaded model `m`. A model that can
    /// skip its thinking is told to, or with `thinking` made to start with it;
    /// of any other the format is the same either way. `None` means the model has no chat
    /// format this substrate knows. For one that reads the model file
    /// itself; a server that renders is [`Self::render_chat`].
    ///
    /// Control tokens in a message are taken as such, so the caller defuses
    /// them first ([`defuse::defuse_control_tokens`]).
    fn format_chat(
        &self,
        _m: ModelHandle,
        _turns: &[ChatTurn<'_>],
        _thinking: bool,
    ) -> Option<ChatPrompt> {
        None
    }

    /// How many tokens `text` is for model `m`, counted by the model's own
    /// tokenizer with no BOS added, or `None` when this substrate has no
    /// tokenizer to ask.
    ///
    /// The pager's prompt pre-check uses this to refuse a prompt that cannot
    /// fit with the real number instead of a characters-per-token guess. A
    /// count without the BOS is a floor, which is what a pre-check wants: it
    /// must never refuse a prompt that fits, and the exact check (cached
    /// tokens, BOS and all) is the substrate's own at infer time.
    fn count_tokens(&self, _m: ModelHandle, _text: &str) -> Result<Option<u32>, SubstrateError> {
        Ok(None)
    }

    /// The text of every control token in model `m`'s vocabulary, so a
    /// caller building a prompt from message text can defuse them
    /// ([`defuse::defuse_control_tokens`]). Empty when this substrate cannot
    /// read the vocabulary; the known shapes are defused regardless.
    fn control_tokens(&self, _m: ModelHandle) -> Vec<String> {
        Vec::new()
    }

    /// The text of every *user-defined* token in model `m`'s vocabulary
    /// (Qwen's `<think>` and `<tool_call>`, say), which a tokenizer with
    /// special parsing on also matches in prompt text. Kept apart from
    /// [`Self::control_tokens`] because some vocabularies mark ordinary
    /// strings user-defined; the pager defuses these only for a model
    /// configured to. Empty when this substrate cannot read the vocabulary.
    fn user_defined_tokens(&self, _m: ModelHandle) -> Vec<String> {
        Vec::new()
    }

    fn save_state(&mut self, c: CtxHandle) -> Result<Vec<u8>, SubstrateError>;

    fn load_state(&mut self, c: CtxHandle, bytes: &[u8]) -> Result<(), SubstrateError>;

    /// [`Self::save_state`] straight into a new file at `path`, for an image
    /// that never has to be in RAM as a whole. Returns its length. `None`
    /// means that this substrate hands its images over in RAM, and nothing
    /// was done. An `Err` leaves no file and the context as it was.
    fn save_state_to(
        &mut self,
        c: CtxHandle,
        path: &std::path::Path,
    ) -> Result<Option<u64>, SubstrateError> {
        let _ = (c, path);
        Ok(None)
    }

    /// [`Self::save_state_to`] for a substrate that hands its images over in
    /// RAM but can also write one to a file piece by piece, for when there is
    /// no RAM to spare. `None` where it cannot. What it writes,
    /// [`Self::load_state_from`] reads.
    fn stream_state_to(
        &mut self,
        c: CtxHandle,
        path: &std::path::Path,
    ) -> Result<Option<u64>, SubstrateError> {
        self.save_state_to(c, path)
    }

    /// [`Self::load_state`] from the file at `path`, which stays as it is
    /// whatever comes of the load.
    fn load_state_from(
        &mut self,
        c: CtxHandle,
        path: &std::path::Path,
    ) -> Result<(), SubstrateError> {
        let bytes = std::fs::read(path)
            .map_err(|e| SubstrateError::State(format!("reading the image: {e}")))?;
        self.load_state(c, &bytes)
    }

    /// Names what writes the images here, precisely enough that a file from
    /// an earlier start may be loaded when the name is the same.
    fn image_format(&self) -> String {
        String::new()
    }

    /// The device memory context `c` actually took when it was created —
    /// KV cache, compute buffers and any recurrent state together — as the
    /// backend itself reported it, or `None` when this substrate cannot say.
    ///
    /// `None` is "not measured", never "zero bytes" (law 5): the pager then
    /// keeps charging the configured `ctx_overhead_mib`. A substrate that
    /// returns `Some` is promising a reading taken from the device, not a
    /// number derived from the same formula the pager already uses.
    fn context_device_bytes(&self, _c: CtxHandle) -> Option<u64> {
        None
    }

    /// The tokens context `c`'s KV cache holds, in order, or `None` when this
    /// substrate does not keep a token log (or lost track of it, e.g. after
    /// a restore it was never told the tokens of).
    ///
    /// A log the pager stores beside a KV image lets a lost or rejected image
    /// become a re-prefill ([`Self::prefill_tokens`]) instead of a cold start.
    fn context_tokens(&self, _c: CtxHandle) -> Option<Vec<i32>> {
        None
    }

    /// Tells the substrate which tokens `c` holds after a successful
    /// [`Self::load_state`], so its log follows the restored image. An `Err`
    /// means the log does not fit what was restored; the image itself is
    /// still good and the pager only drops the log.
    fn adopt_tokens(&mut self, _c: CtxHandle, _tokens: &[i32]) -> Result<(), SubstrateError> {
        Ok(())
    }

    /// Rebuilds `c`'s KV cache by decoding `tokens` into it — the recompute
    /// fallback vLLM and mistral.rs use for preemption. `c` must be empty.
    ///
    /// `Ok(false)`: this substrate cannot re-prefill, nothing was done.
    /// `Ok(true)`: `c` now holds exactly `tokens`. `Err`: the prefill
    /// failed; the pager discards `c` rather than trusting what is in it.
    fn prefill_tokens(&mut self, _c: CtxHandle, _tokens: &[i32]) -> Result<bool, SubstrateError> {
        Ok(false)
    }
}
