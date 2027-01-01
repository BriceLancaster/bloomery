//! The real inference backend: llama.cpp via `llama-cpp-2` 0.1.161.
//!
//! Compiled only under the `llama` feature so the rest of the workspace —
//! and its whole test suite — stays GPU-free and toolchain-free. To offload
//! to the GPU, build with `vulkan` or `cuda` instead; each turns `llama` on.
//!
//! Three things here are load-bearing and deliberately not obvious:
//!
//! **Token counts are real by construction.** llama.cpp hands back no usage
//! struct, so there is no upstream field that could lie to us: `prompt_tokens`
//! is the length of the vector `str_to_token` returned, and `completion_tokens`
//! is the number of tokens this loop itself sampled and decoded. No path in
//! this module can build a [`Reply`] with `None` stats — the honesty required
//! by project law 4 is structural here, not a trusted upstream value.
//!
//! **Ownership.** `LlamaContext<'m>` genuinely borrows its `LlamaModel`, so
//! contexts cannot live in a map beside the models they borrow. Each model is
//! an arena ([`ModelCell`]) that owns the model *and* the contexts created
//! from it; only integer handles escape. Dropping the arena drops the
//! contexts before the model, which is also the order llama.cpp needs to free
//! VRAM. `Box::leak` is prohibited — a pager that leaks models can never give
//! VRAM back.
//!
//! **Threads.** The daemon answers requests from many threads and holds one
//! lock around the pager, so a context made on one thread is used on another,
//! never on two at once. That is what `Send` without `Sync` says of
//! `LlamaContext`, and this module adds no claim of its own.
//!
//! **State.** Save/restore uses the *per-sequence* `state_seq_*_ext` calls, on
//! `seq_id` 0. The deprecated whole-context trio (`get_state_size` /
//! `copy_state_data` / `set_state_data`) is prohibited by the D1 decision
//! record and is not used: `set_state_data` drops `src.len()` on the floor, so
//! a truncated image would be an out-of-bounds read inside C rather than an
//! error. Both calls below are size-bounded — see [`LlamaSubstrate::save_state`]
//! and [`LlamaSubstrate::load_state`] for the exact invariants and for why the
//! safe `state_seq_get`/`state_seq_set` pair cannot be used across a
//! `Vec<u8>`-shaped trait boundary.

mod json;
mod reuse;
mod sampling;

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

use llama_cpp_2::context::params::{KvCacheType as LlamaKvType, LlamaContextParams};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::token_type::LlamaTokenAttr;
use llama_cpp_2::{list_llama_ggml_backend_devices, LlamaBackendDeviceType, LlamaStateSeqFlags};

use crate::chat_format;
use crate::infer::TextPieces;
use crate::{
    ChatPrompt, ChatTurn, CtxHandle, InferOptions, KvCacheType, ModelHandle, Reply, SharedPrefix,
    Substrate, SubstrateError, SESSION_GONE, STATE_SIZE_MISMATCH,
};
use reuse::{Checkpoint, Start};

/// The release that `Cargo.toml` pins; a test compares the two.
const CRATE_VERSION: &str = "0.1.161";

/// The single sequence every bloomery context uses. Phase 1 gives each agent
/// its own context, so per-context state is exactly sequence 0's state.
const SEQ_ID: i32 = 0;

/// What llama.cpp begins a sequence's file with (`LLAMA_STATE_SEQ_MAGIC`).
/// The bytes of a `save_state` begin with a small count.
const STREAMED_MAGIC: u32 = 0x6767_7371;

/// What is in front of the state in such a file: the magic, a version, the
/// number of tokens, and two of them. Ours are no tokens but the two halves of
/// the file's length, because llama.cpp ends the process over a file that is
/// too short.
const STREAMED_HEAD: usize = 20;

/// The length that a streamed image says it has. `None` for other files.
fn streamed_len(head: &[u8; STREAMED_HEAD]) -> Option<u64> {
    let word = |n: usize| u32::from_ne_bytes([head[n], head[n + 1], head[n + 2], head[n + 3]]);
    (word(0) == STREAMED_MAGIC).then(|| match word(8) {
        2 => u64::from(word(12)) | u64::from(word(16)) << 32,
        _ => 0,
    })
}

/// Flags for every state call. `empty()` on purpose: `ON_DEVICE` would keep
/// the bytes in GPU buffers where the host cannot read them, which is the
/// opposite of what a VRAM→RAM→NVMe pager needs.
fn state_flags() -> LlamaStateSeqFlags {
    LlamaStateSeqFlags::empty()
}

/// Contexts created from one model, keyed by handle.
type CtxMap<'m> = HashMap<CtxHandle, LlamaContext<'m>>;

self_cell::self_cell!(
    /// A loaded model plus every context borrowed from it.
    ///
    /// `self_cell` gives us the self-referential arena without a line of
    /// `unsafe` in this crate and with a guaranteed drop order: contexts
    /// first, then the model.
    struct ModelCell {
        owner: LlamaModel,
        #[covariant]
        dependent: CtxMap,
    }
);

/// llama.cpp-backed [`Substrate`].
pub struct LlamaSubstrate {
    backend: LlamaBackend,
    models: HashMap<ModelHandle, ModelCell>,
    /// Which model arena a context handle lives in.
    ctx_owner: HashMap<CtxHandle, ModelHandle>,
    /// Device bytes each context took at creation — see
    /// [`gpu_free_bytes`] and [`Substrate::context_device_bytes`].
    ctx_device_bytes: HashMap<CtxHandle, u64>,
    /// Every token each context's sequence 0 holds, in order: what was
    /// decoded into it, never what was merely sampled. Absent for a context
    /// whose contents this substrate cannot vouch for (restored from an
    /// image nobody has adopted a log for yet). See
    /// [`Substrate::context_tokens`].
    ctx_tokens: HashMap<CtxHandle, Vec<LlamaToken>>,
    /// Contexts whose cache was emptied because an unfinished turn could not
    /// be taken out of it. `ctx_tokens` has what each held, and it is read
    /// again before the next use.
    unread: HashSet<CtxHandle>,
    /// Where a context of a model with a running state can go back to.
    checkpoints: HashMap<CtxHandle, Checkpoint>,
    /// Each loaded model's control tokens, as text — read once at load. See
    /// [`Substrate::control_tokens`].
    control_tokens: HashMap<ModelHandle, Vec<String>>,
    /// The same for user-defined tokens — see
    /// [`Substrate::user_defined_tokens`].
    user_defined_tokens: HashMap<ModelHandle, Vec<String>>,
    next_handle: u64,
}

impl std::fmt::Debug for LlamaSubstrate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaSubstrate")
            .field("models", &self.models.len())
            .field("contexts", &self.ctx_owner.len())
            .finish()
    }
}

impl LlamaSubstrate {
    /// Initialise the llama.cpp backend.
    ///
    /// # Errors
    ///
    /// [`SubstrateError::ModelLoad`] if the backend cannot be initialised —
    /// it is already initialised elsewhere in the process, or no compute
    /// backend could be brought up at all.
    pub fn new() -> Result<Self, SubstrateError> {
        let backend = LlamaBackend::init()
            .map_err(|e| SubstrateError::ModelLoad(format!("llama backend init failed: {e}")))?;
        Ok(Self {
            backend,
            models: HashMap::new(),
            ctx_owner: HashMap::new(),
            ctx_device_bytes: HashMap::new(),
            ctx_tokens: HashMap::new(),
            unread: HashSet::new(),
            checkpoints: HashMap::new(),
            control_tokens: HashMap::new(),
            user_defined_tokens: HashMap::new(),
            next_handle: 0,
        })
    }

    fn mint(&mut self) -> u64 {
        self.next_handle += 1;
        self.next_handle
    }

    /// The arena holding context `c`, or a clear error.
    fn ctx_arena(&mut self, c: CtxHandle) -> Result<&mut ModelCell, SubstrateError> {
        let m = *self
            .ctx_owner
            .get(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        self.models
            .get_mut(&m)
            .ok_or_else(|| SubstrateError::Context(format!("context {c} outlived its model {m}")))
    }

    /// Empties `c`'s cache, which holds the start of a turn that cannot be
    /// taken out. What it held before is read again when `c` is next used,
    /// and not now: whoever stopped a reply wants the GPU back at once.
    fn start_over(&mut self, c: CtxHandle, why: SubstrateError, stuck: &str) -> SubstrateError {
        let cleared = self.ctx_arena(c).and_then(|arena| {
            arena.with_dependent_mut(|_, contexts| {
                contexts
                    .get_mut(&c)
                    .map(|ctx| ctx.clear_kv_cache())
                    .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))
            })
        });
        if let Err(e) = cleared {
            return e;
        }
        self.checkpoints.remove(&c);
        if self.ctx_tokens.contains_key(&c) {
            self.unread.insert(c);
            return why;
        }
        // Restored from an image without a token log: nobody can say what
        // was in it.
        SubstrateError::Infer(format!("{SESSION_GONE}: {why:?}, and {stuck}"))
    }

    /// Puts back what [`Self::start_over`] emptied.
    fn read_again(&mut self, c: CtxHandle) -> Result<(), SubstrateError> {
        if self.unread.contains(&c) {
            let tokens = self.context_tokens(c).unwrap_or_default();
            self.prefill_tokens(c, &tokens)?;
            self.unread.remove(&c);
        }
        Ok(())
    }
}

impl Substrate for LlamaSubstrate {
    fn load_model(
        &mut self,
        path: &Path,
        n_gpu_layers: u32,
    ) -> Result<ModelHandle, SubstrateError> {
        let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(&self.backend, path, &params)
            .map_err(|e| SubstrateError::ModelLoad(format!("{}: {e}", path.display())))?;
        let handle = self.mint();
        self.control_tokens
            .insert(handle, vocab_tokens(&model, LlamaTokenAttr::Control));
        self.user_defined_tokens
            .insert(handle, vocab_tokens(&model, LlamaTokenAttr::UserDefined));
        self.models
            .insert(handle, ModelCell::new(model, |_| HashMap::new()));
        Ok(handle)
    }

    /// Unload a model, destroying every context still borrowing it.
    ///
    /// Contexts are dropped before the model (the arena's drop order), which
    /// is what llama.cpp requires and what actually returns the VRAM.
    fn unload_model(&mut self, m: ModelHandle) -> Result<(), SubstrateError> {
        let arena = self
            .models
            .remove(&m)
            .ok_or_else(|| SubstrateError::ModelLoad(format!("unknown model handle {m}")))?;
        drop(arena);
        let gone: Vec<CtxHandle> = self
            .ctx_owner
            .iter()
            .filter(|(_, owner)| **owner == m)
            .map(|(c, _)| *c)
            .collect();
        for c in gone {
            self.ctx_owner.remove(&c);
            self.ctx_device_bytes.remove(&c);
            self.ctx_tokens.remove(&c);
            self.unread.remove(&c);
            self.checkpoints.remove(&c);
        }
        self.control_tokens.remove(&m);
        self.user_defined_tokens.remove(&m);
        Ok(())
    }

    /// Create a context on model `m` with a requested window of `n_ctx`.
    ///
    /// **The granted window may be larger than the request**: llama.cpp pads
    /// `n_ctx` up (a request for 64 was granted 256 on this box), and there is
    /// no channel on this trait to report the granted size back. Callers must
    /// not assume they got exactly what they asked for — VRAM accounting
    /// absorbs the difference in its overhead margin, and `infer`'s own
    /// refusal check reads the real window back from llama.cpp rather than
    /// trusting this argument.
    fn create_context(&mut self, m: ModelHandle, n_ctx: u32) -> Result<CtxHandle, SubstrateError> {
        self.create_context_with(m, n_ctx, KvCacheType::F16)
    }

    /// llama.cpp stores K and V at `type_k` / `type_v`; both are set to the
    /// same type. A quantized V cache needs flash attention, which
    /// llama.cpp's default (`auto`) turns on where the backend supports it;
    /// where it cannot, context creation fails and the error says so — it is
    /// never silently rebuilt as f16.
    fn supports_kv_cache_type(&self, _kv: KvCacheType) -> bool {
        true
    }

    fn create_context_with(
        &mut self,
        m: ModelHandle,
        n_ctx: u32,
        kv: KvCacheType,
    ) -> Result<CtxHandle, SubstrateError> {
        let n_ctx = NonZeroU32::new(n_ctx)
            .ok_or_else(|| SubstrateError::Context("n_ctx must be non-zero".to_string()))?;
        let handle = self.mint();
        // Split borrow: the backend and the arena map are disjoint fields, so
        // the lookup is inline rather than through `&mut self` helper.
        let backend = &self.backend;
        let arena = self
            .models
            .get_mut(&m)
            .ok_or_else(|| SubstrateError::ModelLoad(format!("unknown model handle {m}")))?;
        let element = match kv {
            KvCacheType::F16 => LlamaKvType::F16,
            KvCacheType::Q8_0 => LlamaKvType::Q8_0,
        };
        let params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_type_k(element)
            .with_type_v(element);
        // Measured, not configured: the device's own free-memory reading on
        // either side of the allocation. llama.cpp allocates the KV cache and
        // reserves the compute buffers inside `new_context`, so the drop is
        // what this context holds. The bloomery pager holds one lock around
        // every substrate call, so no other context of ours can allocate in
        // between; another process can, which is why a reading that went the
        // wrong way is discarded rather than trusted.
        let before = gpu_free_bytes();
        arena.with_dependent_mut(|model, contexts| {
            let ctx = model.new_context(backend, params).map_err(|e| {
                SubstrateError::Context(format!(
                    "model {m}, n_ctx {n_ctx}, kv {}: {e}",
                    kv.as_str()
                ))
            })?;
            contexts.insert(handle, ctx);
            Ok::<(), SubstrateError>(())
        })?;
        let after = gpu_free_bytes();
        if let (Some(before), Some(after)) = (before, after) {
            if before > after {
                self.ctx_device_bytes.insert(handle, before - after);
            }
        }
        self.ctx_owner.insert(handle, m);
        // A new context is empty, which is a log we can vouch for.
        self.ctx_tokens.insert(handle, Vec::new());
        Ok(handle)
    }

    fn control_tokens(&self, m: ModelHandle) -> Vec<String> {
        self.control_tokens.get(&m).cloned().unwrap_or_default()
    }

    fn user_defined_tokens(&self, m: ModelHandle) -> Vec<String> {
        self.user_defined_tokens
            .get(&m)
            .cloned()
            .unwrap_or_default()
    }

    /// The format is the template in the model file, as far as llama.cpp's
    /// own engine knows it. A file without one still has a format when its
    /// control tokens are ChatML's.
    fn format_chat(
        &self,
        m: ModelHandle,
        turns: &[ChatTurn<'_>],
        thinking: bool,
    ) -> Option<ChatPrompt> {
        let model = self.models.get(&m)?.borrow_owner();
        let is_token = |text: &str| tokenize(model, text, false).len() == 1;
        let (template, skips_thinking) = match model.chat_template(None) {
            Ok(template) => {
                let source = template.to_str().ok()?;
                let skips = chat_format::can_skip_thinking(source);
                (template, skips)
            }
            Err(_) if chat_format::CHATML.into_iter().all(is_token) => {
                let chatml = LlamaChatTemplate::new("chatml").ok()?;
                (chatml, ["<think>", "</think>"].into_iter().all(is_token))
            }
            Err(_) => return None,
        };
        let render = |turns: &[ChatTurn<'_>]| {
            let message = |t: &ChatTurn<'_>| {
                LlamaChatMessage::new(t.role.to_string(), t.content.to_string()).ok()
            };
            let chat: Vec<_> = turns.iter().map(message).collect::<Option<_>>()?;
            let mut text = model.apply_chat_template(&template, &chat, true).ok()?;
            if skips_thinking {
                text.push_str(if thinking {
                    chat_format::THINKING
                } else {
                    chat_format::NO_THINKING
                });
            }
            Some(text)
        };
        Some(ChatPrompt {
            text: render(turns)?,
            after_reply: chat_format::after_reply(turns, render),
        })
    }

    /// Tokenized the same way [`generate`] tokenizes a prompt (control
    /// tokens parsed), minus the BOS, so the count is a floor of what infer
    /// will decode.
    fn count_tokens(&self, m: ModelHandle, text: &str) -> Result<Option<u32>, SubstrateError> {
        let arena = self
            .models
            .get(&m)
            .ok_or_else(|| SubstrateError::ModelLoad(format!("unknown model handle {m}")))?;
        let tokens = tokenize(arena.borrow_owner(), text, false);
        Ok(Some(u32::try_from(tokens.len()).unwrap_or(u32::MAX)))
    }

    /// Seen live: see the daemon's `pager::context_reload`.
    fn reload_recovers_contexts(&self) -> bool {
        true
    }

    fn destroy_context(&mut self, c: CtxHandle) -> Result<(), SubstrateError> {
        let m = self
            .ctx_owner
            .remove(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        let arena = self.models.get_mut(&m).ok_or_else(|| {
            SubstrateError::Context(format!("context {c} outlived its model {m}"))
        })?;
        let removed = arena.with_dependent_mut(|_, contexts| contexts.remove(&c));
        self.ctx_device_bytes.remove(&c);
        self.ctx_tokens.remove(&c);
        self.unread.remove(&c);
        self.checkpoints.remove(&c);
        if removed.is_none() {
            return Err(SubstrateError::Context(format!(
                "context {c} was indexed but absent from its model arena"
            )));
        }
        Ok(())
    }

    /// Tokenize, decode, sample, and report what we counted.
    ///
    /// Continuation is automatic: the prompt gets a BOS only when the KV
    /// cache for this context is empty, so a context resumed from a saved
    /// image continues its conversation instead of restarting it.
    ///
    /// **Turn boundaries are the caller's job.** Two deliberate behaviours make
    /// this substrate's output *not* directly re-feedable as conversation:
    ///
    /// - an end-of-generation token stops the loop and is **not** fed back, so
    ///   it never enters the KV cache;
    /// - control tokens are stripped from [`Reply::text`] (rendering is
    ///   non-special), so the terminator is absent from the text too.
    ///
    /// A caller building a multi-turn conversation on one context must
    /// therefore supply the turn terminator itself at the head of the next
    /// prompt — see `tests/llama_semantic_test.rs`, which opens its follow-up
    /// prompt with `<|im_end|>`. Omit it and the model sees its own answer
    /// running straight into the next user turn.
    ///
    /// On failure the KV cache is rolled back to where this call found it, so
    /// a failed `infer` leaves the context exactly as usable as before. A
    /// model with a running state cannot go back; see [`Self::start_over`].
    ///
    /// `stop` (protocol §11, envelope-v3): when `Some`, generation also
    /// terminates the instant the accumulated completion contains it — see
    /// [`generate_from`]'s loop for the exact truncation and KV-boundary
    /// semantics.
    fn infer_with(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        mut opts: InferOptions<'_>,
    ) -> Result<Reply, SubstrateError> {
        let started = Instant::now();
        // Before the turn starts: a grammar this vocabulary cannot use must
        // leave the context alone.
        let mut choice = self
            .ctx_arena(c)?
            .with_dependent(|model, _| sampling::Choice::new(model, &opts))?;
        let start = self.start_turn(c, prompt, &opts)?;
        let replaces_from = opts.replaces_from;
        let arena = self.ctx_arena(c)?;
        let generated = arena.with_dependent_mut(|model, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            Ok(generate(model, ctx, start, &mut choice, &mut opts))
        })?;
        let generated = match generated {
            Ok(generated) => generated,
            Err(Failure { why, stuck: None }) => return Err(why),
            Err(Failure {
                why,
                stuck: Some(stuck),
            }) => {
                if replaces_from.is_some_and(|from| self.undo_to_checkpoint(c, from)) {
                    return Err(why);
                }
                return Err(self.start_over(c, why, &stuck));
            }
        };
        // Only a successful turn reaches here, and a failed one was rolled
        // back, so the log grows exactly when the cache does.
        if let Some(log) = self.ctx_tokens.get_mut(&c) {
            log.extend_from_slice(&generated.fed);
        }
        if let Some(checkpoint) = generated.checkpoint {
            self.checkpoints.insert(c, checkpoint);
        }
        Ok(Reply {
            text: generated.text,
            // Never `None`: both numbers were counted a few lines above, in
            // this process, by this loop.
            prompt_tokens: Some(generated.prompt_tokens),
            completion_tokens: Some(generated.completion_tokens),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    fn samples(&self) -> bool {
        true
    }

    fn json_grammar(&self, schema: &str) -> Option<Result<String, String>> {
        Some(json::grammar_for(schema))
    }

    fn can_replace(&self) -> bool {
        true
    }

    fn shared_prefix(&self, c: CtxHandle, prompt: &str) -> Option<SharedPrefix> {
        let model = self.models.get(self.ctx_owner.get(&c)?)?.borrow_owner();
        let held = self.ctx_tokens.get(&c)?;
        let prompt = tokenize(model, prompt, true);
        Some(SharedPrefix {
            shared: reuse::common(held, &prompt),
            held: held.len(),
            prompt: prompt.len(),
        })
    }

    /// A running state only goes back to where one was set aside, and an
    /// image does not hold that.
    fn shared_prefix_of(&self, m: ModelHandle, held: &[i32], prompt: &str) -> Option<SharedPrefix> {
        let model = self.models.get(&m)?.borrow_owner();
        if reuse::has_running_state(model) {
            return None;
        }
        let prompt = tokenize(model, prompt, true);
        let same = held.iter().zip(&prompt).take_while(|(a, b)| **a == b.0);
        Some(SharedPrefix {
            shared: same.count(),
            held: held.len(),
            prompt: prompt.len(),
        })
    }

    /// Serialize this context's sequence-0 KV state.
    ///
    /// Size-bounded by construction: the buffer is allocated at exactly the
    /// size llama.cpp reports for this sequence, and a short or long write is
    /// surfaced as a "size mismatch" error rather than trusted.
    ///
    /// (The safe `LlamaContext::state_seq_get` cannot be used here: it returns
    /// an opaque `SeqState` with no byte accessor, and this trait's image is a
    /// `Vec<u8>` the pager must be able to spill to RAM and NVMe.)
    fn save_state(&mut self, c: CtxHandle) -> Result<Vec<u8>, SubstrateError> {
        self.read_again(c)?;
        let arena = self.ctx_arena(c)?;
        arena.with_dependent_mut(|_, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            let size = ctx.state_seq_get_size_ext(SEQ_ID, state_flags());
            // The one way the SAFETY invariant below could be violated: a zero
            // size makes `as_mut_ptr()` a dangling pointer with no capacity,
            // while the crate's wrapper hands C a `usize::MAX` write budget.
            // Refuse instead of pointing C at it.
            if size == 0 {
                return Err(SubstrateError::State(format!(
                    "state {STATE_SIZE_MISMATCH} on save: state size reported as zero"
                )));
            }
            let mut image = vec![0u8; size];
            // SAFETY: `image` is exactly `size` bytes and `size > 0`, so the
            // pointer is valid for `size` writes; `size` is the byte count
            // llama.cpp just reported it will write for this sequence and flag
            // set. The write is verified below.
            let written =
                unsafe { ctx.state_seq_get_data_ext(image.as_mut_ptr(), SEQ_ID, state_flags()) };
            if written != size {
                return Err(SubstrateError::State(format!(
                    "state seq {STATE_SIZE_MISMATCH} on save: expected {size}, actual {written}"
                )));
            }
            Ok(image)
        })
    }

    /// llama.cpp writes the image layer by layer, so no whole copy of it is
    /// ever in RAM. Its errors reach us as a length of zero or a file that is
    /// too short: the last bytes are only written when it closes the file.
    fn stream_state_to(
        &mut self,
        c: CtxHandle,
        path: &Path,
    ) -> Result<Option<u64>, SubstrateError> {
        self.read_again(c)?;
        let arena = self.ctx_arena(c)?;
        let written = arena.with_dependent_mut(|_, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            ctx.state_seq_save_file(path, SEQ_ID, &[LlamaToken(0); 2])
                .map_err(|e| SubstrateError::State(format!("writing the image: {e}")))
        });
        let on_disk = std::fs::metadata(path).map_or(0, |m| m.len());
        let finished = written.and_then(|len| {
            if len as u64 != on_disk {
                return Err(SubstrateError::State(format!(
                    "only {on_disk} of the image's {len} bytes were written"
                )));
            }
            // Until here the file says 0, so a part of one is never taken
            // for a whole one.
            let file = std::fs::OpenOptions::new().write(true).open(path);
            file.and_then(|mut f| {
                f.seek(SeekFrom::Start(STREAMED_HEAD as u64 - 8))?;
                f.write_all(&(on_disk as u32).to_ne_bytes())?;
                f.write_all(&((on_disk >> 32) as u32).to_ne_bytes())
            })
            .map_err(|e| SubstrateError::State(format!("writing the image: {e}")))
        });
        if finished.is_err() {
            let _ = std::fs::remove_file(path);
        }
        finished.map(|()| Some(on_disk))
    }

    /// Reads both kinds of file: one from [`Self::stream_state_to`], layer by
    /// layer, and the bytes of a [`Self::save_state`].
    fn load_state_from(&mut self, c: CtxHandle, path: &Path) -> Result<(), SubstrateError> {
        let unreadable = |e| SubstrateError::State(format!("reading the image: {e}"));
        let mut file = std::fs::File::open(path).map_err(unreadable)?;
        let on_disk = file.metadata().map_err(unreadable)?.len();
        let mut head = [0; STREAMED_HEAD];
        let has_head = file.read_exact(&mut head).is_ok();
        let Some(len) = has_head.then(|| streamed_len(&head)).flatten() else {
            let bytes = std::fs::read(path).map_err(unreadable)?;
            return self.load_state(c, &bytes);
        };
        if len != on_disk {
            return Err(SubstrateError::State(format!(
                "state seq {STATE_SIZE_MISMATCH} on load: the image has {on_disk} bytes, not {len}"
            )));
        }
        self.ctx_tokens.remove(&c);
        self.unread.remove(&c);
        self.checkpoints.remove(&c);
        let arena = self.ctx_arena(c)?;
        arena.with_dependent_mut(|_, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            ctx.state_seq_load_file(path, SEQ_ID, 2)
                .map(|_| ())
                .map_err(|e| {
                    SubstrateError::State(format!("state seq {STATE_SIZE_MISMATCH} on load: {e}"))
                })
        })
    }

    /// Restore a KV image previously produced by [`Self::save_state`].
    ///
    /// llama.cpp validates the image itself — a truncated buffer, a layer
    /// count or quantization that no longer matches, or more cells than the
    /// destination cache can hold — and a rejection comes back as
    /// [`SubstrateError::State`] containing "size mismatch". That string is
    /// the pager's cue to treat the image as invalidated (e.g. by a model
    /// upgrade) and cold-start instead, which is a degradation, never a crash.
    ///
    /// Note what is *not* a mismatch: an image is a sequence's cells, not a
    /// window-shaped blob, so a short image captured under a 2048-token window
    /// restores happily into a 256-token one (measured, not assumed).
    ///
    /// **A failed load leaves the destination sequence unusable.** llama.cpp
    /// clears sequence 0 before reading and abandons it wherever the read
    /// stopped, so on error the context holds a partial, meaningless cache —
    /// not the previous contents, and not nothing. Callers must treat a failed
    /// load as a cold start (destroy the context, or overwrite it with a good
    /// image); retrying in place, inferring, or saving from it are all wrong.
    fn load_state(&mut self, c: CtxHandle, bytes: &[u8]) -> Result<(), SubstrateError> {
        // Whatever happens below, the old log no longer describes the cache:
        // a restored image holds tokens only `adopt_tokens` can tell us, and
        // a failed one holds a partial sequence nobody can.
        self.ctx_tokens.remove(&c);
        self.unread.remove(&c);
        self.checkpoints.remove(&c);
        if bytes.is_empty() {
            return Err(SubstrateError::State(format!(
                "state seq {STATE_SIZE_MISMATCH} on load: image is empty"
            )));
        }
        let arena = self.ctx_arena(c)?;
        arena.with_dependent_mut(|_, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            // SAFETY: unlike the prohibited `set_state_data`, this wrapper
            // forwards `bytes.len()` to `llama_state_seq_set_data_ext`, so
            // llama.cpp's deserializer is bounded by the buffer it was given
            // and reports failure rather than reading past the end.
            let ok = unsafe { ctx.state_seq_set_data_ext(bytes, SEQ_ID, state_flags()) };
            if !ok {
                return Err(SubstrateError::State(format!(
                    "state seq {STATE_SIZE_MISMATCH} on load: llama.cpp rejected a {}-byte image \
                     (context shape changed, or the image is truncated); \
                     sequence {SEQ_ID} is now partial — cold-start, do not retry in place",
                    bytes.len()
                )));
            }
            Ok(())
        })
    }

    /// llama.cpp checks an image's shape, not whether its cells still mean
    /// the same, so an image belongs to the exact release that wrote it.
    fn image_format(&self) -> String {
        format!("llama-cpp-2 {CRATE_VERSION}")
    }

    /// What context `c` took from the GPU at creation, read from the
    /// backend's free-memory report — see [`gpu_free_bytes`].
    fn context_device_bytes(&self, c: CtxHandle) -> Option<u64> {
        self.ctx_device_bytes.get(&c).copied()
    }

    fn context_tokens(&self, c: CtxHandle) -> Option<Vec<i32>> {
        self.ctx_tokens
            .get(&c)
            .map(|log| log.iter().map(|t| t.0).collect())
    }

    /// Accepts `tokens` as `c`'s log only when its length is exactly the
    /// number of positions the restored cache holds — the one check
    /// available without decoding, and enough to catch a log saved from a
    /// different turn than the image.
    fn adopt_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<(), SubstrateError> {
        let arena = self.ctx_arena(c)?;
        let held = arena.with_dependent_mut(|_, contexts| {
            contexts
                .get_mut(&c)
                .map(|ctx| ctx.kv_cache_seq_pos_max(SEQ_ID) + 1)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))
        })?;
        if usize::try_from(held).ok() != Some(tokens.len()) {
            return Err(SubstrateError::State(format!(
                "token log of {} tokens does not match the {held} positions restored",
                tokens.len()
            )));
        }
        self.ctx_tokens
            .insert(c, tokens.iter().map(|&t| LlamaToken(t)).collect());
        Ok(())
    }

    /// Decodes `tokens` into the empty context `c`, chunked to its batch
    /// size, with no logits (the next `infer` decodes its own prompt and
    /// samples from that). A failure part-way removes everything this call
    /// wrote, as `infer` does.
    fn prefill_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<bool, SubstrateError> {
        if tokens.is_empty() {
            return Ok(true);
        }
        let arena = self.ctx_arena(c)?;
        arena.with_dependent_mut(|_, contexts| {
            let ctx = contexts
                .get_mut(&c)
                .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
            if ctx.kv_cache_seq_pos_max(SEQ_ID) >= 0 {
                return Err(SubstrateError::State(
                    "re-prefill needs an empty context".to_string(),
                ));
            }
            let window = ctx.n_ctx();
            if u64::try_from(tokens.len()).unwrap_or(u64::MAX) > u64::from(window) {
                return Err(SubstrateError::Infer(format!(
                    "refusing to re-prefill {} tokens: they {} of {window} tokens",
                    tokens.len(),
                    crate::WINDOW_EXCEEDED
                )));
            }
            let n_batch = usize::try_from(ctx.n_batch()).unwrap_or(1).max(1);
            let mut batch = LlamaBatch::new(tokens.len().min(n_batch), 1);
            let mut offset = 0usize;
            while offset < tokens.len() {
                let end = (offset + n_batch).min(tokens.len());
                batch.clear();
                for (i, &token) in tokens[offset..end].iter().enumerate() {
                    let at = i32::try_from(offset + i).unwrap_or(i32::MAX);
                    if let Err(e) = batch.add(LlamaToken(token), at, &[SEQ_ID], false) {
                        let failure =
                            SubstrateError::Infer(format!("re-prefill batch add at {at}: {e}"));
                        ctx.clear_kv_cache();
                        return Err(failure);
                    }
                }
                if let Err(e) = ctx.decode(&mut batch) {
                    let failure = SubstrateError::Infer(format!("re-prefill decode: {e}"));
                    ctx.clear_kv_cache();
                    return Err(failure);
                }
                offset = end;
            }
            Ok(())
        })?;
        self.ctx_tokens
            .insert(c, tokens.iter().map(|&t| LlamaToken(t)).collect());
        Ok(true)
    }
}

/// Free memory summed over every GPU the ggml backends can see, or `None`
/// when there is none (a CPU-only build) or none reports any memory.
///
/// This is llama.cpp's own reading (`ggml_backend_dev_memory`: CUDA's
/// `cudaMemGetInfo`, Vulkan's memory-budget extension), not a formula.
/// Host buffers are left out on purpose: they live in RAM, and the pager's
/// budget is VRAM.
fn gpu_free_bytes() -> Option<u64> {
    let mut total: Option<u64> = None;
    for dev in list_llama_ggml_backend_devices() {
        if matches!(
            dev.device_type,
            LlamaBackendDeviceType::Gpu | LlamaBackendDeviceType::IntegratedGpu
        ) && dev.memory_total > 0
        {
            let free = u64::try_from(dev.memory_free).unwrap_or(u64::MAX);
            total = Some(total.unwrap_or(0).saturating_add(free));
        }
    }
    total
}

/// What one `infer` call produced, with the counts it actually observed.
struct Generated {
    text: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Every token this call decoded into the cache, in order: the prompt,
    /// then each sampled token that was fed back (an end-of-generation token
    /// is never fed back, so it is not here either). The token log.
    fed: Vec<LlamaToken>,
    /// Taken on the way, for a model that needs one to go back.
    checkpoint: Option<Checkpoint>,
}

/// Run one prompt to completion, leaving the KV cache untouched on failure.
///
/// A decode that fails partway through does **not** unwind itself: llama.cpp
/// keeps whatever the successful chunks already wrote, and the next `infer` or
/// `save_state` on this handle would silently build on that wreckage — a
/// corrupt conversation and a corrupt image, with no error anywhere to explain
/// it. So anything that fails after the first successful decode is followed by
/// removing every cell this call added.
fn generate(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    start: Start,
    choice: &mut sampling::Choice,
    opts: &mut InferOptions<'_>,
) -> Result<Generated, Failure> {
    // Where this call found the cache: everything from here on is ours, so
    // this is exactly the rollback point.
    let entry_pos = ctx.kv_cache_seq_pos_max(SEQ_ID) + 1;
    let mut wrote_cache = false;
    match generate_from(model, ctx, start, choice, opts, entry_pos, &mut wrote_cache) {
        Ok(generated) => Ok(generated),
        Err(why) => {
            let stuck = wrote_cache.then(|| roll_back(ctx, entry_pos)).flatten();
            Err(Failure { why, stuck })
        }
    }
}

/// A turn that did not finish.
struct Failure {
    why: SubstrateError,
    /// Set when its start is still in the cache, with the reason.
    stuck: Option<String>,
}

/// Drop every cell at or after `entry_pos`. Returns why not, if it cannot.
///
/// A model with a running state (the hybrid ones) keeps only its newest, so
/// llama.cpp refuses to go back in the middle of a sequence.
fn roll_back(ctx: &mut LlamaContext<'_>, entry_pos: i32) -> Option<String> {
    let from = u32::try_from(entry_pos).unwrap_or(0);
    ctx.kv_cache_seq_rm(SEQ_ID, Some(from), None)
        .err()
        .map(|e| format!("the KV rollback from position {from} failed: {e}"))
}

/// The body of [`generate`], starting from a known cache position.
///
/// Sets `wrote_cache` as soon as one decode has landed, which is what tells
/// the caller a rollback is owed.
fn generate_from(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    start: Start,
    choice: &mut sampling::Choice,
    opts: &mut InferOptions<'_>,
    entry_pos: i32,
    wrote_cache: &mut bool,
) -> Result<Generated, SubstrateError> {
    let max_tokens = opts.max_tokens;
    let mut pos = entry_pos;
    let Start {
        tokens,
        prompt_tokens,
        checkpoint_at,
    } = start;
    let mut checkpoint = None;
    if checkpoint_at == Some(0) && pos > 0 {
        checkpoint = Checkpoint::take(ctx, pos);
    }

    let n_batch = usize::try_from(ctx.n_batch()).unwrap_or(1).max(1);
    let mut batch = LlamaBatch::new(tokens.len().min(n_batch), 1);
    let last = tokens.len() - 1;

    // Decode the prompt, chunked to the context's batch size. Only the very
    // last token needs logits — it is the one we sample from.
    let mut offset = 0usize;
    while offset < tokens.len() {
        if opts.is_stopped() {
            return Err(SubstrateError::Stopped);
        }
        let mut end = (offset + n_batch).min(tokens.len());
        if let Some(at) = checkpoint_at.filter(|at| (offset + 1..end).contains(at)) {
            end = at;
        }
        batch.clear();
        for (k, token) in tokens[offset..end].iter().enumerate() {
            let i = offset + k;
            let want_logits = i == last;
            let at = pos + i32::try_from(k).unwrap_or(0);
            batch
                .add(*token, at, &[SEQ_ID], want_logits)
                .map_err(|e| SubstrateError::Infer(format!("batch add at {at}: {e}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| SubstrateError::Infer(format!("decode prompt: {e}")))?;
        // From here on this call owns cells in the cache: a later failure has
        // something to roll back.
        *wrote_cache = true;
        pos += i32::try_from(end - offset).unwrap_or(0);
        offset = end;
        if checkpoint_at == Some(end) {
            checkpoint = Checkpoint::take(ctx, pos);
        }
    }

    let mut fed: Vec<LlamaToken> = tokens;
    let mut bytes: Vec<u8> = Vec::new();
    let mut pieces = TextPieces::default();
    let mut completion_tokens: u32 = 0;
    // Index of the logits row within the batch we just decoded.
    let mut logits_idx = batch.n_tokens() - 1;

    for _ in 0..max_tokens {
        if opts.is_stopped() {
            return Err(SubstrateError::Stopped);
        }
        let token = choice.next(model, ctx, logits_idx)?;
        if model.vocab().is_eog(token) {
            if opts.plain_chat && completion_tokens == 0 {
                return Err(SubstrateError::NoReply);
            }
            break;
        }
        // Rendering is non-special: a control token (`<|im_start|>` and
        // friends) adds nothing to the reply, and is still counted.
        let vocab = model.vocab();
        vocab.token_to_piece_into(token, &mut bytes, false, None);
        completion_tokens += 1;

        // Feed the token back so the KV cache — and therefore a later saved
        // image — includes everything we generated.
        batch.clear();
        batch
            .add(token, pos, &[SEQ_ID], true)
            .map_err(|e| SubstrateError::Infer(format!("batch add generated at {pos}: {e}")))?;
        pos += 1;
        ctx.decode(&mut batch)
            .map_err(|e| SubstrateError::Infer(format!("decode generated: {e}")))?;
        fed.push(token);
        logits_idx = 0;

        // Envelope-v3 stop sequence (protocol §11, Amendment 3; the law-3
        // ruling: a stop string is *termination, not constraint* — nothing
        // above this point touched the model's distribution). `stop_hit`
        // scans the longest valid UTF-8 PREFIX of `bytes`, not the whole
        // buffer — `bytes` is not guaranteed to be valid UTF-8 as a whole
        // mid-generation (a multi-byte character may be mid-flight at the
        // tail, or a byte-fallback token may append a genuinely invalid
        // sequence that is not merely incomplete). Requiring the whole
        // buffer to decode before scanning at all — an earlier version of
        // this loop did exactly that — has two costs `stop_hit` avoids: see
        // its own doc comment for the trailing-incomplete case (no
        // detection lag) and the genuinely-invalid case (a stop tag before
        // the bad byte is still found; the check is never silently
        // disabled for the rest of the turn the way a whole-buffer
        // `str::from_utf8(&bytes).ok()` skip would be).
        //
        // The tag is INCLUDED (`stop_hit` already returns one past the
        // match), and `completion_tokens` already counted this token in
        // full above — an honest count of what was actually sampled, never
        // adjusted down to match the shorter returned text. Note the
        // boundary this leaves: the KV cache above already absorbed this
        // whole token (`batch.add`/`ctx.decode` just ran with the FULL
        // token, not the truncated text), so if a token's bytes carry
        // content past the stop tag, the model's own context has "seen"
        // that trailing content even though the caller never does — the
        // same behavior every stop-sequence implementation in a token-based
        // serving stack has.
        if let Some(stop) = opts.stop {
            if let Some(cut) = crate::stop_scan::stop_hit(&bytes, stop) {
                bytes.truncate(cut);
                break;
            }
        }
        // After the scan: a tag this token completed ends beyond everything
        // said so far, so no piece ever holds text past it.
        opts.say(&pieces.next(&bytes));
    }
    opts.say(&pieces.last(&bytes));

    Ok(Generated {
        // Bytes are accumulated and decoded once: a multi-byte character
        // split across two tokens still comes out whole.
        text: String::from_utf8_lossy(&bytes).into_owned(),
        prompt_tokens,
        completion_tokens,
        fed,
        checkpoint,
    })
}

/// The tokens of `text`, control tokens parsed. `start` says that nothing
/// comes before it, so a model that wants a BOS gets one.
fn tokenize(model: &LlamaModel, text: &str, start: bool) -> Vec<LlamaToken> {
    model.vocab().tokenize(text.as_bytes(), start, true)
}

/// The text of every token the vocabulary marks with `attr` — for
/// [`LlamaTokenAttr::Control`], `<|im_start|>`, `<start_of_turn>`, `[INST]`,
/// whatever this family uses — as [`generate`]'s tokenizer would match it in
/// a prompt. A token whose text is not valid UTF-8 cannot appear in a prompt
/// string and is skipped.
fn vocab_tokens(model: &LlamaModel, attr: LlamaTokenAttr) -> Vec<String> {
    let vocab = model.vocab();
    (0..vocab.n_tokens())
        .map(LlamaToken::new)
        .filter(|t| vocab.attr(*t).contains(attr))
        .filter_map(|t| String::from_utf8(vocab.token_to_piece(t, true, None)).ok())
        .filter(|text| !text.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_named_release_is_the_pinned_one() {
        let pin = format!("version = \"={}\"", super::CRATE_VERSION);
        let manifest = include_str!("../Cargo.toml");
        let line = manifest.lines().find(|l| l.starts_with("llama-cpp-2 "));
        assert!(line.is_some_and(|l| l.contains(&pin)), "{line:?}");
    }
}
