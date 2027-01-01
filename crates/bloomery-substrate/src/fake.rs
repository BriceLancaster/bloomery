//! `FakeSubstrate`: a scripted, in-memory [`Substrate`] for GPU-free tests.
//!
//! Every daemon-level test (Tasks 12-15) drives this instead of a real
//! llama.cpp backend: script replies with [`FakeSubstrate::script_reply`],
//! drive the daemon, then assert on [`FakeSubstrate::calls`] (call order)
//! and [`FakeSubstrate::ctx_history`] (per-context conversation state).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::Duration;

use crate::{
    ChatPrompt, ChatTurn, CtxHandle, InferOptions, KvCacheType, ModelHandle, Reply, Sampling,
    SharedPrefix, Substrate, SubstrateError, SESSION_GONE,
};

/// A scripted, in-process [`Substrate`] implementation.
///
/// - Replies are served FIFO from a script queue; draining the queue with no
///   more replies scripted is a hard error (`SubstrateError::Infer("script
///   exhausted")`), not a default reply, so tests fail loudly instead of
///   silently passing on placeholder output.
/// - Every call is logged (e.g. `"load_model"`, `"infer:c1"`) so tests can
///   assert on ordering.
/// - Each context accumulates the prompts it has seen as a plain string,
///   which `save_state`/`load_state` round-trip verbatim — this is the fake
///   stand-in for real KV-cache suspend/resume.
pub struct FakeSubstrate {
    scripted_replies: VecDeque<Reply>,
    /// See [`FakeSubstrate::set_token_count`].
    bytes_per_token: Option<u32>,
    /// See [`FakeSubstrate::set_control_tokens`].
    control_tokens: Vec<String>,
    /// See [`FakeSubstrate::set_user_defined_tokens`].
    user_defined_tokens: Vec<String>,
    calls: Vec<String>,
    history: HashMap<CtxHandle, String>,
    models: HashSet<ModelHandle>,
    contexts: HashMap<CtxHandle, ModelHandle>,
    next_model_handle: ModelHandle,
    next_ctx_handle: CtxHandle,
    /// Every `n_gpu_layers` value passed to [`Substrate::load_model`], in
    /// call order — Task 3's plumbing test needs to see which value each
    /// load actually used (a per-model override vs. the pager-global
    /// default), and `calls()` alone only records that a load happened, not
    /// with what argument.
    load_n_gpu_layers: Vec<u32>,
    /// Every `stop` value passed to [`Substrate::infer`], in call order —
    /// same reasoning as `load_n_gpu_layers`: a GPU-free test needs to see
    /// which stop sequence (if any) an `infer` call actually carried, e.g.
    /// to pin that the `/v1` surface always records `None` (protocol §11:
    /// "the `/v1` chat surface is untouched").
    infer_stops: Vec<Option<String>>,
    infer_sampling: Vec<Option<Sampling>>,
    samples: bool,
    infer_grammars: Vec<Option<String>>,
    /// See [`FakeSubstrate::set_json_grammar`].
    json_grammar: Option<Result<String, String>>,
    /// See [`FakeSubstrate::set_replaces`].
    replaces: bool,
    rewinds: bool,
    /// See [`FakeSubstrate::set_word_takes`].
    word_takes: Duration,
    /// See [`FakeSubstrate::hold_words`].
    word_go: Option<Receiver<()>>,
    /// What [`Substrate::render_chat`] returns: `Ok(None)` (no template)
    /// unless a test scripts otherwise.
    chat_template: Result<Option<String>, String>,
    /// See [`FakeSubstrate::set_chat_format`].
    chat_format: bool,
    /// See [`FakeSubstrate::never_think`].
    never_thinks: bool,
    /// What every context created from now on reports as its measured
    /// device footprint ([`Substrate::context_device_bytes`]). `None` by
    /// default, so the fake measures nothing unless a test asks it to —
    /// the configured-overhead path every existing test pins.
    next_ctx_device_bytes: Option<u64>,
    ctx_device_bytes: HashMap<CtxHandle, u64>,
    /// Every `n_ctx` passed to [`Substrate::create_context`], in call order.
    create_n_ctx: Vec<u32>,
    /// The KV type of every context created, in call order.
    create_kv: Vec<KvCacheType>,
    /// Whether [`Substrate::create_context_with`] accepts `Q8_0`. Off by
    /// default, like the trait's own default.
    quantized_kv: bool,
    /// Whether this fake keeps a token log (see [`Self::enable_token_log`]).
    token_log: bool,
    /// When set, the next [`Substrate::load_state`] fails with this message
    /// (see [`Self::fail_next_load_state`]).
    fail_next_load: Option<String>,
    /// See [`Self::fail_next_save_state`].
    fail_next_save: Option<String>,
    /// See [`Self::fail_next_prefill`].
    fail_next_prefill: Option<String>,
    /// See [`Self::set_image_format`].
    image_format: String,
    /// See [`Self::save_images_to_files`].
    image_files: bool,
    /// See [`Self::stream_images`].
    streams: bool,
    /// See [`Self::run_weights_elsewhere`].
    weights_elsewhere: bool,
    /// See [`Self::fail_contexts_until_reload`]; `Some(curable)`.
    contexts_fail: Option<bool>,
    /// See [`Self::set_reload_recovers_contexts`].
    reload_recovers: bool,
    /// See [`Self::lose_contexts`].
    gone: HashSet<CtxHandle>,
}

impl FakeSubstrate {
    pub fn new() -> Self {
        Self {
            scripted_replies: VecDeque::new(),
            bytes_per_token: None,
            control_tokens: Vec::new(),
            user_defined_tokens: Vec::new(),
            calls: Vec::new(),
            history: HashMap::new(),
            models: HashSet::new(),
            contexts: HashMap::new(),
            next_model_handle: 0,
            next_ctx_handle: 0,
            load_n_gpu_layers: Vec::new(),
            infer_stops: Vec::new(),
            infer_sampling: Vec::new(),
            samples: false,
            infer_grammars: Vec::new(),
            json_grammar: None,
            replaces: false,
            rewinds: false,
            word_takes: Duration::ZERO,
            word_go: None,
            chat_template: Ok(None),
            chat_format: false,
            never_thinks: false,
            next_ctx_device_bytes: None,
            ctx_device_bytes: HashMap::new(),
            create_n_ctx: Vec::new(),
            create_kv: Vec::new(),
            quantized_kv: false,
            token_log: false,
            fail_next_load: None,
            fail_next_save: None,
            fail_next_prefill: None,
            image_format: "fake".to_string(),
            image_files: false,
            streams: false,
            weights_elsewhere: false,
            contexts_fail: None,
            reload_recovers: false,
            gone: HashSet::new(),
        }
    }

    /// Makes every context that exists now behave like a session whose
    /// engine died: calls on it fail with [`SESSION_GONE`] and
    /// [`Substrate::context_alive`] says no. Contexts created later work. A
    /// token log is not in the engine, so it stays.
    pub fn lose_contexts(&mut self) {
        self.gone.extend(self.contexts.keys());
        if !self.token_log {
            self.history.clear();
        }
    }

    fn check_gone(&self, c: CtxHandle) -> Result<(), String> {
        if self.gone.contains(&c) {
            Err(format!("{SESSION_GONE}: context {c}"))
        } else {
            Ok(())
        }
    }

    /// Makes the next `load_state` fail with `SubstrateError::State(msg)` and
    /// leave the context partial, the way llama.cpp does — e.g. a message
    /// carrying `STATE_SIZE_MISMATCH` to drive the invalidated-image path.
    pub fn fail_next_load_state(&mut self, msg: &str) {
        self.fail_next_load = Some(msg.to_string());
    }

    /// Makes the next `save_state` fail with `SubstrateError::State(msg)`.
    /// The context itself stays as it was.
    pub fn fail_next_save_state(&mut self, msg: &str) {
        self.fail_next_save = Some(msg.to_string());
    }

    /// Makes the next `prefill_tokens` fail with `SubstrateError::State(msg)`.
    pub fn fail_next_prefill(&mut self, msg: &str) {
        self.fail_next_prefill = Some(msg.to_string());
    }

    /// What [`Substrate::image_format`] answers.
    pub fn set_image_format(&mut self, format: &str) {
        self.image_format = format.to_string();
    }

    /// Makes this fake write its images to files itself, the way Basalt does.
    pub fn save_images_to_files(&mut self) {
        self.image_files = true;
    }

    /// Makes [`Substrate::stream_state_to`] write a file, the way llama.cpp
    /// does, while `save_state` still hands over the bytes.
    pub fn stream_images(&mut self) {
        self.streams = true;
    }

    /// Makes [`Substrate::weights_in_process`] say no, the way Basalt does.
    pub fn run_weights_elsewhere(&mut self) {
        self.weights_elsewhere = true;
    }

    /// Makes every new context fail, the way a card left short of memory
    /// does. With `curable`, loading a model ends it; without, nothing does.
    pub fn fail_contexts_until_reload(&mut self, curable: bool) {
        self.contexts_fail = Some(curable);
    }

    /// What [`Substrate::reload_recovers_contexts`] answers.
    pub fn set_reload_recovers_contexts(&mut self, recovers: bool) {
        self.reload_recovers = recovers;
    }

    /// Makes this fake keep a token log, the way the llama backend does: a
    /// context's "tokens" are the bytes of its accumulated history, one token
    /// per byte. Off by default, so the cold-start paths every existing test
    /// pins stay cold.
    pub fn enable_token_log(&mut self, on: bool) {
        self.token_log = on;
    }

    /// Lets this fake build `Q8_0` KV caches, the way the llama backend can.
    pub fn allow_quantized_kv(&mut self, allow: bool) {
        self.quantized_kv = allow;
    }

    /// The KV type of every context created, in call order.
    pub fn create_kv(&self) -> &[KvCacheType] {
        &self.create_kv
    }

    /// Makes every context created after this call report `bytes` as its
    /// measured device footprint. `None` turns measurement back off.
    pub fn script_context_device_bytes(&mut self, bytes: Option<u64>) {
        self.next_ctx_device_bytes = bytes;
    }

    /// Every `n_ctx` passed to [`Substrate::create_context`], in call order.
    pub fn create_n_ctx(&self) -> &[u32] {
        &self.create_n_ctx
    }

    /// Whether models have a format of their own for
    /// [`Substrate::format_chat`]: `<role>content</role>`. With thinking, the
    /// prompt ends in `<think>`, or in nothing more ([`Self::never_think`]).
    pub fn set_chat_format(&mut self, has: bool) {
        self.chat_format = has;
    }

    /// Gives this fake's chat format no way to open the thinking.
    pub fn never_think(&mut self) {
        self.never_thinks = true;
    }

    /// Makes this fake a substrate with a chat template: `Ok(prompt)` is
    /// rendered for every request, `Err(reason)` refuses every request.
    pub fn script_chat_template(&mut self, rendered: Result<&str, &str>) {
        self.chat_template = rendered
            .map(|prompt| Some(prompt.to_string()))
            .map_err(str::to_string);
    }

    /// Queue a reply to be returned by the next [`Substrate::infer`] call.
    /// Replies are served FIFO across the whole fake, regardless of context.
    pub fn script_reply(&mut self, r: Reply) {
        self.scripted_replies.push_back(r);
    }

    /// Makes [`Substrate::count_tokens`] answer `len / bytes_per_token`
    /// for every model, standing in for a real tokenizer. `None` (the
    /// default) answers `None`, as a substrate with no tokenizer does.
    pub fn set_token_count(&mut self, bytes_per_token: Option<u32>) {
        self.bytes_per_token = bytes_per_token;
    }

    /// Makes [`Substrate::control_tokens`] answer `tokens` for every model,
    /// standing in for a vocabulary.
    pub fn set_control_tokens(&mut self, tokens: Vec<String>) {
        self.control_tokens = tokens;
    }

    /// Makes [`Substrate::user_defined_tokens`] answer `tokens` for every
    /// model.
    pub fn set_user_defined_tokens(&mut self, tokens: Vec<String>) {
        self.user_defined_tokens = tokens;
    }

    /// Makes a reply take `takes` for each of its words.
    pub fn set_word_takes(&mut self, takes: Duration) {
        self.word_takes = takes;
    }

    /// Makes a reply wait after each of its words until the sender says to go
    /// on, or is dropped. A test that must see a word before the next one is
    /// made then needs no clock.
    pub fn hold_words(&mut self) -> Sender<()> {
        let (go, word_go) = channel();
        self.word_go = Some(word_go);
        go
    }

    /// Drops every reply still scripted, so a test can replace a fixture's
    /// generic replies with its own.
    pub fn clear_script(&mut self) {
        self.scripted_replies.clear();
    }

    /// Every call made so far, in order (e.g. `"load_model"`, `"infer:c1"`).
    pub fn calls(&self) -> &[String] {
        &self.calls
    }

    /// Every `n_gpu_layers` value passed to [`Substrate::load_model`], in
    /// call order — index-aligned with the `"load_model"` entries in
    /// [`Self::calls`].
    pub fn load_n_gpu_layers(&self) -> &[u32] {
        &self.load_n_gpu_layers
    }

    /// Every `stop` value passed to [`Substrate::infer`], in call order —
    /// index-aligned with the `"infer:cN"` entries in [`Self::calls`].
    pub fn infer_stops(&self) -> &[Option<String>] {
        &self.infer_stops
    }

    /// The sampling each infer was asked for, in order.
    pub fn infer_sampling(&self) -> &[Option<Sampling>] {
        &self.infer_sampling
    }

    /// Makes [`Substrate::samples`] answer `samples`.
    pub fn set_samples(&mut self, samples: bool) {
        self.samples = samples;
    }

    /// The grammar each infer was given, in order.
    pub fn infer_grammars(&self) -> &[Option<String>] {
        &self.infer_grammars
    }

    /// What [`Substrate::json_grammar`] answers, with the schema put in the
    /// place of `{}`.
    pub fn set_json_grammar(&mut self, answer: Option<Result<String, String>>) {
        self.json_grammar = answer;
    }

    /// Whether this fake takes prompts that replace what a context holds
    /// ([`InferOptions::replaces_from`]), counting a byte as a token, and
    /// whether it `rewinds`: reads only what differs, the way llama.cpp does,
    /// where Basalt reads all of it again. Needs the token log.
    pub fn set_replaces(&mut self, replaces: bool, rewinds: bool) {
        self.replaces = replaces;
        self.rewinds = rewinds;
    }

    /// The accumulated prompt history for context `c`, if it is currently
    /// known (created and not yet destroyed).
    pub fn ctx_history(&self, c: CtxHandle) -> Option<&str> {
        self.history.get(&c).map(String::as_str)
    }

    fn log(&mut self, call: impl Into<String>) {
        self.calls.push(call.into());
    }
}

/// How many bytes both texts begin with.
fn common(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count()
}

impl Default for FakeSubstrate {
    fn default() -> Self {
        Self::new()
    }
}

impl Substrate for FakeSubstrate {
    fn close(&mut self) {
        self.calls.push("close".to_string());
    }

    fn load_model(
        &mut self,
        _path: &std::path::Path,
        n_gpu_layers: u32,
    ) -> Result<ModelHandle, SubstrateError> {
        self.log("load_model");
        self.load_n_gpu_layers.push(n_gpu_layers);
        if self.contexts_fail == Some(true) {
            self.contexts_fail = None;
        }
        self.next_model_handle += 1;
        let handle = self.next_model_handle;
        self.models.insert(handle);
        Ok(handle)
    }

    fn unload_model(&mut self, m: ModelHandle) -> Result<(), SubstrateError> {
        self.log(format!("unload_model:m{m}"));
        if !self.models.remove(&m) {
            return Err(SubstrateError::ModelLoad(format!(
                "unknown model handle {m}"
            )));
        }
        Ok(())
    }

    fn create_context(&mut self, m: ModelHandle, n_ctx: u32) -> Result<CtxHandle, SubstrateError> {
        self.create_context_with(m, n_ctx, KvCacheType::F16)
    }

    fn supports_kv_cache_type(&self, kv: KvCacheType) -> bool {
        kv == KvCacheType::F16 || self.quantized_kv
    }

    fn reload_recovers_contexts(&self) -> bool {
        self.reload_recovers
    }

    fn create_context_with(
        &mut self,
        m: ModelHandle,
        n_ctx: u32,
        kv: KvCacheType,
    ) -> Result<CtxHandle, SubstrateError> {
        if !self.supports_kv_cache_type(kv) {
            return Err(SubstrateError::Context(format!(
                "this substrate cannot store a {} KV cache",
                kv.as_str()
            )));
        }
        if !self.models.contains(&m) {
            return Err(SubstrateError::Context(format!("unknown model handle {m}")));
        }
        if self.contexts_fail.is_some() {
            return Err(SubstrateError::Context("out of device memory".to_string()));
        }
        self.next_ctx_handle += 1;
        let handle = self.next_ctx_handle;
        self.log(format!("create_context:c{handle}"));
        self.create_n_ctx.push(n_ctx);
        self.create_kv.push(kv);
        if let Some(bytes) = self.next_ctx_device_bytes {
            self.ctx_device_bytes.insert(handle, bytes);
        }
        self.contexts.insert(handle, m);
        self.history.insert(handle, String::new());
        Ok(handle)
    }

    fn destroy_context(&mut self, c: CtxHandle) -> Result<(), SubstrateError> {
        self.log(format!("destroy_context:c{c}"));
        if self.contexts.remove(&c).is_none() {
            return Err(SubstrateError::Context(format!(
                "unknown context handle {c}"
            )));
        }
        self.history.remove(&c);
        self.ctx_device_bytes.remove(&c);
        Ok(())
    }

    fn weights_in_process(&self) -> bool {
        !self.weights_elsewhere
    }

    fn context_alive(&mut self, c: CtxHandle) -> bool {
        self.check_gone(c).is_ok()
    }

    fn samples(&self) -> bool {
        self.samples
    }

    fn json_grammar(&self, schema: &str) -> Option<Result<String, String>> {
        let answer = self.json_grammar.clone()?;
        Some(answer.map(|grammar| grammar.replace("{}", schema)))
    }

    /// The reply is said a word at a time, and the stop flag is looked at
    /// before each, the way a real engine does with tokens.
    fn infer_with(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        mut opts: InferOptions<'_>,
    ) -> Result<Reply, SubstrateError> {
        self.log(format!("infer:c{c}"));
        self.infer_stops.push(opts.stop.map(str::to_string));
        self.infer_sampling.push(opts.sampling.cloned());
        self.infer_grammars.push(opts.grammar.map(str::to_string));
        self.check_gone(c).map_err(SubstrateError::Infer)?;
        if !self.contexts.contains_key(&c) {
            return Err(SubstrateError::Context(format!(
                "unknown context handle {c}"
            )));
        }
        let mut reply = self
            .scripted_replies
            .pop_front()
            .ok_or_else(|| SubstrateError::Infer("script exhausted".to_string()))?;
        // Envelope-v3 (protocol §11): apply the same truncate-at-first-
        // occurrence-inclusive semantics `LlamaSubstrate` applies to a real
        // generation loop, so a GPU-free test can exercise real truncation
        // behavior against a scripted reply rather than trusting the script
        // writer to have pre-truncated it by hand.
        if let Some(stop) = opts.stop {
            if let Some(idx) = reply.text.find(stop) {
                reply.text.truncate(idx + stop.len());
            }
        }
        if opts.plain_chat && reply.completion_tokens == Some(0) {
            return Err(SubstrateError::NoReply);
        }
        for word in reply.text.split_inclusive(' ') {
            if opts.is_stopped() {
                return Err(SubstrateError::Stopped);
            }
            opts.say(word);
            std::thread::sleep(self.word_takes);
            if let Some(go) = &self.word_go {
                let _ = go.recv();
            }
        }
        if opts.is_stopped() {
            return Err(SubstrateError::Stopped);
        }
        let entry = self.history.entry(c).or_default();
        let replaced = opts
            .replaces_from
            .filter(|_| self.replaces)
            .map(|from| entry.split_off(from.min(entry.len())));
        // As on llama.cpp, no reply is fed its end.
        let after_reply = opts.after_reply.filter(|_| !entry.is_empty());
        let prompt = after_reply.unwrap_or(prompt);
        if entry.is_empty() {
            entry.push_str(prompt);
        } else {
            entry.push('\n');
            entry.push_str(prompt);
        }
        if self.rewinds {
            let was = replaced.unwrap_or_default();
            let now = &entry[entry.len() - prompt.len()..];
            let was = was.strip_prefix('\n').unwrap_or(&was);
            opts.say_reused(common(was, now));
        }
        Ok(reply)
    }

    fn can_replace(&self) -> bool {
        self.replaces
    }

    fn shared_prefix(&self, c: CtxHandle, prompt: &str) -> Option<SharedPrefix> {
        let held = self.history.get(&c).filter(|_| self.rewinds)?;
        Some(SharedPrefix {
            shared: common(held, prompt),
            held: held.len(),
            prompt: prompt.len(),
        })
    }

    fn shared_prefix_of(
        &self,
        _m: ModelHandle,
        held: &[i32],
        prompt: &str,
    ) -> Option<SharedPrefix> {
        let same = held.iter().zip(prompt.bytes());
        self.rewinds.then(|| SharedPrefix {
            shared: same.take_while(|(a, b)| **a == i32::from(*b)).count(),
            held: held.len(),
            prompt: prompt.len(),
        })
    }

    fn render_chat(
        &mut self,
        _turns: &[ChatTurn<'_>],
        _thinking: bool,
    ) -> Result<Option<String>, SubstrateError> {
        self.chat_template.clone().map_err(SubstrateError::Template)
    }

    fn format_chat(
        &self,
        _m: ModelHandle,
        turns: &[ChatTurn<'_>],
        thinking: bool,
    ) -> Option<ChatPrompt> {
        let turn = |t: &ChatTurn<'_>| format!("<{0}>{1}</{0}>", t.role, t.content);
        let mut text = turns.iter().map(turn).collect::<String>() + "<assistant>";
        if thinking && !self.never_thinks {
            text.push_str("<think>");
        }
        self.chat_format.then(|| ChatPrompt {
            after_reply: Some(format!("</assistant>{text}")),
            text,
        })
    }

    fn control_tokens(&self, _m: ModelHandle) -> Vec<String> {
        self.control_tokens.clone()
    }

    fn user_defined_tokens(&self, _m: ModelHandle) -> Vec<String> {
        self.user_defined_tokens.clone()
    }

    fn count_tokens(&self, _m: ModelHandle, text: &str) -> Result<Option<u32>, SubstrateError> {
        Ok(self.bytes_per_token.map(|per| {
            let per = per.max(1) as usize;
            u32::try_from(text.len() / per).unwrap_or(u32::MAX)
        }))
    }

    fn save_state(&mut self, c: CtxHandle) -> Result<Vec<u8>, SubstrateError> {
        self.log(format!("save_state:c{c}"));
        self.check_gone(c).map_err(SubstrateError::State)?;
        if let Some(msg) = self.fail_next_save.take() {
            return Err(SubstrateError::State(msg));
        }
        let history = self
            .history
            .get(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        Ok(history.clone().into_bytes())
    }

    fn save_state_to(
        &mut self,
        c: CtxHandle,
        path: &std::path::Path,
    ) -> Result<Option<u64>, SubstrateError> {
        if !self.image_files {
            return Ok(None);
        }
        let bytes = self.save_state(c)?;
        std::fs::write(path, &bytes).map_err(|e| SubstrateError::State(e.to_string()))?;
        Ok(Some(bytes.len() as u64))
    }

    fn stream_state_to(
        &mut self,
        c: CtxHandle,
        path: &std::path::Path,
    ) -> Result<Option<u64>, SubstrateError> {
        if !self.streams {
            return self.save_state_to(c, path);
        }
        self.log(format!("stream_state:c{c}"));
        if let Some(msg) = self.fail_next_save.take() {
            return Err(SubstrateError::State(msg));
        }
        let history = self.history.get(&c);
        let held = history
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        std::fs::write(path, held).map_err(|e| SubstrateError::State(e.to_string()))?;
        Ok(Some(held.len() as u64))
    }

    fn load_state(&mut self, c: CtxHandle, bytes: &[u8]) -> Result<(), SubstrateError> {
        self.log(format!("load_state:c{c}"));
        if !self.contexts.contains_key(&c) {
            return Err(SubstrateError::Context(format!(
                "unknown context handle {c}"
            )));
        }
        if let Some(msg) = self.fail_next_load.take() {
            self.history.insert(c, "<partial>".to_string());
            return Err(SubstrateError::State(msg));
        }
        let restored = String::from_utf8(bytes.to_vec())
            .map_err(|e| SubstrateError::State(format!("invalid state bytes: {e}")))?;
        self.history.insert(c, restored);
        Ok(())
    }

    fn image_format(&self) -> String {
        self.image_format.clone()
    }

    fn context_device_bytes(&self, c: CtxHandle) -> Option<u64> {
        self.ctx_device_bytes.get(&c).copied()
    }

    fn context_tokens(&self, c: CtxHandle) -> Option<Vec<i32>> {
        if !self.token_log {
            return None;
        }
        self.history
            .get(&c)
            .map(|h| h.bytes().map(i32::from).collect())
    }

    /// Checks the log against the history `load_state` restored, the way the
    /// llama backend checks its length against the restored positions.
    fn adopt_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<(), SubstrateError> {
        if !self.token_log {
            return Ok(());
        }
        let restored: Vec<i32> = self
            .history
            .get(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?
            .bytes()
            .map(i32::from)
            .collect();
        if restored != tokens {
            return Err(SubstrateError::State(format!(
                "token log of {} tokens does not match the {} restored",
                tokens.len(),
                restored.len()
            )));
        }
        Ok(())
    }

    fn prefill_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<bool, SubstrateError> {
        if !self.token_log {
            return Ok(false);
        }
        self.log(format!("prefill:c{c}"));
        self.check_gone(c).map_err(SubstrateError::State)?;
        if let Some(msg) = self.fail_next_prefill.take() {
            return Err(SubstrateError::State(msg));
        }
        let history = self
            .history
            .get_mut(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        if !history.is_empty() {
            return Err(SubstrateError::State(
                "re-prefill needs an empty context".to_string(),
            ));
        }
        let bytes: Vec<u8> = tokens
            .iter()
            .map(|&t| u8::try_from(t).unwrap_or(b'?'))
            .collect();
        *history = String::from_utf8_lossy(&bytes).into_owned();
        Ok(true)
    }
}
