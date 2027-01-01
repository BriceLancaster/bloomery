//! Native Basalt substrate: one `basalt serve` process, HTTP `/v1/native/*`.
//!
//! Compiled only under the `basalt` feature. The pager still sees the same
//! [`Substrate`] trait as llama.cpp: load, context, infer, save, restore.
//! A saved session is a file: Basalt writes it itself where both share a
//! folder, and otherwise its bytes travel as `application/octet-stream`
//! (`image`). A restore rejection
//! whose body contains `size mismatch` is surfaced with
//! [`STATE_SIZE_MISMATCH`]; a context overflow is surfaced with
//! [`WINDOW_EXCEEDED`].
//!
//! **A lost session is reported, never replaced.** A Basalt session lives in
//! the engine process, so it is gone after an engine crash or a GPU swap. An
//! infer or a save on it answers [`SESSION_GONE`], and what to tell the agent
//! is the pager's decision. Only [`Substrate::load_state`] opens a new
//! session by itself: the image it is about to load is the whole memory.
//!
//! **The tokens of a session are kept here too** (`tokens`), where Basalt
//! tells them: they outlive the engine, and a new session can read them.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use crate::defuse::defuse_control_tokens;
use crate::{
    ChatTurn, CtxHandle, InferOptions, ModelHandle, Reply, Substrate, SubstrateError, SESSION_GONE,
    STATE_SIZE_MISMATCH, WINDOW_EXCEEDED,
};

mod image;
mod owner;
mod reply;
mod tokens;

/// How the substrate reaches Basalt.
#[derive(Debug, Clone)]
pub struct BasaltConfig {
    /// Attach to an already-running server. When set, nothing is spawned.
    pub base_url: Option<String>,
    pub bin: PathBuf,
    pub host: String,
    pub port: u16,
    pub kv: String,
    pub max_context: u32,
    pub conversation_cache_mib: u64,
    pub ready_wait: Duration,
    /// How long a reply, save or load may show no sign of life. A Basalt
    /// that answers a reply whole gives none until it is finished.
    pub reply_wait: Duration,
    /// Name sent to `/v1/native/geometry` and session create. Empty uses the pack stem.
    pub model: String,
    /// `--ple-io` mode, for example `direct`. Omitted when unset.
    pub ple_io: Option<String>,
    /// `--max-running` slot count. Omitted when unset.
    pub max_running: Option<u32>,
    /// Extra `basalt serve` flags appended after the known options.
    pub extra_args: Vec<String>,
}

impl Default for BasaltConfig {
    fn default() -> Self {
        Self {
            base_url: None,
            bin: PathBuf::from("basalt"),
            host: "127.0.0.1".into(),
            port: 8082,
            kv: "int8".into(),
            max_context: 8192,
            conversation_cache_mib: 0,
            ready_wait: Duration::from_secs(180),
            reply_wait: Duration::from_secs(900),
            model: String::new(),
            ple_io: None,
            max_running: None,
            extra_args: Vec::new(),
        }
    }
}

/// Measured geometry from `GET /v1/native/geometry`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct NativeGeometry {
    /// The folder on Basalt's machine where it saves a session under a name
    /// and loads it back. A Basalt without one sends images over HTTP only.
    #[serde(default)]
    pub state_dir: Option<PathBuf>,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub training_ctx: u32,
    #[serde(default)]
    pub attention_layers: u32,
    #[serde(default)]
    pub gdn_layers: u32,
    #[serde(default)]
    pub kv_heads: u32,
    #[serde(default)]
    pub head_dim: u32,
    #[serde(default)]
    pub kv_format: String,
    pub kv_bytes_per_token: u64,
    pub running_bytes: u64,
    #[serde(default)]
    pub weights_vram_bytes: u64,
    #[serde(default)]
    pub weights_ram_bytes: u64,
    /// How many sessions the engine keeps at once. A Basalt that does not
    /// say so in its geometry says it on `/props`.
    #[serde(default)]
    pub slots: Option<u32>,
    /// The largest context a session can be created with, likewise.
    #[serde(default)]
    pub window: Option<u32>,
    /// What an infer can do besides a whole greedy reply. A Basalt that says
    /// nothing here ignores the fields it does not know.
    #[serde(default)]
    pub infer: Vec<String>,
    /// Basalt's version, as `/props` tells it.
    #[serde(skip)]
    pub build: Option<String>,
}

/// The parts of `GET /props` that [`NativeGeometry`] falls back on.
#[derive(Debug, Deserialize)]
struct Props {
    total_slots: Option<u32>,
    default_generation_settings: Option<PropsSettings>,
    build_info: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PropsSettings {
    n_ctx: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct SessionCreated {
    session_id: String,
}

#[derive(Debug, Deserialize)]
struct TemplateReply {
    prompt: String,
}

struct ModelSlot {
    path: PathBuf,
    name: String,
}

struct CtxSlot {
    model: ModelHandle,
    session_id: String,
    n_ctx: u32,
    /// Every token the session holds, in order; see [`tokens`].
    tokens: Option<Vec<i32>>,
}

/// HTTP-backed [`Substrate`] for a Basalt server that speaks `/v1/native/*`.
pub struct BasaltSubstrate {
    cfg: BasaltConfig,
    child: Option<Child>,
    models: HashMap<ModelHandle, ModelSlot>,
    ctxs: HashMap<CtxHandle, CtxSlot>,
    next_handle: u64,
    geometry: Option<NativeGeometry>,
    /// Sessions whose drop did not get through, by server-side id. They hold
    /// a Basalt slot, so they are dropped again before the next create.
    undropped: Vec<String>,
}

/// Why a call on a session got no usable answer.
enum SessionFault {
    /// Basalt no longer has the session, or no longer has an engine.
    Gone(String),
    /// Anything else. The session may be fine.
    Io(String),
}

impl BasaltSubstrate {
    pub fn new(cfg: BasaltConfig) -> Self {
        Self {
            cfg,
            child: None,
            models: HashMap::new(),
            ctxs: HashMap::new(),
            next_handle: 0,
            geometry: None,
            undropped: Vec::new(),
        }
    }

    /// Last geometry read from the server, if a model has been loaded.
    pub fn geometry(&self) -> Option<&NativeGeometry> {
        self.geometry.as_ref()
    }

    /// PID of the child this substrate spawned, if it started Basalt itself.
    pub fn child_pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Port Basalt listens on: the configured port, or the `base_url` port.
    pub fn listen_port(&self) -> u16 {
        if self.cfg.base_url.is_some() {
            parse_origin(&self.origin())
                .map(|(_, port)| port)
                .unwrap_or(self.cfg.port)
        } else {
            self.cfg.port
        }
    }

    /// Argv passed to `basalt serve`, excluding the binary itself.
    pub fn serve_args(cfg: &BasaltConfig, model_path: &Path) -> Vec<String> {
        let mut args = vec![
            "serve".to_string(),
            model_path.display().to_string(),
            "--host".to_string(),
            cfg.host.clone(),
            "--port".to_string(),
            cfg.port.to_string(),
            "--kv".to_string(),
            cfg.kv.clone(),
            "--max-context".to_string(),
            cfg.max_context.to_string(),
            "--conversation-cache-mib".to_string(),
            cfg.conversation_cache_mib.to_string(),
        ];
        if let Some(ple_io) = &cfg.ple_io {
            args.push("--ple-io".to_string());
            args.push(ple_io.clone());
        }
        if let Some(max_running) = cfg.max_running {
            args.push("--max-running".to_string());
            args.push(max_running.to_string());
        }
        args.extend(cfg.extra_args.iter().cloned());
        args
    }

    /// Starts or attaches, waits for `/health`, and reads geometry.
    pub fn prepare(
        &mut self,
        model_path: &Path,
        model_name: &str,
    ) -> Result<NativeGeometry, SubstrateError> {
        self.ensure_server(model_path)?;
        self.wait_healthy()?;
        let mut geo = self.fetch_geometry(model_name)?;
        self.fill_limits(&mut geo);
        if geo.kv_bytes_per_token == 0 {
            return Err(SubstrateError::ModelLoad(
                "native geometry reported kv_bytes_per_token 0".into(),
            ));
        }
        self.geometry = Some(geo.clone());
        Ok(geo)
    }

    fn mint(&mut self) -> u64 {
        self.next_handle += 1;
        self.next_handle
    }

    fn origin(&self) -> String {
        if let Some(url) = &self.cfg.base_url {
            url.trim_end_matches('/')
                .trim_end_matches("/v1")
                .to_string()
        } else {
            format!("http://{}:{}", self.cfg.host, self.cfg.port)
        }
    }

    fn ensure_server(&mut self, model_path: &Path) -> Result<(), SubstrateError> {
        if self.cfg.base_url.is_some() {
            return Ok(());
        }
        if self.child.is_some() {
            return Ok(());
        }
        let child = Command::new(&self.cfg.bin)
            .args(Self::serve_args(&self.cfg, model_path))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| {
                SubstrateError::ModelLoad(format!(
                    "failed to start {}: {e}",
                    self.cfg.bin.display()
                ))
            })?;
        self.child = Some(child);
        Ok(())
    }

    fn wait_healthy(&self) -> Result<(), SubstrateError> {
        let deadline = Instant::now() + self.cfg.ready_wait;
        let origin = self.origin();
        loop {
            if let Ok((200, body)) = http_json("GET", &origin, "/health", None) {
                if health_loaded(&body) {
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                return Err(SubstrateError::ModelLoad(format!(
                    "Basalt at {origin} did not become ready"
                )));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn fetch_geometry(&self, model_name: &str) -> Result<NativeGeometry, SubstrateError> {
        let path = format!("/v1/native/geometry?model={model_name}");
        let (status, body) =
            http_json("GET", &self.origin(), &path, None).map_err(SubstrateError::ModelLoad)?;
        if status != 200 {
            return Err(SubstrateError::ModelLoad(format!(
                "geometry HTTP {status}: {body}"
            )));
        }
        serde_json::from_str(&body)
            .map_err(|e| SubstrateError::ModelLoad(format!("geometry JSON: {e}: {body}")))
    }

    /// Completes a geometry without slots or window from `/props`, and then
    /// from the flags this process started the engine with. Whatever is
    /// still unknown stays `None`. A zero is Basalt's "not known yet".
    fn fill_limits(&self, geo: &mut NativeGeometry) {
        let props = http_json("GET", &self.origin(), "/props", None)
            .ok()
            .filter(|(status, _)| *status == 200)
            .and_then(|(_, body)| serde_json::from_str::<Props>(&body).ok());
        let (slots, window) = match props {
            Some(p) => {
                geo.build = p.build_info;
                (
                    p.total_slots,
                    p.default_generation_settings.and_then(|s| s.n_ctx),
                )
            }
            None => (None, None),
        };
        // Flags say nothing about an engine that was already running.
        let started_here = self.child.is_some();
        let known = |n: &u32| *n > 0;
        geo.slots = (geo.slots.filter(known))
            .or(slots.filter(known))
            .or(self.cfg.max_running.filter(|_| started_here));
        geo.window = (geo.window.filter(known))
            .or(window.filter(known))
            .or(Some(self.cfg.max_context).filter(|_| started_here));
    }

    fn ctx(&self, c: CtxHandle) -> Result<&CtxSlot, SubstrateError> {
        self.ctxs
            .get(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))
    }

    /// One request to the session `session_id`. `suffix` is the part of the
    /// path after the id (`"/infer"`, `"/state"` or nothing).
    ///
    /// A status Basalt answers for any other reason comes back as `Ok` for
    /// the caller to classify.
    fn session_call(
        &self,
        method: &str,
        session_id: &str,
        suffix: &str,
        body: Option<&[u8]>,
        content_type: Option<&str>,
    ) -> Result<(u16, Vec<u8>), SessionFault> {
        let path = format!("/v1/native/sessions/{session_id}{suffix}");
        let wait = if suffix.is_empty() {
            CONTROL_WAIT
        } else {
            self.cfg.reply_wait
        };
        session_answer(http_bytes(
            method,
            &self.origin(),
            &path,
            body,
            content_type,
            wait,
        ))
    }

    /// Drops `session_id` in Basalt. A session that is already gone counts
    /// as dropped; the error says what kept a live one from being dropped.
    fn drop_session(&self, session_id: &str) -> Result<(), String> {
        match self.session_call("DELETE", session_id, "", None, None) {
            Ok((200 | 204, _)) | Err(SessionFault::Gone(_)) => Ok(()),
            Ok((status, text)) => Err(format!(
                "HTTP {status}: {}",
                error_message(&String::from_utf8_lossy(&text))
            )),
            Err(SessionFault::Io(e)) => Err(e),
        }
    }

    fn stop_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Tries the drops that failed before once more, so their slots are free
    /// for the session about to be created.
    fn retry_undropped(&mut self) {
        let pending = std::mem::take(&mut self.undropped);
        for session_id in pending {
            if self.drop_session(&session_id).is_err() {
                self.undropped.push(session_id);
            }
        }
    }

    /// Opens a new Basalt session for `c`, whose old one is gone. Only for a
    /// caller that is about to load an image into it.
    fn recreate_session(&mut self, c: CtxHandle) -> Result<String, SubstrateError> {
        let (model, n_ctx) = {
            let slot = self.ctx(c)?;
            (slot.model, slot.n_ctx)
        };
        let name = self
            .models
            .get(&model)
            .ok_or_else(|| SubstrateError::ModelLoad(format!("unknown model handle {model}")))?
            .name
            .clone();
        let session_id = self.open_session(&name, n_ctx)?;
        if let Some(slot) = self.ctxs.get_mut(&c) {
            slot.session_id = session_id.clone();
        }
        Ok(session_id)
    }
}

impl Drop for BasaltSubstrate {
    fn drop(&mut self) {
        self.stop_child();
    }
}

impl Substrate for BasaltSubstrate {
    fn load_model(
        &mut self,
        path: &Path,
        _n_gpu_layers: u32,
    ) -> Result<ModelHandle, SubstrateError> {
        if let Some((handle, _)) = self.models.iter().find(|(_, m)| m.path == path) {
            return Ok(*handle);
        }
        let name = if self.cfg.model.is_empty() {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("basalt")
                .to_string()
        } else {
            self.cfg.model.clone()
        };
        self.prepare(path, &name)?;
        self.drop_orphans();
        self.sweep_shared();
        let handle = self.mint();
        self.models.insert(
            handle,
            ModelSlot {
                path: path.to_path_buf(),
                name,
            },
        );
        Ok(handle)
    }

    fn weights_in_process(&self) -> bool {
        false
    }

    /// Stops a Basalt this daemon started. One it only uses keeps running,
    /// so its sessions are dropped, up to the first that does not answer:
    /// the next daemon to start drops the rest.
    fn close(&mut self) {
        if self.child.is_some() {
            self.stop_child();
        } else {
            let _ = self
                .ctxs
                .values()
                .map(|slot| &slot.session_id)
                .chain(&self.undropped)
                .all(|session_id| self.drop_session(session_id).is_ok());
        }
        self.ctxs.clear();
        self.undropped.clear();
    }

    fn unload_model(&mut self, m: ModelHandle) -> Result<(), SubstrateError> {
        if self.models.remove(&m).is_none() {
            return Err(SubstrateError::ModelLoad(format!(
                "unknown model handle {m}"
            )));
        }
        self.ctxs.retain(|_, ctx| ctx.model != m);
        if self.models.is_empty() {
            self.stop_child();
            self.geometry = None;
        }
        Ok(())
    }

    fn create_context(&mut self, m: ModelHandle, n_ctx: u32) -> Result<CtxHandle, SubstrateError> {
        let model = self
            .models
            .get(&m)
            .ok_or_else(|| SubstrateError::ModelLoad(format!("unknown model handle {m}")))?
            .name
            .clone();
        self.retry_undropped();
        let session_id = self.open_session(&model, n_ctx)?;
        let handle = self.mint();
        let tokens = self.tells_tokens().then(Vec::new);
        self.ctxs.insert(
            handle,
            CtxSlot {
                model: m,
                session_id,
                n_ctx,
                tokens,
            },
        );
        Ok(handle)
    }

    /// Never fails on a known handle: an agent whose context cannot be
    /// destroyed could not be deleted either. A drop that did not get
    /// through is remembered and tried again before the next session opens.
    fn destroy_context(&mut self, c: CtxHandle) -> Result<(), SubstrateError> {
        let slot = self
            .ctxs
            .remove(&c)
            .ok_or_else(|| SubstrateError::Context(format!("unknown context handle {c}")))?;
        if let Err(e) = self.drop_session(&slot.session_id) {
            eprintln!(
                "bloomery-substrate: Basalt did not drop session {}: {e}; trying again before \
                 the next session",
                slot.session_id
            );
            self.undropped.push(slot.session_id);
        }
        Ok(())
    }

    /// Asks for more tokens than any window holds. Basalt looks the session
    /// up first and checks the window second, so the answer tells whether
    /// the session exists and nothing runs either way. Only a clear "gone"
    /// counts: a slow or confused server has lost nothing yet.
    fn context_alive(&mut self, c: CtxHandle) -> bool {
        let Some(slot) = self.ctxs.get(&c) else {
            return false;
        };
        let probe = json!({"prompt": "x", "max_tokens": i32::MAX, "temperature": 0}).to_string();
        !matches!(
            self.session_call(
                "POST",
                &slot.session_id,
                "/infer",
                Some(probe.as_bytes()),
                Some("application/json"),
            ),
            Err(SessionFault::Gone(_))
        )
    }

    fn samples(&self) -> bool {
        let can = |geo: &NativeGeometry| geo.infer.iter().any(|what| what == "sampling");
        self.geometry.as_ref().is_some_and(can)
    }

    /// Asks Basalt to stream. One that cannot answers whole, and then the
    /// text comes in one piece and a flag set meanwhile ends nothing.
    fn infer_with(
        &mut self,
        c: CtxHandle,
        prompt: &str,
        mut opts: InferOptions<'_>,
    ) -> Result<Reply, SubstrateError> {
        self.ctx(c)?;
        if opts.is_stopped() {
            return Err(SubstrateError::Stopped);
        }
        let started = Instant::now();
        if let Some(from) = opts.replaces_from {
            self.take_back(c, from)?;
        }
        let slot = self.ctx(c)?;
        let mut payload = json!({
            "prompt": prompt,
            "max_tokens": opts.max_tokens,
            "temperature": 0,
            "stream": true
        });
        if let Some(stop) = opts.stop {
            payload["stop"] = json!(stop);
        }
        if let Some(sampling) = opts.sampling {
            payload["temperature"] = json!(sampling.temperature);
            for (name, value) in [
                ("top_p", json!(sampling.top_p)),
                ("top_k", json!(sampling.top_k)),
                ("min_p", json!(sampling.min_p)),
                ("presence_penalty", json!(sampling.presence_penalty)),
                ("frequency_penalty", json!(sampling.frequency_penalty)),
                ("repetition_penalty", json!(sampling.repetition_penalty)),
                ("seed", json!(sampling.seed)),
            ] {
                if !value.is_null() {
                    payload[name] = value;
                }
            }
        }
        if slot.tokens.is_some() {
            payload["return_tokens"] = json!(true);
        }
        let reply = self.read_reply(&slot.session_id, &payload, &mut opts);
        let reply = self.log_turn(c, reply)?;
        Ok(Reply {
            text: reply.text,
            prompt_tokens: reply.prompt_tokens,
            completion_tokens: reply.completion_tokens,
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    /// Correct, and no faster: a session whose tokens are set reads them all
    /// again.
    fn can_replace(&self) -> bool {
        self.tells_tokens()
    }

    /// The switch is always sent, because Basalt thinks unless it is told not
    /// to: a reasoning block would spend the `max_tokens` of a caller who did
    /// not ask for one before the answer starts.
    fn render_chat(
        &mut self,
        turns: &[ChatTurn<'_>],
        thinking: bool,
    ) -> Result<Option<String>, SubstrateError> {
        let messages: Vec<_> = turns
            .iter()
            // Basalt does not expose its vocabulary, so the known shapes.
            .map(|t| json!({"role": t.role, "content": defuse_control_tokens(t.content, &[])}))
            .collect();
        let body = json!({"messages": messages, "enable_thinking": thinking}).to_string();
        let (status, text) = http_json("POST", &self.origin(), "/apply-template", Some(&body))
            .map_err(SubstrateError::Infer)?;
        match status {
            200 => serde_json::from_str::<TemplateReply>(&text)
                .map(|reply| Some(reply.prompt))
                .map_err(|e| SubstrateError::Infer(format!("template JSON: {e}"))),
            // A server without the endpoint still serves the plain format.
            404 => Ok(None),
            400 => Err(SubstrateError::Template(error_message(&text))),
            _ => Err(SubstrateError::Infer(format!(
                "apply-template HTTP {status}: {text}"
            ))),
        }
    }

    fn save_state(&mut self, c: CtxHandle) -> Result<Vec<u8>, SubstrateError> {
        let session_id = &self.ctx(c)?.session_id;
        let (status, bytes) = self
            .session_call("GET", session_id, "/state", None, None)
            .map_err(state_fault)?;
        if status != 200 {
            return Err(state_error(status, &bytes));
        }
        if bytes.is_empty() {
            return Err(SubstrateError::State(format!(
                "state {STATE_SIZE_MISMATCH} on save: image is empty"
            )));
        }
        Ok(bytes)
    }

    fn load_state(&mut self, c: CtxHandle, bytes: &[u8]) -> Result<(), SubstrateError> {
        if bytes.is_empty() {
            return Err(SubstrateError::State(format!(
                "state {STATE_SIZE_MISMATCH} on load: image is empty"
            )));
        }
        self.load_with(c, |s, session_id| {
            s.session_call(
                "PUT",
                session_id,
                "/state",
                Some(bytes),
                Some("application/octet-stream"),
            )
        })
    }

    fn save_state_to(&mut self, c: CtxHandle, path: &Path) -> Result<Option<u64>, SubstrateError> {
        let session_id = &self.ctx(c)?.session_id;
        self.save_image(c, session_id, path).map(Some)
    }

    fn load_state_from(&mut self, c: CtxHandle, path: &Path) -> Result<(), SubstrateError> {
        self.load_with(c, |s, session_id| s.load_image(c, session_id, path))
    }

    /// Basalt refuses an image of another pack, format or shape itself. The
    /// build is for what it cannot know about its own past.
    fn image_format(&self) -> String {
        let build = self.geometry.as_ref().and_then(|geo| geo.build.clone());
        build.unwrap_or_else(|| "basalt".to_string())
    }

    fn context_tokens(&self, c: CtxHandle) -> Option<Vec<i32>> {
        self.ctxs.get(&c)?.tokens.clone()
    }

    fn adopt_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<(), SubstrateError> {
        self.adopt(c, tokens)
    }

    fn prefill_tokens(&mut self, c: CtxHandle, tokens: &[i32]) -> Result<bool, SubstrateError> {
        self.give_tokens(c, tokens)
    }
}

impl BasaltSubstrate {
    /// Loads an image with `put`, in a new session where the old one is gone.
    fn load_with(
        &mut self,
        c: CtxHandle,
        put: impl Fn(&Self, &str) -> Result<(u16, Vec<u8>), SessionFault>,
    ) -> Result<(), SubstrateError> {
        let session_id = self.ctx(c)?.session_id.clone();
        // An image does not say which tokens are in it; [`Self::adopt`] does.
        if let Some(slot) = self.ctxs.get_mut(&c) {
            slot.tokens = None;
        }
        let result = match put(self, &session_id) {
            Err(SessionFault::Gone(_)) => {
                let session_id = self
                    .recreate_session(c)
                    .map_err(|e| SubstrateError::State(format!("{SESSION_GONE}: {e:?}")))?;
                put(self, &session_id)
            }
            other => other,
        };
        let (status, body) = result.map_err(state_fault)?;
        if status != 200 && status != 204 {
            return Err(state_error(status, &body));
        }
        Ok(())
    }
}

/// Tells an answer that the session is gone from every other one.
fn session_answer(answer: Result<(u16, Vec<u8>), String>) -> Result<(u16, Vec<u8>), SessionFault> {
    let (status, bytes) = answer.map_err(|e| {
        if e.contains(NOT_LISTENING) {
            SessionFault::Gone(e)
        } else {
            SessionFault::Io(e)
        }
    })?;
    // The success path of a save is an image of up to gigabytes: only
    // the answer to a refused call is text.
    if status != 200 && status != 204 {
        let text = String::from_utf8_lossy(&bytes);
        if session_missing(status, &text) {
            return Err(SessionFault::Gone(format!(
                "HTTP {status}: {}",
                error_message(&text)
            )));
        }
    }
    Ok((status, bytes))
}

fn state_fault(fault: SessionFault) -> SubstrateError {
    match fault {
        SessionFault::Gone(e) => SubstrateError::State(format!("{SESSION_GONE}: {e}")),
        SessionFault::Io(e) => SubstrateError::State(e),
    }
}

/// The message inside Basalt's JSON error envelope, or the body as it came.
fn error_message(body: &str) -> String {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| body.to_string())
}

/// Marks a connection that was refused: no Basalt process is listening, so
/// no session of it can still exist.
const NOT_LISTENING: &str = "nothing is listening";

/// Whether an answer to a session request says that the session is gone.
///
/// Live Basalt answers 500 `unknown native session` for a session its engine
/// does not have, so the wording counts as much as the status. A 503 on a
/// session request means that there is no engine: it died, or no model is
/// loaded. Its sessions went with it.
fn session_missing(status: u16, text: &str) -> bool {
    matches!(status, 404 | 410 | 503)
        || [
            "unknown native session",
            "unknown session",
            "session not found",
            SESSION_GONE,
        ]
        .iter()
        .any(|gone| text.contains(gone))
}

/// Classifies a refused infer. Basalt's own wording for a prompt that does
/// not fit is `WINDOW_EXCEEDED context_overflow ...`, under a 400 or a 500.
fn infer_error(status: u16, text: &str) -> SubstrateError {
    let lower = text.to_ascii_lowercase();
    let too_large = status == 413
        || [
            WINDOW_EXCEEDED,
            "window_exceeded",
            "context_overflow",
            "context overflow",
            "too large",
        ]
        .iter()
        .any(|refusal| lower.contains(refusal));
    if too_large {
        // `prompt` is the whole conversation, cached tokens included.
        let count = |key: &str| -> Option<u64> {
            let (_, rest) = text.split_once(key)?;
            rest.split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        };
        let needed = count("prompt=")
            .and_then(|prompt| Some(prompt.saturating_add(count("max_new=")?)))
            .map(|needed| format!("{needed} tokens "))
            .unwrap_or_default();
        SubstrateError::Infer(format!("{needed}{WINDOW_EXCEEDED}: HTTP {status}: {text}"))
    } else {
        SubstrateError::Infer(format!("HTTP {status}: {text}"))
    }
}

fn state_error(status: u16, body: &[u8]) -> SubstrateError {
    let text = String::from_utf8_lossy(body);
    if status == 409 || text.contains(STATE_SIZE_MISMATCH) {
        SubstrateError::State(format!(
            "state {STATE_SIZE_MISMATCH}: HTTP {status}: {text}"
        ))
    } else {
        SubstrateError::State(format!("HTTP {status}: {text}"))
    }
}

fn health_loaded(body: &str) -> bool {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        if v.get("loaded").and_then(|x| x.as_bool()) == Some(true) {
            return true;
        }
        if v.get("status").and_then(|x| x.as_str()) == Some("ok") {
            return v.get("loaded").and_then(|x| x.as_bool()).unwrap_or(true);
        }
    }
    false
}

fn parse_origin(origin: &str) -> Result<(String, u16), String> {
    let rest = origin
        .strip_prefix("http://")
        .ok_or_else(|| format!("native Basalt URL must be http://host:port, got {origin}"))?;
    let hostport = rest.split('/').next().unwrap_or(rest);
    let (host, port) = hostport
        .rsplit_once(':')
        .ok_or_else(|| format!("native Basalt URL needs a port: {origin}"))?;
    let port: u16 = port
        .parse()
        .map_err(|_| format!("native Basalt port is not a number: {port}"))?;
    Ok((host.to_string(), port))
}

/// How long a call that generates nothing may take. It can still wait behind
/// a chat that Basalt is answering.
const CONTROL_WAIT: Duration = Duration::from_secs(120);

fn http_json(
    method: &str,
    origin: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let (status, bytes) = http_bytes(
        method,
        origin,
        path,
        body.map(|s| s.as_bytes()),
        body.map(|_| "application/json"),
        CONTROL_WAIT,
    )?;
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

fn http_bytes(
    method: &str,
    origin: &str,
    path: &str,
    body: Option<&[u8]>,
    content_type: Option<&str>,
    wait: Duration,
) -> Result<(u16, Vec<u8>), String> {
    let mut stream = http_open(method, origin, path, body, content_type)?;
    stream.set_read_timeout(Some(wait)).ok();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| {
        if timed_out(&e) {
            no_answer(wait)
        } else {
            format!("read response: {e}")
        }
    })?;
    split_http(&raw)
}

fn timed_out(e: &std::io::Error) -> bool {
    matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
}

fn no_answer(wait: Duration) -> String {
    format!("no answer from Basalt within {} seconds", wait.as_secs())
}

/// Sends a request and leaves the answer to be read.
fn http_open(
    method: &str,
    origin: &str,
    path: &str,
    body: Option<&[u8]>,
    content_type: Option<&str>,
) -> Result<TcpStream, String> {
    let (host, port) = parse_origin(origin)?;
    let mut stream = TcpStream::connect((host.as_str(), port)).map_err(|e| match e.kind() {
        ErrorKind::ConnectionRefused => format!("connect {host}:{port}: {NOT_LISTENING}"),
        _ => format!("connect {host}:{port}: {e}"),
    })?;
    stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
    let payload = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        payload.len()
    );
    if let Some(ct) = content_type {
        req.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write request: {e}"))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| format!("write body: {e}"))?;
    }
    Ok(stream)
}

fn split_http(raw: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "HTTP response missing header terminator".to_string())?;
    let header = std::str::from_utf8(&raw[..split]).map_err(|e| e.to_string())?;
    let status = header
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("HTTP status missing: {header}"))?;
    let body = &raw[split + 4..];
    // Basalt can be stopped while it sends a KV image. The connection then
    // simply ends, and half an image must not be stored as a whole one.
    let declared = header.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.trim().parse::<usize>().ok())?
    });
    if let Some(declared) = declared.filter(|len| *len != body.len()) {
        return Err(format!(
            "response cut short: {} of {declared} bytes arrived",
            body.len()
        ));
    }
    Ok((status, body.to_vec()))
}
