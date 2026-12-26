//! Minimal HTTP plumbing shared by the daemon's native API (`api_native`,
//! Task 14) and its OpenAI-compatible `/v1` surface (`api_v1`, Task 15):
//! parse a request's method, path, and (for `/v1`) its `X-Bloomery-Agent`
//! header into segments and a body, dispatch on the leading path segment,
//! and write the response back — JSON for both surfaces, plus SSE for
//! `/v1/chat/completions`'s `stream:true`.
//!
//! [`serve`] owns the whole request-serving story: bind, spin up a fixed
//! worker pool sharing one `Arc<Mutex<Pager<S>>>`, and hand back a
//! [`ServerHandle`] whose [`ServerHandle::shutdown`] actually stops every
//! worker rather than leaving them blocked in `Server::recv()` forever.

use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use tiny_http::{Header, Request, Response, StatusCode};

use bloomery_substrate::Substrate;

use crate::api_memory;
use crate::api_native;
use crate::api_task;
use crate::api_v1::{self, V1Body, V1Result};
use crate::memory::MemoryContext;
use crate::pager::{Pager, StatusBoard};
use crate::passthrough::PassthroughConfig;
use crate::request_guard::{self, HttpConfig};
use crate::swap::SwapContext;
use crate::swap_gate::{self, SwapGateConfig};
use crate::task::TaskRegistry;

/// One GPU, one pager, serialized inference: Phase 1's coarse lock (see the
/// Task 14 brief). Four workers are enough to keep the accept queue and a
/// slow client from blocking every other connection while every actual
/// pager call still runs one at a time, serialized by the `Mutex`.
/// Passthrough holds and Basalt forwards run off these workers so a swap
/// cannot stall later daemon requests. Chat forwards stay serialized so
/// Basalt still sees one chat at a time. Read endpoints skip that gate.
const WORKER_COUNT: usize = 4;

/// What lets `GET /status` answer while inference holds the pager's lock.
///
/// Two things kept `/status` waiting under load (kvpress, Dec 25, 2026: one
/// gap of 7 minutes). The handler took the pager's lock, which a generation
/// holds throughout; `board` fixes that half (see [`StatusBoard`]). And
/// every worker could be parked on that same lock, leaving none to accept
/// the `/status` request at all; `pager_waiters` fixes that half: a request
/// that would park the last free worker on the pager runs on a thread of its
/// own instead, so one worker is always left to take the next request.
#[derive(Clone)]
struct StatusLane {
    board: Option<Arc<StatusBoard>>,
    /// Workers currently inside a dispatch that may wait on the pager.
    pager_waiters: Arc<AtomicUsize>,
}

/// Counts a worker as waiting on the pager for as long as it lives, so a
/// panicking dispatch cannot leave the count high.
struct WaiterGuard<'a> {
    count: &'a AtomicUsize,
    /// How many workers were waiting when this one joined, itself included.
    /// Read in the same step that joins: workers that looked first and joined
    /// after could all see a free worker, and all park.
    place: usize,
}

impl<'a> WaiterGuard<'a> {
    fn enter(count: &'a AtomicUsize) -> Self {
        let place = count.fetch_add(1, Ordering::SeqCst) + 1;
        WaiterGuard { count, place }
    }

    /// Whether parking this worker too would leave none to take requests.
    fn is_last_worker(&self) -> bool {
        self.place >= WORKER_COUNT
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
struct PassthroughRuntime {
    cfg: PassthroughConfig,
    /// The port this daemon listens on.
    port: u16,
    gate: Arc<Mutex<()>>,
}

/// Cap on a request body's size. 1 MiB is generous for this API (the
/// largest legitimate body is an `infer` prompt, and the pager's own
/// prompt-size gate refuses anything that wouldn't fit a context window
/// long before a client could usefully send megabytes of prompt). Without
/// this, `Content-Length` is entirely client-controlled: a request
/// declaring a multi-gigabyte body would grow `read_request`'s `String`
/// unbounded before any route-level validation ever ran.
const MAX_BODY_BYTES: u64 = 1_048_576;

/// A running HTTP server. Dropping this without calling [`shutdown`] leaks
/// the worker threads (each stays blocked in `Server::recv()` until the
/// process exits) — tests and `main.rs` should always call it or run
/// forever.
///
/// [`shutdown`]: ServerHandle::shutdown
pub struct ServerHandle {
    server: Arc<tiny_http::Server>,
    workers: Vec<JoinHandle<()>>,
    /// A scratch directory this handle's caller created (journal, image
    /// store, fixture `.gguf`) and wants removed on shutdown. `None` for
    /// `main.rs`'s real daemon, which owns `config.data_dir` for the life
    /// of the process; `Some` for test/bench fixtures that mint a fresh
    /// tempdir per run (`test_support::serve_fake` and friends) — without
    /// this, nothing ever cleans those up and they accumulate in the OS
    /// tempdir across every test run forever.
    scratch_dir: Option<PathBuf>,
    restore_stop: Option<Arc<AtomicBool>>,
    restore_watch: Option<JoinHandle<()>>,
}

impl ServerHandle {
    /// Registers `dir` to be best-effort removed (`remove_dir_all`, errors
    /// ignored — this is litter cleanup, not a source of truth) when
    /// [`shutdown`](Self::shutdown) runs.
    pub fn set_scratch_dir(&mut self, dir: PathBuf) {
        self.scratch_dir = Some(dir);
    }

    /// Stops every worker, waits for them to exit, then removes the
    /// scratch directory if one was registered.
    ///
    /// `tiny_http::Server::unblock()` wakes exactly one thread blocked in
    /// `recv()` per call — it pushes a single `Unblock` control message into
    /// the request queue, which one `pop()` consumes. Calling it once would
    /// only ever free one of the [`WORKER_COUNT`] workers and leave the rest
    /// blocked forever, so this calls it once per worker before joining any
    /// of them. Do not "simplify" this to a single call.
    pub fn shutdown(self) {
        if let Some(stop) = &self.restore_stop {
            stop.store(true, Ordering::SeqCst);
        }
        for _ in 0..self.workers.len() {
            self.server.unblock();
        }
        for worker in self.workers {
            let _ = worker.join();
        }
        if let Some(watch) = self.restore_watch {
            let _ = watch.join();
        }
        if let Some(dir) = self.scratch_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// Binds `127.0.0.1:port` (`0` lets the OS pick an ephemeral port; the
/// actual bound port is returned), starts [`WORKER_COUNT`] worker threads
/// sharing `pager` behind an `Arc<Mutex<_>>`, and returns the bound port
/// plus a handle to stop them.
///
/// Binding to `127.0.0.1` only (never `0.0.0.0`) keeps other machines out,
/// and [`request_guard`] keeps out web pages open on this one. There is no
/// read timeout on a connection, so a client
/// that opens a socket and never finishes sending its request line/headers
/// can stall the worker that accepted it indefinitely. Accepted as a
/// localhost-only limit for now rather than fixed — the moment this binds
/// anything but loopback, that stall becomes a real remote DoS and needs a
/// real fix (a read deadline on the underlying stream).
pub fn serve<S: Substrate + Send + 'static>(pager: Pager<S>, port: u16) -> (u16, ServerHandle) {
    serve_shared(Arc::new(Mutex::new(pager)), port)
}

/// [`serve`] for a caller that needs to keep its own handle on the pager,
/// with the daemon's memory organ wired in too (Task 8; memory-organ design
/// §6/§7) — a daemon with no swap-candidate seam but a real memory context,
/// the shape none of `serve`/`serve_shared`/`serve_shared_with_swap` covers
/// on their own.
pub fn serve_shared_with_memory<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    memory: Arc<MemoryContext>,
) -> (u16, ServerHandle) {
    serve_inner(
        pager,
        port,
        None,
        Some(memory),
        None,
        None,
        HttpConfig::default(),
    )
}

/// [`serve`] for a caller that needs to keep its own handle on the pager.
///
/// The boot-time POST (Task 16) is the reason this exists: assay probes the
/// daemon *through the socket* while the boot thread attaches the profiles
/// that come back and finally clears the `posting` flag, so both sides must
/// hold the same `Arc<Mutex<Pager<S>>>`. There is still deliberately no
/// `ServerHandle::into_pager` — the pager is shared from the start or not at
/// all, never extracted back out of a running server.
pub fn serve_shared<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
) -> (u16, ServerHandle) {
    serve_inner(pager, port, None, None, None, None, HttpConfig::default())
}

/// [`serve_shared`] for a daemon that also serves the swap-candidate routes
/// (`main.rs`, and the endpoint's own tests).
///
/// The context is handed in already built but **its port is set here**: a
/// candidate is probed through this daemon's own `/v1`, and the bound port is
/// not knowable until `tiny_http` has bound it (`config.port = 0` lets the OS
/// pick). Set before the first worker is spawned, so no request can observe
/// the unset value.
pub fn serve_shared_with_swap<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    swap: Arc<SwapContext>,
) -> (u16, ServerHandle) {
    serve_inner(
        pager,
        port,
        Some(swap),
        None,
        None,
        None,
        HttpConfig::default(),
    )
}

/// [`serve_shared_with_swap`] for a daemon that also serves the memory
/// organ (Task 8) — `main.rs`'s real boot path wires both a swap-candidate
/// context and a memory context, so this is the one entry point that
/// carries both down into [`worker_loop`].
pub fn serve_shared_with_swap_and_memory<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    swap: Arc<SwapContext>,
    memory: Arc<MemoryContext>,
) -> (u16, ServerHandle) {
    serve_inner(
        pager,
        port,
        Some(swap),
        Some(memory),
        None,
        None,
        HttpConfig::default(),
    )
}

/// [`serve_shared_with_swap_and_memory`] plus an optional Basalt passthrough.
pub fn serve_daemon<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    swap: Arc<SwapContext>,
    memory: Arc<MemoryContext>,
    passthrough: PassthroughConfig,
) -> (u16, ServerHandle) {
    serve_daemon_with_gate(
        pager,
        port,
        swap,
        memory,
        passthrough,
        None,
        HttpConfig::default(),
    )
}

/// [`serve_daemon`] plus a native `[models]` GPU-swap wait gate and the
/// operator's `[http]` settings.
pub fn serve_daemon_with_gate<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    swap: Arc<SwapContext>,
    memory: Arc<MemoryContext>,
    passthrough: PassthroughConfig,
    native_gate: Option<SwapGateConfig>,
    http: HttpConfig,
) -> (u16, ServerHandle) {
    let passthrough = if passthrough.enabled {
        Some(passthrough)
    } else {
        None
    };
    serve_inner(
        pager,
        port,
        Some(swap),
        Some(memory),
        passthrough,
        native_gate,
        http,
    )
}

/// Serve a native pager that waits on the GPU-swap lock before inference.
pub fn serve_shared_with_swap_gate<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    gate: SwapGateConfig,
) -> (u16, ServerHandle) {
    serve_inner(
        pager,
        port,
        None,
        None,
        None,
        Some(gate),
        HttpConfig::default(),
    )
}

/// Serve with the operator's `[http]` settings. The other helpers use the
/// defaults: loopback only, no token.
pub fn serve_shared_with_http<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    http: HttpConfig,
) -> (u16, ServerHandle) {
    serve_inner(pager, port, None, None, None, None, http)
}

/// Serve with an optional Basalt passthrough. Existing serve helpers leave
/// passthrough off so current `/v1` tests keep their pager path.
pub fn serve_shared_with_passthrough<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    passthrough: PassthroughConfig,
) -> (u16, ServerHandle) {
    serve_inner(
        pager,
        port,
        None,
        None,
        Some(passthrough),
        None,
        HttpConfig::default(),
    )
}

fn serve_inner<S: Substrate + Send + 'static>(
    pager: Arc<Mutex<Pager<S>>>,
    port: u16,
    swap: Option<Arc<SwapContext>>,
    memory: Option<Arc<MemoryContext>>,
    passthrough: Option<PassthroughConfig>,
    native_gate: Option<SwapGateConfig>,
    http: HttpConfig,
) -> (u16, ServerHandle) {
    let http = Arc::new(http);
    let server = tiny_http::Server::http(("127.0.0.1", port))
        .unwrap_or_else(|e| panic!("bloomery-daemon: failed to bind 127.0.0.1:{port}: {e}"));
    let bound_port = server
        .server_addr()
        .to_ip()
        .unwrap_or_else(|| panic!("bloomery-daemon only binds TCP sockets"))
        .port();

    let passthrough = passthrough.map(|cfg| PassthroughRuntime {
        cfg,
        port: bound_port,
        gate: Arc::new(Mutex::new(())),
    });

    let server = Arc::new(server);
    // One registry shared by every worker, exactly like `pager` — Task 5's
    // task surface needs a place to look up an in-flight task's status
    // regardless of which of the `WORKER_COUNT` workers services the poll.
    let registry = Arc::new(TaskRegistry::new());
    // Before any worker exists, so no request can read a port this daemon is
    // not actually listening on — see `serve_shared_with_swap`.
    if let Some(swap) = &swap {
        swap.set_port(bound_port);
    }

    let restore_lock = passthrough
        .as_ref()
        .map(|cfg| cfg.cfg.lock_path.clone())
        .or_else(|| native_gate.as_ref().map(|gate| gate.lock_path.clone()));
    let (restore_stop, restore_watch) = if let Some(lock_path) = restore_lock {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let watch = std::thread::spawn(move || {
            let swap_cfg = bloomery_swap::SwapConfig::load(None).unwrap_or_default();
            let mut last_error = String::new();
            while !stop_flag.load(Ordering::SeqCst) {
                if bloomery_swap::restore_pending(&lock_path)
                    && !bloomery_swap::lock::swap_in_progress(&lock_path)
                {
                    if let Err(err) = bloomery_swap::recover_abandoned_at(&lock_path, &swap_cfg) {
                        // This polls four times a second, so a standing
                        // failure is reported once, not on every pass.
                        let text = err.to_string();
                        if !matches!(err, bloomery_swap::SwapError::ComfyConflict { .. })
                            && text != last_error
                        {
                            eprintln!(
                                "bloomery-daemon: Basalt restore after swap crash failed: {text}"
                            );
                            last_error = text;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        });
        (Some(stop), Some(watch))
    } else {
        (None, None)
    };

    // Taken now, before any worker exists, so no request can hold the lock.
    let lane = StatusLane {
        board: pager.lock().ok().map(|mut p| {
            if let Some(gate) = &native_gate {
                p.set_swap_gate(gate.clone());
            }
            // Published once up front, so `/status` always has an answer.
            p.publish_status(None);
            p.status_board()
        }),
        pager_waiters: Arc::new(AtomicUsize::new(0)),
    };

    let workers = (0..WORKER_COUNT)
        .map(|_| {
            let server = Arc::clone(&server);
            let pager = Arc::clone(&pager);
            let lane = lane.clone();
            let registry = Arc::clone(&registry);
            let swap = swap.clone();
            let memory = memory.clone();
            let passthrough = passthrough.clone();
            let native_gate = native_gate.clone();
            let http = Arc::clone(&http);
            std::thread::spawn(move || {
                worker_loop(
                    &server,
                    &pager,
                    &lane,
                    &registry,
                    swap.as_ref(),
                    memory.as_ref(),
                    passthrough.as_ref(),
                    native_gate.as_ref(),
                    &http,
                )
            })
        })
        .collect();

    (
        bound_port,
        ServerHandle {
            server,
            workers,
            scratch_dir: None,
            restore_stop,
            restore_watch,
        },
    )
}

/// One worker's whole life: pull requests off the shared server until it is
/// told to stop, dispatch each one against the shared pager, and respond.
///
/// Takes `pager` as the actual `&Arc<Mutex<Pager<S>>>` (not a bare
/// `&Mutex<Pager<S>>>`) so `api_task::dispatch` can `Arc::clone` it into a
/// background task-worker thread that outlives this request — the existing
/// `api_native`/`api_v1` calls below still take it as `&Mutex<Pager<S>>>`
/// unchanged, via the ordinary `&Arc<T> -> &T` deref coercion. `S: Send +
/// 'static` is a new bound on this function specifically because that
/// spawn requires it (`api_native`/`api_v1` never needed it).
#[allow(clippy::too_many_arguments)]
fn worker_loop<S: Substrate + Send + 'static>(
    server: &tiny_http::Server,
    pager: &Arc<Mutex<Pager<S>>>,
    lane: &StatusLane,
    registry: &Arc<TaskRegistry>,
    swap: Option<&Arc<SwapContext>>,
    memory: Option<&Arc<MemoryContext>>,
    passthrough: Option<&PassthroughRuntime>,
    native_gate: Option<&SwapGateConfig>,
    http: &HttpConfig,
) {
    loop {
        let mut request = match server.recv() {
            Ok(r) => r,
            Err(e) if is_shutdown_signal(&e) => return,
            Err(e) => {
                // A real connection/accept fault, not `ServerHandle::shutdown`'s
                // deliberate `unblock()` — name it rather than letting this
                // worker vanish into a silent black hole.
                eprintln!("bloomery-daemon: http worker exiting on a fatal recv() error: {e}");
                return;
            }
        };
        let path = request.url().split('?').next().unwrap_or("");
        let is_v1 = path.trim_start_matches('/').starts_with("v1/");
        let is_health = path.trim_matches('/') == "health";
        if let Err(refusal) = request_guard::check_headers(http, &request, is_health) {
            respond_json(request, refusal.status(), &refusal.body(is_v1));
            continue;
        }
        // Read before `read_request` consumes `request`'s body via a `&mut`
        // reader — `headers()` only needs `&self`, so this borrow is over
        // and done before that mutable one starts.
        let agent_header = request
            .headers()
            .iter()
            .find(|h| h.field.equiv("X-Bloomery-Agent"))
            .map(|h| h.value.as_str().to_string());
        match read_request(&mut request) {
            Ok((method, segments, body)) => {
                if let Err(refusal) = request_guard::check_content_type(&request, &body) {
                    respond_json(request, refusal.status(), &refusal.body(is_v1));
                    continue;
                }
                if let Some(runtime) = passthrough {
                    // A named agent belongs to the pager. Basalt would answer
                    // without its conversation or its budget.
                    let is_pagers = runtime.cfg.tools_only && agent_header.is_some();
                    if !is_pagers && runtime.cfg.should_forward(&method, &segments, &body) {
                        let path = format!("/{}", segments.join("/"));
                        let serialize_chat = runtime.cfg.is_chat_forward(&method, &segments, &body);
                        let runtime = runtime.clone();
                        std::thread::spawn(move || {
                            let _guard = if serialize_chat {
                                Some(
                                    runtime
                                        .gate
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                                )
                            } else {
                                None
                            };
                            runtime
                                .cfg
                                .forward(request, runtime.port, &method, &path, &body);
                        });
                        continue;
                    }
                }
                if method == "GET" && segments.as_slice() == ["health"] {
                    respond_json(request, 200, &native_health(native_gate));
                    continue;
                }
                if let Some(gate) = native_gate {
                    if swap_gate::native_inference_request(&method, &segments) {
                        let pager = Arc::clone(pager);
                        let registry = Arc::clone(registry);
                        let swap = swap.cloned();
                        let memory = memory.cloned();
                        let gate = gate.clone();
                        let board = lane.board.clone();
                        std::thread::spawn(move || {
                            if let Err(err) = gate.wait_until_ready() {
                                eprintln!("bloomery-daemon: native inference waited out: {err}");
                                respond_json(
                                    request,
                                    502,
                                    &swap_gate::unavailable_body(&err, gate.unavailable_code()),
                                );
                                return;
                            }
                            dispatch_local(
                                request,
                                DispatchCtx {
                                    pager: &pager,
                                    board: board.as_ref(),
                                    registry: &registry,
                                    swap: swap.as_ref(),
                                    memory: memory.as_ref(),
                                },
                                &method,
                                &segments,
                                &body,
                                agent_header.as_deref(),
                            );
                        });
                        continue;
                    }
                }
                let is_status = method == "GET" && segments.as_slice() == ["status"];
                // `/status` never waits on the pager, so it is not counted.
                let waiting = (!is_status).then(|| WaiterGuard::enter(&lane.pager_waiters));
                if waiting.as_ref().is_some_and(|w| w.is_last_worker()) {
                    drop(waiting);
                    // Every other worker may already be parked on the pager:
                    // run this one off the pool so a worker stays free.
                    let pager = Arc::clone(pager);
                    let registry = Arc::clone(registry);
                    let swap = swap.cloned();
                    let memory = memory.cloned();
                    let board = lane.board.clone();
                    std::thread::spawn(move || {
                        dispatch_local(
                            request,
                            DispatchCtx {
                                pager: &pager,
                                board: board.as_ref(),
                                registry: &registry,
                                swap: swap.as_ref(),
                                memory: memory.as_ref(),
                            },
                            &method,
                            &segments,
                            &body,
                            agent_header.as_deref(),
                        );
                    });
                    continue;
                }
                let _waiting = waiting;
                dispatch_local(
                    request,
                    DispatchCtx {
                        pager,
                        board: lane.board.as_ref(),
                        registry,
                        swap,
                        memory,
                    },
                    &method,
                    &segments,
                    &body,
                    agent_header.as_deref(),
                );
            }
            Err(BodyTooLarge) => respond_json(
                request,
                413,
                &serde_json::json!({
                    "error": "body_too_large",
                    "max_bytes": MAX_BODY_BYTES,
                }),
            ),
        }
    }
}

fn native_health(native_gate: Option<&SwapGateConfig>) -> serde_json::Value {
    let loaded = native_gate
        .and_then(|gate| gate.health_origin.as_deref())
        .map(swap_gate::probe_health)
        .unwrap_or(true);
    serde_json::json!({
        "status": "ok",
        "loaded": loaded,
    })
}

struct DispatchCtx<'a, S: Substrate> {
    pager: &'a Arc<Mutex<Pager<S>>>,
    board: Option<&'a Arc<StatusBoard>>,
    registry: &'a Arc<TaskRegistry>,
    swap: Option<&'a Arc<SwapContext>>,
    memory: Option<&'a Arc<MemoryContext>>,
}

fn dispatch_local<S: Substrate + Send + 'static>(
    request: Request,
    ctx: DispatchCtx<'_, S>,
    method: &str,
    segments: &[String],
    body: &str,
    agent_header: Option<&str>,
) {
    if segments.first().map(String::as_str) == Some("v1") {
        let result = api_v1::dispatch(ctx.pager, method, segments, body, agent_header);
        respond_v1(request, result);
    } else if let Some((status, value)) =
        api_task::dispatch(ctx.pager, ctx.registry, ctx.memory, method, segments, body)
    {
        match value {
            Some(value) => respond_json(request, status, &value),
            None => respond_empty(request, status),
        }
    } else if let Some((status, value)) = {
        let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
        api_memory::dispatch(ctx.memory, method, &parts)
    } {
        match value {
            Some(value) => respond_json(request, status, &value),
            None => respond_empty(request, status),
        }
    } else {
        match api_native::dispatch(
            ctx.pager,
            ctx.board.map(Arc::as_ref),
            ctx.swap,
            ctx.memory,
            method,
            segments,
            body,
        ) {
            (status, Some(value)) => respond_json(request, status, &value),
            (status, None) => respond_empty(request, status),
        }
    }
}

/// True for the specific `io::Error` `tiny_http::Server::recv()` returns
/// when `Server::unblock()` woke a blocked receiver on purpose (see
/// `ServerHandle::shutdown`). tiny_http 0.12 collapses that deliberate
/// signal and a real connection/accept fault into the same
/// `io::Result<Request>::Err`; this exact kind + message (`messages_queue`'s
/// `Control::Unblock` maps to `IoError::new(IoErrorKind::Other, "thread
/// unblocked")`) is the only thing that tells them apart.
fn is_shutdown_signal(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::Other && e.to_string() == "thread unblocked"
}

/// The request's declared or actual body exceeded [`MAX_BODY_BYTES`].
struct BodyTooLarge;

/// Method name, `/`-split non-empty path segments (query string dropped),
/// and body — read off `req` without consuming it, since routing happens
/// before `req.respond(..)` can be called.
///
/// `Content-Length` is client-controlled, so the read is bounded to
/// [`MAX_BODY_BYTES`] `+ 1` regardless of what the client declared: reading
/// one byte past the cap (rather than exactly at it) is what lets an
/// exactly-at-cap body be told apart from a genuinely oversized one without
/// ever buffering more than `MAX_BODY_BYTES + 1` bytes in memory.
fn read_request(req: &mut Request) -> Result<(String, Vec<String>, String), BodyTooLarge> {
    let method = req.method().as_str().to_string();
    let path = req.url().split('?').next().unwrap_or("");
    let segments = path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let mut body = String::new();
    // A client that sent non-UTF-8 bytes leaves `body` short or empty
    // rather than hanging or panicking the worker — malformed JSON is a
    // per-route 400, not a transport failure.
    let _ = req
        .as_reader()
        .take(MAX_BODY_BYTES + 1)
        .read_to_string(&mut body);
    if body.len() as u64 > MAX_BODY_BYTES {
        return Err(BodyTooLarge);
    }
    Ok((method, segments, body))
}

/// Serializes `value` as a JSON body and responds with `status`.
fn respond_json(req: Request, status: u16, value: &serde_json::Value) {
    let body = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let content_type = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
        .expect("static header is valid ASCII");
    let mut response = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(content_type);
    if status == 409 {
        if let Some(header) = value["retry_after_ms"].as_u64().map(retry_after_header) {
            response = response.with_header(header);
        }
    }
    let _ = req.respond(response);
}

/// `Retry-After` for a refusal that says when a retry can place it: whole
/// seconds, rounded up so a client that honours it is never early.
pub(crate) fn retry_after_header(ms: u64) -> Header {
    let secs = ms.div_ceil(1000).max(1).to_string();
    Header::from_bytes(&b"Retry-After"[..], secs.as_bytes()).expect("digits are valid ASCII")
}

/// Responds with `status` and an empty body (the `204`s).
fn respond_empty(req: Request, status: u16) {
    let _ = req.respond(Response::empty(StatusCode(status)));
}

/// Writes a `/v1` response: JSON gets `Content-Type: application/json`
/// exactly like the native API, SSE gets `Content-Type: text/event-stream`
/// (Task 15's `stream:true`, D3) — this is the one place that content type
/// is chosen, so a route can never send SSE framing under a JSON header or
/// vice versa. Any headers the route asked for (`X-Bloomery-Template`) are
/// layered on afterward.
fn respond_v1(req: Request, result: V1Result) {
    let (content_type, body) = match result.body {
        V1Body::Json(value) => (
            "application/json",
            serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string()),
        ),
        V1Body::Sse(body) => ("text/event-stream", body),
    };
    let content_type = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes())
        .expect("static header is valid ASCII");
    let mut response = Response::from_string(body)
        .with_status_code(StatusCode(result.status))
        .with_header(content_type);
    for (name, value) in result.headers {
        if let Ok(h) = Header::from_bytes(name.as_bytes(), value.as_bytes()) {
            response = response.with_header(h);
        }
        // An invalid header value (non-ASCII) is dropped rather than
        // failing the whole response — `X-Bloomery-Template` is always one
        // of two static ASCII strings today, so this path is unreachable in
        // practice, not a silent data loss risk.
    }
    let _ = req.respond(response);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Workers that arrive together must not all find a free worker. When
    /// looking and joining were two steps, four could, and then nothing
    /// answered `/status` until the pager was free again.
    #[test]
    fn workers_that_arrive_together_never_all_park() {
        for _ in 0..200 {
            let count = AtomicUsize::new(0);
            let start = std::sync::Barrier::new(WORKER_COUNT);
            let parked: usize = std::thread::scope(|s| {
                let workers: Vec<_> = (0..WORKER_COUNT)
                    .map(|_| {
                        s.spawn(|| {
                            start.wait();
                            let guard = WaiterGuard::enter(&count);
                            // Everyone has joined before anyone leaves.
                            start.wait();
                            usize::from(!guard.is_last_worker())
                        })
                    })
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).sum()
            });
            assert_eq!(parked, WORKER_COUNT - 1);
            assert_eq!(count.load(Ordering::SeqCst), 0);
        }
    }
}
