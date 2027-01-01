//! The daemon's HTTP surface: its native API (`api_native`, Task 14), its
//! OpenAI-compatible `/v1` (`api_v1`, Task 15), and what goes on to Basalt
//! (`passthrough`).
//!
//! axum takes the request and sends the answer. Everything between is this
//! daemon's own: [`answer`] reads the request into a method, path segments
//! and a body, checks it, and dispatches on the leading path segment.
//!
//! The dispatches are ordinary blocking code that waits for the pager's one
//! lock, so each runs on a thread of its own. [`listen`] caps the open
//! connections and with them those threads, which leaves `GET /status` and
//! `GET /health` one whatever the others wait for.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderName, HeaderValue};
use axum::response::Response;
use axum::Router;
use tokio::sync::{oneshot, watch, Semaphore};

use bloomery_substrate::{StopFlag, Substrate};

pub(crate) mod client;
mod listen;
pub(crate) mod stream;

use self::client::{Client, Leaving};
use self::listen::{listen, read_body, BodyError, Place, LIMITS};
use crate::api_agents;
use crate::api_memory;
use crate::api_native;
use crate::api_task;
use crate::api_v1::{self, V1Result};
use crate::memory::MemoryContext;
use crate::pager::{Pager, StatusBoard};
use crate::passthrough::PassthroughConfig;
use crate::queue::{self, Rank, Ticket, TurnQueue, Use};
use crate::request_guard::{self, HttpConfig};
use crate::swap::SwapContext;
use crate::swap_gate::{self, LockFault, SwapGateConfig};
use crate::task::TaskRegistry;

/// For the tasks that only move bytes. Everything that computes or waits for
/// the pager runs on a blocking thread.
const RUNTIME_THREADS: usize = 2;

/// How long [`ServerHandle::shutdown`] waits for the requests already taken.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(30);

/// What goes on to Basalt. Its chats share one upstream slot, so Basalt sees
/// one at a time. Its read endpoints skip that gate.
#[derive(Clone)]
struct PassthroughRuntime {
    cfg: PassthroughConfig,
    gate: Arc<tokio::sync::Mutex<()>>,
}

/// Everything an answer may need, shared by all of them.
struct App<S: Substrate> {
    pager: Arc<Mutex<Pager<S>>>,
    board: Option<Arc<StatusBoard>>,
    /// `None` with a pager that broke before it was served.
    queue: Option<Arc<TurnQueue>>,
    default_priority: u8,
    /// One for the daemon, so a poll finds a task whoever started it.
    registry: Arc<TaskRegistry>,
    swap: Option<Arc<SwapContext>>,
    memory: Option<Arc<MemoryContext>>,
    passthrough: Option<PassthroughRuntime>,
    native_gate: Option<SwapGateConfig>,
    http: HttpConfig,
}

impl<S: Substrate> App<S> {
    /// The priority `agent` was created with, without waiting for a running
    /// reply: the board is written whenever an agent is made here, and when a
    /// reply begins.
    fn priority_of(&self, agent: &str) -> Option<u8> {
        if let Ok(pager) = self.pager.try_lock() {
            return pager.agent_priority(agent);
        }
        let report = self.board.as_ref()?.latest()?.report;
        let agents = report["agents"].as_array()?;
        let row = agents.iter().find(|row| row["id"] == agent)?;
        u8::try_from(row["priority"].as_u64()?).ok()
    }
}

/// Cap on a request body's size. A long agent chat is a megabyte or two of
/// JSON, and one with pictures in it ten or more. Without a cap,
/// `Content-Length` is entirely client-controlled: a request declaring a
/// multi-gigabyte body would be read into memory before any route-level
/// validation ever ran.
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// A running HTTP server. Dropping this without calling [`shutdown`] leaves
/// it running until the process exits.
///
/// [`shutdown`]: ServerHandle::shutdown
pub struct ServerHandle {
    stop: watch::Sender<bool>,
    /// All of them are free once every connection has ended and every job
    /// its requests started is done.
    places: Arc<Semaphore>,
    tasks: Arc<TaskRegistry>,
    server: JoinHandle<()>,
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
    /// Takes no more requests, cancels the tasks, and waits until every
    /// request already taken is answered and every task has ended, but not
    /// past `deadline`. Says whether all were.
    pub fn drain(&self, deadline: Instant) -> bool {
        if let Some(stop) = &self.restore_stop {
            stop.store(true, Ordering::SeqCst);
        }
        self.stop.send_replace(true);
        self.tasks.close();
        while self.places.available_permits() < LIMITS.connections {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.tasks.wait_until_over(deadline)
    }

    /// Registers `dir` to be best-effort removed (`remove_dir_all`, errors
    /// ignored — this is litter cleanup, not a source of truth) when
    /// [`shutdown`](Self::shutdown) runs.
    pub fn set_scratch_dir(&mut self, dir: PathBuf) {
        self.scratch_dir = Some(dir);
    }

    /// Finishes the requests already taken and stops, then removes the
    /// scratch directory if one was registered. After [`SHUTDOWN_WAIT`] a
    /// request still running is left behind.
    pub fn shutdown(self) {
        if self.drain(Instant::now() + SHUTDOWN_WAIT) {
            let _ = self.server.join();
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
/// actual bound port is returned), starts answering on threads of its own
/// with `pager` behind an `Arc<Mutex<_>>`, and returns the bound port plus a
/// handle to stop it.
///
/// Binding to `127.0.0.1` only (never `0.0.0.0`) keeps other machines out,
/// and [`request_guard`] keeps out web pages open on this one. A client that
/// stalls in the middle of a request loses its connection after a while (see
/// [`listen::Limits`]).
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
/// not knowable until the socket is bound (`config.port = 0` lets the OS
/// pick). Set before the first request is taken, so none can observe the
/// unset value.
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
/// carries both.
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
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .unwrap_or_else(|e| panic!("bloomery-daemon: failed to bind 127.0.0.1:{port}: {e}"));
    let bound_port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("bloomery-daemon: no address on its socket: {e}"))
        .port();

    let passthrough = passthrough.map(|cfg| PassthroughRuntime {
        cfg,
        gate: Arc::new(tokio::sync::Mutex::new(())),
    });

    // Before any request is taken, so none can read a port this daemon is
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
                                "bloomery-daemon: engine restore after swap crash failed: {text}"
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

    // Taken now, before any request is, so none can hold the lock.
    let shared = pager.lock().ok().map(|mut p| {
        if let Some(gate) = &native_gate {
            p.set_swap_gate(gate.clone());
        }
        // Published once up front, so `/status` always has an answer.
        p.publish_status(None);
        (p.status_board(), p.queue(), p.default_priority())
    });
    let default_priority = shared.as_ref().map_or(0, |(_, _, priority)| *priority);
    let (board, queue) = shared.map(|(board, queue, _)| (board, queue)).unzip();
    let tasks = Arc::new(TaskRegistry::new());
    let app = Arc::new(App {
        pager,
        board,
        queue,
        default_priority,
        registry: Arc::clone(&tasks),
        swap,
        memory,
        passthrough,
        native_gate,
        http,
    });
    let (stop, stopped) = watch::channel(false);
    let places = Arc::new(Semaphore::new(LIMITS.connections));
    let server = std::thread::spawn({
        let places = Arc::clone(&places);
        move || run(listener, app, places, stopped)
    });

    (
        bound_port,
        ServerHandle {
            stop,
            places,
            tasks,
            server,
            scratch_dir: None,
            restore_stop,
            restore_watch,
        },
    )
}

/// The server's whole life, on a thread of its own: it starts the runtime,
/// takes connections until told to stop, and lets the running ones finish.
fn run<S: Substrate + Send + 'static>(
    listener: std::net::TcpListener,
    app: Arc<App<S>>,
    places: Arc<Semaphore>,
    stop: watch::Receiver<bool>,
) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(RUNTIME_THREADS)
        // A connection asks one thing at a time.
        .max_blocking_threads(LIMITS.connections)
        .thread_name("bloomery-http")
        .enable_all()
        .build()
        .unwrap_or_else(|e| panic!("bloomery-daemon: could not start the HTTP runtime: {e}"));
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)
            .unwrap_or_else(|e| panic!("bloomery-daemon: could not listen: {e}"));
        let accept = async || listener.accept().await.map(|(stream, _)| stream);
        let app = Router::new().fallback(answer::<S>).with_state(app);
        listen(accept, app, LIMITS, Arc::clone(&places), stop).await;
        drop(listener);
        let all = u32::try_from(LIMITS.connections).unwrap_or(u32::MAX);
        let _ = places.acquire_many(all).await;
    });
}

/// One request: check it, then hand it to whoever answers it.
///
/// Once it is handed on it runs to its end, also when the client leaves:
/// the job owns itself, and only the answer waits here. What a client that
/// left stops is inference, through [`Leaving`], and the wait for it.
async fn answer<S: Substrate + Send + 'static>(
    State(app): State<Arc<App<S>>>,
    request: Request,
) -> Response {
    let (head, body) = request.into_parts();
    let path = head.uri.path();
    let is_v1 = path.trim_start_matches('/').starts_with("v1/");
    let is_health = path.trim_matches('/') == "health";
    if let Err(refusal) = request_guard::check_headers(&app.http, &head.headers, is_health) {
        return json(refusal.status(), &refusal.body(is_v1));
    }
    let body = match read_body(body, MAX_BODY_BYTES, LIMITS.body).await {
        Ok(body) => body,
        Err(BodyError::TooLarge) => return json(413, &body_too_large(is_v1)),
        // Nobody reads the answer to a client that left.
        Err(BodyError::TooSlow | BodyError::Gone) => {
            let mut answer = json(408, &body_too_slow(is_v1));
            answer
                .headers_mut()
                .insert(header::CONNECTION, HeaderValue::from_static("close"));
            return answer;
        }
    };
    if let Err(refusal) = request_guard::check_content_type(&head.headers, body.len()) {
        return json(refusal.status(), &refusal.body(is_v1));
    }
    let method = head.method.as_str().to_string();
    let mut segments: Vec<String> = path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let is_probe = crate::post::take_probe_mark(&mut segments);
    let agent_header = request_guard::header(&head.headers, "x-bloomery-agent");
    let place = head.extensions.get::<Place>().cloned();
    // A body that is not UTF-8 reads as empty: malformed JSON is a per-route
    // 400, not a transport failure.
    let body = String::from_utf8(body).unwrap_or_default();

    if let Some(PassthroughRuntime { cfg, gate }) = &app.passthrough {
        let is_pagers = cfg.stays_native(agent_header.is_some(), is_probe, &body);
        if !is_pagers && cfg.should_forward(&method, &segments, &body) {
            let path = format!("/{}", segments.join("/"));
            let gate = cfg
                .is_chat_forward(&method, &segments, &body)
                .then(|| Arc::clone(gate));
            let cfg = cfg.clone();
            let (mut send, answer) = oneshot::channel();
            tokio::spawn(async move {
                let _place = place;
                let _turn = match gate {
                    Some(gate) => tokio::select! {
                        turn = gate.lock_owned() => Some(turn),
                        () = send.closed() => return,
                    },
                    None => None,
                };
                cfg.forward(send, &method, &path, &body).await;
            });
            return answer.await.unwrap_or_else(|_| empty(500));
        }
    }

    let is_v1 = segments.first().is_some_and(|first| first == "v1");
    let used = queue::uses_model(&method, &segments);
    let limits = if used.is_some() || swap_gate::native_inference_request(&method, &segments) {
        match queue::Limits::read(&head.headers) {
            Ok(limits) => limits,
            Err(why) => return json(400, &why.body(is_v1)),
        }
    } else {
        queue::Limits::default()
    };
    let ticket = match (used, app.queue.as_ref()) {
        (Some(used), Some(queue)) => {
            let (rank, is_limited) = match used {
                Use::Control => (Rank::Control, false),
                Use::Reply(agent) => {
                    let agent = agent.or(agent_header.as_deref());
                    let priority = limits
                        .priority
                        .or_else(|| agent.and_then(|id| app.priority_of(id)))
                        .unwrap_or(app.default_priority);
                    (Rank::Reply(priority), !is_probe)
                }
            };
            Some(Ticket {
                queue: Arc::clone(queue),
                rank,
                is_limited,
            })
        }
        _ => None,
    };

    let left = StopFlag::new();
    let leaving = Leaving::new(left.clone());
    let (send, answer) = oneshot::channel();
    let client = Client::new(left, is_probe, send)
        .with_max_wait(limits.max_wait)
        .with_ticket(ticket);
    let respond = move |client: &Client| {
        if method == "GET" && segments.as_slice() == ["health"] {
            return json(200, &native_health(app.native_gate.as_ref()));
        }
        if let Some(gate) = &app.native_gate {
            // What takes a turn waits for a swap once it has it, so that the
            // line keeps its order.
            let takes_turn = queue::uses_model(&method, &segments).is_some();
            if !takes_turn && swap_gate::native_inference_request(&method, &segments) {
                match gate.wait_for(&client.patience()) {
                    Ok(()) => {}
                    Err(LockFault::GaveUp) => return json(503, &client.gave_up().body(is_v1)),
                    Err(fault) => {
                        let err = fault.reason();
                        eprintln!("bloomery-daemon: native inference waited out: {err}");
                        let body = swap_gate::unavailable_body(&err, gate.unavailable_code());
                        return json(502, &body);
                    }
                }
            }
        }
        let queue = app.queue.as_ref();
        let _quick = queue
            .filter(|_| queue::is_quick(&method, &segments))
            .map(|queue| queue.quick());
        dispatch_local(
            &app,
            &method,
            &segments,
            &body,
            agent_header.as_deref(),
            client,
        )
    };
    tokio::task::spawn_blocking(move || {
        let _place = place;
        client.answer(respond(&client));
    });
    // An answer that panicked is a bare 500. The lock it held is poisoned,
    // and every later request says so by name.
    let answer = answer.await.unwrap_or_else(|_| empty(500));
    leaving.answered();
    answer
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

fn dispatch_local<S: Substrate + Send + 'static>(
    app: &App<S>,
    method: &str,
    segments: &[String],
    body: &str,
    agent_header: Option<&str>,
    client: &Client,
) -> Response {
    let memory = app.memory.as_ref();
    let names: Vec<&str> = segments.iter().map(String::as_str).collect();
    let (status, value) = if segments.first().map(String::as_str) == Some("v1") {
        return v1(api_v1::dispatch(
            &app.pager,
            method,
            segments,
            body,
            agent_header,
            client,
        ));
    } else if let Some(answer) =
        api_task::dispatch(&app.pager, &app.registry, memory, method, segments, body)
    {
        answer
    } else if let Some(answer) = api_agents::dispatch(
        &app.pager,
        app.board.as_deref(),
        &app.registry,
        method,
        segments,
        body,
        client,
    ) {
        answer
    } else if let Some(answer) = api_memory::dispatch(memory, method, &names) {
        answer
    } else {
        api_native::dispatch(
            &app.pager,
            app.board.as_deref(),
            app.swap.as_ref(),
            memory,
            method,
            segments,
            body,
            client,
        )
    };
    match value {
        Some(mut value) => {
            if let (("GET", ["status"]), Some(queue)) = ((method, &names[..]), &app.queue) {
                value["queue"] = queue.report();
            }
            json(status, &value)
        }
        None => empty(status),
    }
}

/// The refusal in the shape of the surface it was asked on: OpenAI clients
/// show `error.message` and nothing else.
fn body_too_large(is_v1: bool) -> serde_json::Value {
    if is_v1 {
        serde_json::json!({"error": {
            "message": format!(
                "the request is larger than {} MiB",
                MAX_BODY_BYTES / (1024 * 1024)
            ),
            "type": "invalid_request_error",
            "code": "request_too_large",
        }})
    } else {
        serde_json::json!({"error": "body_too_large", "max_bytes": MAX_BODY_BYTES})
    }
}

fn body_too_slow(is_v1: bool) -> serde_json::Value {
    let detail = format!(
        "nothing more of the request came for {} seconds",
        LIMITS.body.as_secs()
    );
    if is_v1 {
        serde_json::json!({"error": {
            "message": detail,
            "type": "invalid_request_error",
            "code": "request_timeout",
        }})
    } else {
        serde_json::json!({"error": "request_timeout", "detail": detail})
    }
}

fn with_body(status: u16, content_type: &'static str, body: String) -> Response {
    let mut response = empty(status);
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    *response.body_mut() = Body::from(body);
    response
}

/// Serializes `value` as a JSON body with `status`.
pub(crate) fn json(status: u16, value: &serde_json::Value) -> Response {
    let body = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    let mut response = with_body(status, "application/json", body);
    if status == 409 {
        if let Some(ms) = value["retry_after_ms"].as_u64() {
            // Whole seconds, rounded up so a client that honours it is
            // never early.
            let secs = HeaderValue::from(ms.div_ceil(1000).max(1));
            response.headers_mut().insert(header::RETRY_AFTER, secs);
        }
    }
    response
}

/// `status` and an empty body (the `204`s).
fn empty(status: u16) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = status.try_into().expect("a status this daemon chose");
    response
}

/// A `/v1` answer, with any headers the route asked for
/// (`X-Bloomery-Template`, `Retry-After`).
fn v1(result: V1Result) -> Response {
    let body = serde_json::to_string(&result.body).unwrap_or_else(|_| "{}".to_string());
    let mut response = with_body(result.status, "application/json", body);
    for (name, value) in result.headers {
        // A header that cannot be sent is dropped rather than failing the
        // whole answer. The routes name only static ASCII ones today.
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(&value),
        ) {
            response.headers_mut().append(name, value);
        }
    }
    response
}
