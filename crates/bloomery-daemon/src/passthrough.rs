//! OpenAI passthrough to an engine that runs as a server of its own: Basalt,
//! `llama-server` or Ollama.
//!
//! Requests for the configured model are forwarded with their body as it
//! came, with one exception: under `chats_only`, a chat without tools goes
//! with thinking off unless it says otherwise (`thinking`). Streaming SSE is
//! copied incrementally. While a GPU swap holds the swap lock, chat requests
//! wait until the engine is reachable again.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::http::{header, HeaderValue, Request};
use axum::response::Response;
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::time::timeout;

use crate::http::stream::{self, ClientLeft};

mod summary;
mod thinking;

use self::summary::ChatSummary;

/// Operator config for the Basalt passthrough. Dark by default.
#[derive(Debug, Clone, Deserialize)]
pub struct PassthroughConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_base_url")]
    pub base_url: String,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_lock_path")]
    pub lock_path: PathBuf,
    #[serde(default = "default_hold_secs")]
    pub hold_secs: u64,
    /// Forward only the chats native `/v1` refuses for using tools, and
    /// keep every other request native.
    #[serde(default)]
    pub tools_only: bool,
    /// Forward every chat that names no agent, and keep every other request
    /// native. Covers what `tools_only` does. A chat without tools goes with
    /// thinking off unless it says otherwise.
    #[serde(default)]
    pub chats_only: bool,
    /// Where forwarded chats leave their row. The daemon sets it; without
    /// one they leave none.
    #[serde(skip)]
    pub journal: Option<PathBuf>,
}

impl Default for PassthroughConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: default_base_url(),
            model: default_model(),
            lock_path: default_lock_path(),
            hold_secs: default_hold_secs(),
            tools_only: false,
            chats_only: false,
            journal: None,
        }
    }
}

fn default_base_url() -> String {
    "http://127.0.0.1:8081/v1".into()
}
fn default_model() -> String {
    "Qwen4-35B-A3B".into()
}
fn default_lock_path() -> PathBuf {
    crate::swap_gate::default_lock_path()
}
fn default_hold_secs() -> u64 {
    crate::swap_gate::default_hold_secs()
}

impl PassthroughConfig {
    pub fn should_forward(&self, method: &str, segments: &[String], body: &str) -> bool {
        if !self.enabled {
            return false;
        }
        if self.chats_only {
            return self.is_chat_forward(method, segments, body);
        }
        if self.tools_only {
            return self.is_chat_forward(method, segments, body)
                && crate::api_v1::needs_tools(body);
        }
        let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
        match (method, parts.as_slice()) {
            ("GET", ["v1", "models"]) => true,
            ("GET", ["health"])
            | ("GET", ["props"])
            | ("GET", ["slots"])
            | ("GET", ["metrics"]) => true,
            ("POST", ["v1", "chat", "completions"]) => request_model(body)
                .map(|model| model == self.model)
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Whether a request is the pager's, whatever [`should_forward`] says.
    ///
    /// - One that names an agent: Basalt would answer without the agent's
    ///   conversation or budget.
    /// - One of the boot probe's own chats: it measures how this daemon
    ///   answers, and some of them allow a single token, which a model that
    ///   Basalt lets think spends on thinking. Only those with tools go on,
    ///   since native `/v1` refuses them.
    ///
    /// [`should_forward`]: PassthroughConfig::should_forward
    pub fn stays_native(&self, names_agent: bool, is_probe: bool, body: &str) -> bool {
        (names_agent && (self.tools_only || self.chats_only))
            || (is_probe && !crate::api_v1::needs_tools(body))
    }

    /// Chat forwards wait for a swap and share one upstream slot. Basalt
    /// read endpoints skip both so they can answer while a chat is held
    /// or in flight.
    pub fn is_chat_forward(&self, method: &str, segments: &[String], body: &str) -> bool {
        method == "POST"
            && segments == ["v1", "chat", "completions"]
            && request_model(body)
                .map(|model| model == self.model)
                .unwrap_or(false)
    }

    /// Asks Basalt and sends its answer on through `answer`, then reads it
    /// to its end. When the client leaves, the connection to Basalt is
    /// closed, and Basalt stops.
    pub(crate) async fn forward(
        &self,
        mut answer: oneshot::Sender<Response>,
        method: &str,
        path: &str,
        body: &str,
    ) {
        let mut summary = ChatSummary::new(request_model(body).unwrap_or_default());
        let body = if self.chats_only {
            thinking::off_unless_asked(body)
        } else {
            body.into()
        };
        let ask = async {
            if is_read_path(path) {
                self.probe_upstream().await?;
            } else {
                self.wait_for_upstream().await?;
            }
            self.ask(method, path, &body).await
        };
        let asked = tokio::select! {
            asked = ask => asked,
            () = answer.closed() => Err(CLIENT_LEFT.to_string()),
        };
        let done = match asked {
            Ok((response, _upstream)) => {
                summary.status(response.status().as_u16());
                self.relay(response, answer, &mut summary).await
            }
            Err(err) => {
                let _ = answer.send(unavailable(&err));
                Err(err)
            }
        };
        if let Err(err) = &done {
            eprintln!("bloomery-daemon: passthrough failed: {err}");
        }
        if let (Some(journal), "POST") = (self.journal.clone(), method) {
            let write = move || summary.write(&journal, done.err());
            let _ = tokio::task::spawn_blocking(write).await;
        }
    }

    async fn probe_upstream(&self) -> Result<(), String> {
        let (host, port, _) = parse_base_url(&self.base_url)?;
        TcpStream::connect((host.as_str(), port))
            .await
            .map(|_| ())
            .map_err(|e| format!("Basalt at {host}:{port} is not reachable: {e}"))
    }

    /// How long Basalt may say nothing.
    fn patience(&self) -> Duration {
        Duration::from_secs(self.hold_secs.max(30))
    }

    /// Sends the request on, and returns once the head of the answer is
    /// there. The connection ends with what comes back beside it.
    async fn ask(
        &self,
        method: &str,
        path: &str,
        body: &str,
    ) -> Result<(hyper::Response<Incoming>, Upstream), String> {
        let (host, port, prefix) = parse_base_url(&self.base_url)?;
        let stream = TcpStream::connect((host.as_str(), port))
            .await
            .map_err(|e| format!("connect {host}:{port}: {e}"))?;
        let (mut send, connection) = hyper::client::conn::http1::Builder::new()
            .title_case_headers(true)
            .handshake(TokioIo::new(stream))
            .await
            .map_err(|e| format!("connect {host}:{port}: {e}"))?;
        let upstream = Upstream(tokio::spawn(async move {
            // Its errors reach whoever reads the answer.
            let _ = connection.await;
        }));
        let request = Request::builder()
            .method(method)
            .uri(join_path(&prefix, path))
            .header(header::HOST, format!("{host}:{port}"))
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONNECTION, "close")
            .body(Full::new(Bytes::copy_from_slice(body.as_bytes())))
            .map_err(|e| format!("write upstream: {e}"))?;
        let response = timeout(self.patience(), send.send_request(request))
            .await
            .map_err(|_| "read upstream: timed out".to_string())?
            .map_err(|e| format!("read upstream: {e}"))?;
        Ok((response, upstream))
    }

    /// Hands the answer to the client, each piece as it comes.
    async fn relay(
        &self,
        response: hyper::Response<Incoming>,
        answer: oneshot::Sender<Response>,
        summary: &mut ChatSummary,
    ) -> Result<(), String> {
        let (mut head, mut upstream) = response.into_parts();
        let mut end = StreamEnd::new(&head.headers);
        // These are about the connection to Basalt, not about the answer.
        for name in [
            header::CONNECTION,
            header::TRANSFER_ENCODING,
            header::TRAILER,
            header::UPGRADE,
            axum::http::HeaderName::from_static("keep-alive"),
        ] {
            head.headers.remove(name);
        }
        // Basalt ends its connection with the answer. So does this daemon,
        // for the client that takes that as the sign of its end.
        head.headers
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
        head.version = axum::http::Version::HTTP_11;
        let (client, body) = stream::body();
        let _ = answer.send(Response::from_parts(head, body));
        while !end.reached() {
            let frame = tokio::select! {
                frame = timeout(self.patience(), upstream.frame()) => frame,
                () = client.closed() => return Err(CLIENT_LEFT.to_string()),
            };
            let frame = frame
                .map_err(|_| "timed out".to_string())
                .and_then(|frame| frame.transpose().map_err(|e| e.to_string()));
            let data = match frame {
                Ok(None) => break,
                Ok(Some(frame)) => frame.into_data().unwrap_or_default(),
                Err(e) => {
                    let e = format!("read upstream: {e}");
                    client.break_off(&e).await;
                    return Err(e);
                }
            };
            summary.see(&data);
            end.see(&data);
            client
                .send(data)
                .await
                .map_err(|ClientLeft| CLIENT_LEFT.to_string())?;
        }
        Ok(())
    }

    async fn wait_for_upstream(&self) -> Result<(), String> {
        let (host, port, _) = parse_base_url(&self.base_url)?;
        let start = Instant::now();
        let hold = Duration::from_secs(self.hold_secs);
        loop {
            let swapping = crate::swap_gate::swap_lock_held(&self.lock_path);
            let restoring = restore_pending(&self.lock_path);
            // Hold new chats for the whole swap, including the drain window
            // while Basalt is still up and finishing an earlier reply.
            if !swapping && TcpStream::connect((host.as_str(), port)).await.is_ok() {
                return Ok(());
            }
            if !swapping && !restoring && start.elapsed() > Duration::from_secs(2) {
                return Err(format!("Basalt at {host}:{port} is not reachable"));
            }
            if start.elapsed() > hold {
                return Err(format!(
                    "timed out holding request until Basalt at {host}:{port} returned"
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

const CLIENT_LEFT: &str = "the client left";

/// The connection to Basalt. Dropped, it hangs up, and Basalt stops.
struct Upstream(tokio::task::JoinHandle<()>);

impl Drop for Upstream {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn is_read_path(path: &str) -> bool {
    matches!(path, "/health" | "/props" | "/slots" | "/metrics")
}

fn request_model(body: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    value.get("model")?.as_str().map(str::to_string)
}

fn parse_base_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("passthrough base_url must be http://..., got {url}"))?;
    let (hostport, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = if let Some((h, p)) = hostport.rsplit_once(':') {
        (
            h.to_string(),
            p.parse::<u16>()
                .map_err(|_| format!("bad passthrough port in {url}"))?,
        )
    } else {
        (hostport.to_string(), 80)
    };
    let prefix = if path.is_empty() {
        String::new()
    } else {
        format!("/{path}")
    };
    Ok((host, port, prefix.trim_end_matches('/').to_string()))
}

fn join_path(prefix: &str, path: &str) -> String {
    // Basalt serves /health, /props, and similar read endpoints at the
    // origin root. The configured base_url usually ends in /v1, which
    // must not be prepended to those paths.
    if !path.starts_with("/v1") {
        return path.to_string();
    }
    if prefix.is_empty() || prefix == "/v1" {
        path.to_string()
    } else {
        format!("{prefix}{path}")
    }
}

fn restore_pending(lock_path: &std::path::Path) -> bool {
    bloomery_swap::restore_pending(lock_path)
}

fn unavailable(detail: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": detail,
            "type": "server_error",
            "code": "basalt_unavailable"
        }
    });
    crate::http::json(502, &body)
}

/// Finds the end of an event stream that nothing else marks.
///
/// Basalt answers as HTTP/1.0, where the end of the connection is the end of
/// the answer, and can leave the connection open after the last event. Any
/// answer with a length or in chunks ends by itself.
struct StreamEnd {
    unmarked: bool,
    window: Vec<u8>,
    reached: bool,
}

const DONE: &[u8] = b"data: [DONE]";

impl StreamEnd {
    fn new(headers: &axum::http::HeaderMap) -> Self {
        let is_events = headers
            .get(header::CONTENT_TYPE)
            .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
        let marked = headers.contains_key(header::CONTENT_LENGTH)
            || headers.contains_key(header::TRANSFER_ENCODING);
        StreamEnd {
            unmarked: is_events && !marked,
            window: Vec::new(),
            reached: false,
        }
    }

    fn see(&mut self, bytes: &[u8]) {
        if !self.unmarked {
            return;
        }
        self.window.extend_from_slice(bytes);
        self.reached |= self.window.windows(DONE.len()).any(|w| w == DONE);
        // What is left can be the start of it.
        let over = self.window.len().saturating_sub(DONE.len() - 1);
        self.window.drain(..over);
    }

    fn reached(&self) -> bool {
        self.reached
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unmarked_stream_ends_at_its_last_event_wherever_it_is_cut() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        let text = b"data: {}\n\ndata: [DONE]\n\n";
        for cut in 0..text.len() {
            let mut end = StreamEnd::new(&headers);
            end.see(&text[..cut]);
            end.see(&text[cut..]);
            assert!(end.reached(), "cut at {cut}");
        }
        headers.insert(header::CONTENT_LENGTH, "40".parse().unwrap());
        let mut end = StreamEnd::new(&headers);
        end.see(text);
        assert!(!end.reached());
    }
}
