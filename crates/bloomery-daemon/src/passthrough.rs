//! Transparent OpenAI passthrough to an external Basalt server.
//!
//! Requests for the configured Basalt model are forwarded without rewriting
//! the body. Streaming SSE is copied incrementally. While a GPU swap holds
//! the swap lock, chat requests wait until Basalt is reachable again.

use serde::Deserialize;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, SocketAddrV4, SocketAddrV6, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tiny_http::Request;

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

    /// `port` is the port `request` arrived on, which with the client's
    /// address names its connection (see [`close_client_connection`]).
    pub fn forward(&self, request: Request, port: u16, method: &str, path: &str, body: &str) {
        let mut summary = ChatSummary::new(request_model(body).unwrap_or_default());
        let body = if self.chats_only {
            thinking::off_unless_asked(body)
        } else {
            body.into()
        };
        let reachable = if is_read_path(path) {
            self.probe_upstream()
        } else {
            self.wait_for_upstream()
        };
        let done = match reachable {
            Ok(()) => self.forward_inner(request, port, method, path, &body, &mut summary),
            Err(err) => {
                write_error(request, port, 502, &err);
                Err(err)
            }
        };
        if let Err(err) = &done {
            eprintln!("bloomery-daemon: passthrough failed: {err}");
        }
        if let (Some(journal), "POST") = (&self.journal, method) {
            summary.write(journal, done.err());
        }
    }

    fn probe_upstream(&self) -> Result<(), String> {
        let (host, port, _) = parse_base_url(&self.base_url)?;
        TcpStream::connect((host.as_str(), port))
            .map(|_| ())
            .map_err(|e| format!("Basalt at {host}:{port} is not reachable: {e}"))
    }

    fn forward_inner(
        &self,
        request: Request,
        arrived_on: u16,
        method: &str,
        path: &str,
        body: &str,
        summary: &mut ChatSummary,
    ) -> Result<(), String> {
        let (host, port, prefix) = parse_base_url(&self.base_url)?;
        let upstream_path = join_path(&prefix, path);
        let mut upstream = TcpStream::connect((host.as_str(), port))
            .map_err(|e| format!("connect {host}:{port}: {e}"))?;
        upstream
            .set_read_timeout(Some(Duration::from_secs(self.hold_secs.max(30))))
            .ok();
        let req = format!(
            "{method} {upstream_path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        upstream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write upstream: {e}"))?;

        let client = request.remote_addr().copied();
        let mut writer = request.into_writer();
        let copied = copy_stream(&mut upstream, &mut writer, summary);
        writer.flush().ok();
        drop(writer);
        close_client_connection(client, arrived_on);
        let _ = upstream.shutdown(Shutdown::Both);
        copied
    }

    fn wait_for_upstream(&self) -> Result<(), String> {
        let (host, port, _) = parse_base_url(&self.base_url)?;
        let start = Instant::now();
        let hold = Duration::from_secs(self.hold_secs);
        loop {
            let swapping = crate::swap_gate::swap_lock_held(&self.lock_path);
            let restoring = restore_pending(&self.lock_path);
            // Hold new chats for the whole swap, including the drain window
            // while Basalt is still up and finishing an earlier reply.
            if !swapping && TcpStream::connect((host.as_str(), port)).is_ok() {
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
            std::thread::sleep(Duration::from_millis(100));
        }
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

fn write_error(request: Request, port: u16, status: u16, detail: &str) {
    let body = serde_json::json!({
        "error": {
            "message": detail,
            "type": "server_error",
            "code": "basalt_unavailable"
        }
    })
    .to_string();
    let client = request.remote_addr().copied();
    let mut writer = request.into_writer();
    let response = format!(
        "HTTP/1.1 {status} Bad Gateway\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = writer.write_all(response.as_bytes());
    let _ = writer.flush();
    drop(writer);
    close_client_connection(client, port);
}

/// tiny_http keeps an HTTP/1.1 connection open after `into_writer` unless the
/// client asked to close. Basalt replies are often HTTP/1.0 with no
/// Content-Length and no chunking, so curl waits for EOF. Closing the client
/// socket after the copied response lets every client finish, including
/// HTTP/1.1 keep-alive.
///
/// The connection is found by both of its ends. The client's address alone
/// is not enough: the system gives the same local port to connections that
/// go to different places, so it can also be the far end of some other
/// connection of this process, whose client would lose its reply.
fn close_client_connection(client: Option<SocketAddr>, port: u16) {
    let Some(peer) = client else {
        return;
    };
    let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
        return;
    };
    for entry in entries.flatten() {
        let Some(fd) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<i32>().ok())
        else {
            continue;
        };
        if fd_addr(fd, libc::getpeername) == Some(peer)
            && fd_addr(fd, libc::getsockname).map(|a| a.port()) == Some(port)
        {
            unsafe {
                libc::shutdown(fd, libc::SHUT_RDWR);
            }
        }
    }
}

/// `getpeername` or `getsockname`.
type NameOf =
    unsafe extern "C" fn(libc::c_int, *mut libc::sockaddr, *mut libc::socklen_t) -> libc::c_int;

/// The address of one end of `fd`, or `None` when it is not a TCP socket.
fn fd_addr(fd: i32, name_of: NameOf) -> Option<SocketAddr> {
    unsafe {
        let mut storage: libc::sockaddr_storage = std::mem::zeroed();
        let mut len = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        let rc = name_of(
            fd,
            &mut storage as *mut libc::sockaddr_storage as *mut libc::sockaddr,
            &mut len,
        );
        if rc != 0 {
            return None;
        }
        match i32::from(storage.ss_family) {
            libc::AF_INET => {
                let addr =
                    &*(&storage as *const libc::sockaddr_storage as *const libc::sockaddr_in);
                Some(SocketAddr::V4(SocketAddrV4::new(
                    Ipv4Addr::from(u32::from_be(addr.sin_addr.s_addr)),
                    u16::from_be(addr.sin_port),
                )))
            }
            libc::AF_INET6 => {
                let addr =
                    &*(&storage as *const libc::sockaddr_storage as *const libc::sockaddr_in6);
                Some(SocketAddr::V6(SocketAddrV6::new(
                    Ipv6Addr::from(addr.sin6_addr.s6_addr),
                    u16::from_be(addr.sin6_port),
                    u32::from_be(addr.sin6_flowinfo),
                    addr.sin6_scope_id,
                )))
            }
            _ => None,
        }
    }
}

fn copy_stream(
    upstream: &mut TcpStream,
    writer: &mut dyn Write,
    summary: &mut ChatSummary,
) -> Result<(), String> {
    let mut progress = ResponseProgress::new();
    let mut buf = [0u8; 8192];
    loop {
        if progress.complete() {
            break;
        }
        let n = upstream
            .read(&mut buf)
            .map_err(|e| format!("read upstream: {e}"))?;
        if n == 0 {
            break;
        }
        summary.see(&buf[..n]);
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("write client: {e}"))?;
        writer.flush().map_err(|e| format!("flush client: {e}"))?;
        progress.push(&buf[..n]);
    }
    Ok(())
}

/// Tracks whether the upstream HTTP response body is complete.
///
/// Streaming Basalt replies are often chunked and may keep the TCP
/// connection open after the last chunk. Copying until EOF would then
/// leave the client waiting. Completing on chunked end, Content-Length,
/// or an unframed SSE `[DONE]` lets the passthrough finish the client
/// response as soon as Basalt has finished it.
struct ResponseProgress {
    header_buf: Vec<u8>,
    headers_done: bool,
    chunked: bool,
    sse: bool,
    content_length: Option<usize>,
    body_seen: usize,
    chunk: ChunkParse,
    sse_window: Vec<u8>,
    sse_done: bool,
}

impl ResponseProgress {
    fn new() -> Self {
        Self {
            header_buf: Vec::new(),
            headers_done: false,
            chunked: false,
            sse: false,
            content_length: None,
            body_seen: 0,
            chunk: ChunkParse::new(),
            sse_window: Vec::new(),
            sse_done: false,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        if !self.headers_done {
            self.header_buf.extend_from_slice(bytes);
            if let Some(end) = find_header_end(&self.header_buf) {
                self.parse_headers(end);
                let body = self.header_buf[end..].to_vec();
                self.headers_done = true;
                self.header_buf.clear();
                self.push_body(&body);
            }
            return;
        }
        self.push_body(bytes);
    }

    fn parse_headers(&mut self, end: usize) {
        let headers = String::from_utf8_lossy(&self.header_buf[..end]);
        for line in headers.lines().skip(1) {
            let lower = line.to_ascii_lowercase();
            if let Some(value) = lower.strip_prefix("transfer-encoding:") {
                if value.contains("chunked") {
                    self.chunked = true;
                }
            } else if let Some(value) = lower.strip_prefix("content-length:") {
                self.content_length = value.trim().parse().ok();
            } else if let Some(value) = lower.strip_prefix("content-type:") {
                if value.contains("text/event-stream") {
                    self.sse = true;
                }
            }
        }
    }

    fn push_body(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.body_seen = self.body_seen.saturating_add(bytes.len());
        if self.chunked {
            self.chunk.feed(bytes);
        }
        if self.sse {
            self.sse_window.extend_from_slice(bytes);
            if self.sse_window.len() > 64 {
                let drain = self.sse_window.len() - 64;
                self.sse_window.drain(..drain);
            }
            if find_sse_done(&self.sse_window) {
                self.sse_done = true;
            }
        }
    }

    fn complete(&self) -> bool {
        if !self.headers_done {
            return false;
        }
        if self.chunked {
            return self.chunk.done;
        }
        if let Some(len) = self.content_length {
            return self.body_seen >= len;
        }
        self.sse && self.sse_done
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn find_sse_done(buf: &[u8]) -> bool {
    let text = String::from_utf8_lossy(buf);
    text.contains("data: [DONE]")
}

struct ChunkParse {
    phase: ChunkPhase,
    line: Vec<u8>,
    trailer_line_empty: bool,
    done: bool,
}

#[derive(Clone, Copy)]
enum ChunkPhase {
    Size,
    Data(usize),
    DataCr,
    DataLf,
    Trailer,
}

impl ChunkParse {
    fn new() -> Self {
        Self {
            phase: ChunkPhase::Size,
            line: Vec::new(),
            trailer_line_empty: true,
            done: false,
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.done {
                return;
            }
            match self.phase {
                ChunkPhase::Size => {
                    self.line.push(b);
                    if self.line.ends_with(b"\r\n") {
                        let size = chunk_size(&self.line[..self.line.len() - 2]);
                        self.line.clear();
                        if size == 0 {
                            self.phase = ChunkPhase::Trailer;
                            self.trailer_line_empty = true;
                        } else {
                            self.phase = ChunkPhase::Data(size);
                        }
                    }
                }
                ChunkPhase::Data(remaining) => {
                    if remaining <= 1 {
                        self.phase = ChunkPhase::DataCr;
                    } else {
                        self.phase = ChunkPhase::Data(remaining - 1);
                    }
                }
                ChunkPhase::DataCr => {
                    self.phase = ChunkPhase::DataLf;
                }
                ChunkPhase::DataLf => {
                    self.phase = ChunkPhase::Size;
                }
                ChunkPhase::Trailer => {
                    if b == b'\n' {
                        if self.trailer_line_empty {
                            self.done = true;
                        }
                        self.trailer_line_empty = true;
                    } else if b != b'\r' {
                        self.trailer_line_empty = false;
                    }
                }
            }
        }
    }
}

fn chunk_size(line: &[u8]) -> usize {
    let hex = line.split(|b| *b == b';').next().unwrap_or(line);
    let text = std::str::from_utf8(hex).unwrap_or("").trim();
    usize::from_str_radix(text, 16).unwrap_or(0)
}
