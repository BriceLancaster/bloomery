//! The check every request passes before its body is read: is this a local
//! program, or a web page the operator happens to have open?
//!
//! Binding `127.0.0.1` keeps other machines out. It does not keep a browser
//! on *this* machine out, and a browser runs code from whatever page is
//! open. Two ways in matter:
//!
//! - **A plain cross-site POST.** A page may send `text/plain` anywhere
//!   without asking first. It cannot read the answer, but it does not need
//!   to: the body was parsed as JSON whatever its declared type, so a page
//!   could remove agents, spend their budgets, or, with `tasks_enabled`, start
//!   a task that runs commands in the workspace. The `Origin` check refuses
//!   the page, and requiring `application/json` means a browser must send a
//!   preflight `OPTIONS` first, which this daemon never approves.
//! - **DNS rebinding.** A page on `evil.example` points that name at
//!   `127.0.0.1` and becomes same-origin with the daemon, free to read
//!   answers too. The connection arrives on loopback, but `Host` still says
//!   `evil.example`, so the `Host` check refuses it.
//!
//! Programs are unaffected: they send a loopback `Host` and no `Origin`.
//! The optional token is for a different worry, other *users* of the same
//! machine, and is off unless configured.

use std::net::IpAddr;

use serde_json::{json, Value};
use tiny_http::Request;

/// `[http]` in the daemon config. Everything defaults to loopback only and
/// no token, so an existing config gets the web page block without a change.
#[derive(Clone, Default, serde::Deserialize)]
#[serde(default)]
pub struct HttpConfig {
    /// Extra names a client may put in `Host`, without a port. Needed only
    /// when a client reaches this daemon by another name, such as
    /// `host.docker.internal` from a container.
    pub allowed_hosts: Vec<String>,
    /// Extra `Origin` values to accept, exactly as the browser sends them
    /// (`https://ui.example`, or `null` for a page opened from a file). A
    /// page that is allowed here can do everything a local program can.
    pub allowed_origins: Vec<String>,
    /// When set, every request except `GET /health` must send
    /// `Authorization: Bearer <token>`.
    pub token: Option<String>,
}

/// Written out so that printing a [`crate::config::Config`] cannot print the
/// token with it.
impl std::fmt::Debug for HttpConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpConfig")
            .field("allowed_hosts", &self.allowed_hosts)
            .field("allowed_origins", &self.allowed_origins)
            .field("token", &self.token.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl HttpConfig {
    /// Settings that would silently not do what they say, refused at load.
    ///
    /// The boot probe is assay calling this daemon's own `/v1`, and assay has
    /// no way to send a token. Allowing both would lock the daemon out of its
    /// own probe and leave every model unprofiled, with a 401 as the only clue.
    pub fn validate(&self, assay_enabled: bool) -> Result<(), String> {
        let Some(token) = &self.token else {
            return Ok(());
        };
        if token.is_empty() || !token.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(
                "[http] token must be printable ASCII with no spaces, and not empty \
                 (leave the key out to run without a token)"
                    .to_string(),
            );
        }
        if assay_enabled {
            return Err(
                "[http] token cannot be combined with [assay] enabled = true: the boot probe \
                 calls this daemon and cannot send a token"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Why a request was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    Host(String),
    Origin(String),
    Token,
    ContentType(Option<String>),
}

impl Refusal {
    pub fn status(&self) -> u16 {
        match self {
            Refusal::Host(_) | Refusal::Origin(_) => 403,
            Refusal::Token => 401,
            Refusal::ContentType(_) => 415,
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Refusal::Host(_) => "host_not_allowed",
            Refusal::Origin(_) => "origin_not_allowed",
            Refusal::Token => "token_required",
            Refusal::ContentType(_) => "json_required",
        }
    }

    fn detail(&self) -> String {
        match self {
            Refusal::Host(host) => format!(
                "Host {host:?} is not a loopback name; add it to [http] allowed_hosts if a \
                 client of yours uses it"
            ),
            Refusal::Origin(origin) => format!(
                "requests from the web page origin {origin:?} are refused; add it to [http] \
                 allowed_origins if that page is yours"
            ),
            Refusal::Token => {
                "send the configured [http] token as `Authorization: Bearer <token>`".to_string()
            }
            Refusal::ContentType(sent) => format!(
                "a request with a body must send `Content-Type: application/json` (got {})",
                sent.as_deref().unwrap_or("none")
            ),
        }
    }

    /// The error body, in the shape the client of that surface parses.
    pub fn body(&self, v1: bool) -> Value {
        if v1 {
            json!({ "error": {
                "type": "invalid_request_error",
                "code": self.code(),
                "message": self.detail(),
            }})
        } else {
            json!({ "error": self.code(), "detail": self.detail() })
        }
    }
}

/// The value of `name`, or `None` when the request does not carry it.
fn header<'r>(request: &'r Request, name: &'static str) -> Option<&'r str> {
    request
        .headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str())
}

/// `localhost`, or a literal address in the loopback range.
fn is_loopback_name(name: &str) -> bool {
    let bare = name
        .strip_prefix('[')
        .and_then(|n| n.strip_suffix(']'))
        .unwrap_or(name);
    name.eq_ignore_ascii_case("localhost")
        || bare.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Splits the port off a `Host` value or an origin's authority. A port that
/// is not a number leaves the text whole, so it matches nothing.
fn without_port(authority: &str) -> &str {
    match authority.rsplit_once(':') {
        // `[::1]` has colons of its own; only what follows the `]` is a port.
        Some((name, port)) if !port.contains(']') && port.bytes().all(|b| b.is_ascii_digit()) => {
            name
        }
        _ => authority,
    }
}

/// The checks that need only the headers, run before the body is read.
///
/// A missing `Host` is allowed: HTTP/1.0 clients leave it out, and no
/// browser does.
pub fn check_headers(cfg: &HttpConfig, request: &Request, is_health: bool) -> Result<(), Refusal> {
    for host in request.headers().iter().filter(|h| h.field.equiv("Host")) {
        let host = host.value.as_str();
        let name = without_port(host);
        let allowed = is_loopback_name(name)
            || cfg
                .allowed_hosts
                .iter()
                .any(|h| h.eq_ignore_ascii_case(name));
        if !allowed {
            return Err(Refusal::Host(host.to_string()));
        }
    }
    if let Some(origin) = header(request, "Origin") {
        let local = origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .is_some_and(|authority| is_loopback_name(without_port(authority)));
        let allowed = local
            || cfg
                .allowed_origins
                .iter()
                .any(|o| o.eq_ignore_ascii_case(origin));
        if !allowed {
            return Err(Refusal::Origin(origin.to_string()));
        }
    }
    if let (Some(token), false) = (&cfg.token, is_health) {
        let sent = header(request, "Authorization").and_then(bearer);
        if !sent.is_some_and(|sent| same_bytes(sent.as_bytes(), token.as_bytes())) {
            return Err(Refusal::Token);
        }
    }
    Ok(())
}

/// The check that applies only to a request that carries a body. A suspend
/// or a delete has none, and needs no content type.
pub fn check_content_type(request: &Request, body: &str) -> Result<(), Refusal> {
    // The declared length counts too: a body that is not UTF-8 reads as empty.
    if body.is_empty() && request.body_length().unwrap_or(0) == 0 {
        return Ok(());
    }
    let sent = header(request, "Content-Type");
    let is_json = sent
        .and_then(|v| v.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"));
    if is_json {
        Ok(())
    } else {
        Err(Refusal::ContentType(sent.map(str::to_string)))
    }
}

fn bearer(value: &str) -> Option<&str> {
    let (scheme, token) = value.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
}

/// Compares without stopping at the first difference, so the time taken does
/// not tell a caller how much of a guess was right.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_names_are_recognised_with_and_without_a_port() {
        for host in [
            "localhost",
            "LOCALHOST:8181",
            "127.0.0.1",
            "127.0.0.1:8181",
            "127.1.2.3:1",
            "[::1]",
            "[::1]:8181",
        ] {
            assert!(is_loopback_name(without_port(host)), "{host}");
        }
    }

    #[test]
    fn names_that_only_look_like_loopback_are_not() {
        for host in [
            "",
            "evil.example",
            "localhost.evil.example",
            "127.0.0.1.evil.example:8181",
            "evil.example:localhost",
            "localhost:80@evil.example",
            "0.0.0.0:8181",
            "192.168.1.5:8181",
            "[::]:8181",
        ] {
            assert!(!is_loopback_name(without_port(host)), "{host}");
        }
    }

    #[test]
    fn the_token_never_shows_in_debug_output() {
        let cfg = HttpConfig {
            token: Some("hunter2".into()),
            ..HttpConfig::default()
        };
        assert!(!format!("{cfg:?}").contains("hunter2"));
    }

    #[test]
    fn a_token_the_daemon_could_not_honour_is_refused_at_load() {
        let with = |token: &str| HttpConfig {
            token: Some(token.into()),
            ..HttpConfig::default()
        };
        assert!(HttpConfig::default().validate(true).is_ok());
        assert!(with("s3cret").validate(false).is_ok());
        assert!(with("").validate(false).is_err());
        assert!(with("two words").validate(false).is_err());
        let err = with("s3cret").validate(true).unwrap_err();
        assert!(err.contains("[assay]"), "{err}");
    }
}
