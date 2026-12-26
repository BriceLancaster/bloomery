use crate::error::SwapError;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub struct HttpResponse {
    pub status: u16,
    pub body: String,
}

pub fn request(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout: Duration,
) -> Result<HttpResponse, SwapError> {
    request_with_token(host, port, method, path, body, None, timeout)
}

/// [`request`] with an `Authorization: Bearer` header when `token` is set.
pub fn request_with_token(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    token: Option<&str>,
    timeout: Duration,
) -> Result<HttpResponse, SwapError> {
    let mut stream = TcpStream::connect((host, port))
        .map_err(|e| SwapError::Host(format!("connect {host}:{port}: {e}")))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| SwapError::Io(e.to_string()))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| SwapError::Io(e.to_string()))?;
    let payload = body.unwrap_or("");
    let auth = token.map_or(String::new(), |t| format!("Authorization: Bearer {t}\r\n"));
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| SwapError::Host(format!("write {path}: {e}")))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| SwapError::Host(format!("read {path}: {e}")))?;
    parse_response(&raw)
}

pub fn port_open(host: &str, port: u16) -> bool {
    TcpStream::connect((host, port)).is_ok()
}

fn parse_response(raw: &[u8]) -> Result<HttpResponse, SwapError> {
    let text = String::from_utf8_lossy(raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| SwapError::Host("HTTP response missing header terminator".into()))?;
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| SwapError::Host("HTTP response missing status".into()))?;
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body)?
    } else {
        body.to_string()
    };
    Ok(HttpResponse { status, body })
}

fn decode_chunked(body: &str) -> Result<String, SwapError> {
    let mut rest = body;
    let mut out = String::new();
    loop {
        let (size_line, after) = rest
            .split_once("\r\n")
            .ok_or_else(|| SwapError::Host("chunked body truncated".into()))?;
        let size = usize::from_str_radix(size_line.trim(), 16)
            .map_err(|_| SwapError::Host("chunked size is not hex".into()))?;
        if size == 0 {
            break;
        }
        if after.len() < size {
            return Err(SwapError::Host("chunked body shorter than size".into()));
        }
        out.push_str(&after[..size]);
        rest = after[size..].strip_prefix("\r\n").unwrap_or(&after[size..]);
    }
    Ok(out)
}
