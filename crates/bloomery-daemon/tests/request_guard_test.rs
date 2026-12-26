//! What a web page can and cannot do to the daemon, over a real socket: the
//! checks in `request_guard` run before any route, so each test asserts on
//! the agent list afterwards, not only on the status code.

use std::io::{Read, Write};
use std::net::TcpStream;

use bloomery_daemon::request_guard::HttpConfig;
use bloomery_daemon::test_support::{serve_fake, serve_fake_with_http};

const CREATE: &str = r#"{"model":"qwen","window_cap":2048}"#;

/// One request with exactly the headers given, so a test controls whether
/// `Host` and `Content-Type` are there at all.
fn send(port: u16, method: &str, path: &str, headers: &[&str], body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
    for line in headers {
        head.push_str(line);
        head.push_str("\r\n");
    }
    if !body.is_empty() {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    write!(stream, "{head}\r\n{body}").unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let status = raw.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = raw.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    (status, body.to_string())
}

fn agent_count(port: u16, extra: &[&str]) -> usize {
    let mut headers = vec!["Host: localhost"];
    headers.extend_from_slice(extra);
    let (status, body) = send(port, "GET", "/status", &headers, "");
    assert_eq!(status, 200, "{body}");
    let status: serde_json::Value = serde_json::from_str(&body).unwrap();
    status["agents"].as_array().unwrap().len()
}

const JSON: &str = "Content-Type: application/json";

#[test]
fn a_local_program_is_answered_whatever_loopback_name_it_uses() {
    let (port, handle) = serve_fake();
    for host in [
        "Host: localhost".to_string(),
        format!("Host: 127.0.0.1:{port}"),
        format!("Host: [::1]:{port}"),
    ] {
        let (status, body) = send(port, "POST", "/agents", &[&host, JSON], CREATE);
        assert_eq!(status, 201, "{host}: {body}");
    }
    // HTTP/1.0 clients send no Host, and no browser leaves it out.
    let (status, body) = send(port, "GET", "/health", &[], "");
    assert_eq!(status, 200, "{body}");
    handle.shutdown();
}

#[test]
fn a_rebound_name_cannot_read_or_write() {
    let (port, handle) = serve_fake();
    let host = format!("Host: evil.example:{port}");
    for (method, path, body) in [
        ("GET", "/status", ""),
        ("GET", "/health", ""),
        ("GET", "/v1/models", ""),
        ("POST", "/agents", CREATE),
    ] {
        let (status, answer) = send(port, method, path, &[&host, JSON], body);
        assert_eq!(status, 403, "{method} {path}: {answer}");
        assert!(answer.contains("host_not_allowed"), "{answer}");
        assert!(!answer.contains("budget"), "{answer}");
    }
    assert_eq!(agent_count(port, &[]), 0);
    handle.shutdown();
}

#[test]
fn a_web_page_is_refused_by_its_origin() {
    let (port, handle) = serve_fake();
    let host = "Host: localhost";
    for origin in [
        "Origin: https://evil.example",
        "Origin: http://localhost.evil.example",
        "Origin: null",
    ] {
        let (status, body) = send(port, "POST", "/agents", &[host, origin, JSON], CREATE);
        assert_eq!(status, 403, "{origin}: {body}");
        assert!(body.contains("origin_not_allowed"), "{body}");
        // The browser's question before a cross-site JSON request.
        let (status, _) = send(port, "OPTIONS", "/agents", &[host, origin], "");
        assert_eq!(status, 403, "{origin}");
    }
    // A bodyless POST needs no content type, so only the origin stops it.
    let (status, _) = send(
        port,
        "POST",
        "/agents/a1/suspend",
        &[host, "Origin: https://evil.example"],
        "",
    );
    assert_eq!(status, 403);
    let local = "Origin: http://localhost:3000";
    let (status, body) = send(port, "POST", "/agents", &[host, local, JSON], CREATE);
    assert_eq!(status, 201, "{body}");
    assert_eq!(agent_count(port, &[]), 1);
    handle.shutdown();
}

#[test]
fn a_body_must_be_declared_as_json() {
    let (port, handle) = serve_fake();
    let host = "Host: localhost";
    for headers in [
        vec![host],
        vec![host, "Content-Type: text/plain"],
        vec![host, "Content-Type: application/x-www-form-urlencoded"],
        vec![host, "Content-Type: text/plain; x=application/json"],
    ] {
        let (status, body) = send(port, "POST", "/agents", &headers, CREATE);
        assert_eq!(status, 415, "{headers:?}: {body}");
        assert!(body.contains("Content-Type: application/json"), "{body}");
    }
    assert_eq!(agent_count(port, &[]), 0);

    let charset = "Content-Type: application/json; charset=utf-8";
    let (status, body) = send(port, "POST", "/agents", &[host, charset], CREATE);
    assert_eq!(status, 201, "{body}");
    let id = serde_json::from_str::<serde_json::Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    // No body, so nothing to declare.
    let (status, body) = send(port, "DELETE", &format!("/agents/{id}"), &[host], "");
    assert_eq!(status, 204, "{body}");
    handle.shutdown();
}

#[test]
fn v1_refusals_have_the_openai_error_shape() {
    let (port, handle) = serve_fake();
    let (status, body) = send(
        port,
        "POST",
        "/v1/chat/completions",
        &["Host: localhost"],
        r#"{"model":"qwen","messages":[]}"#,
    );
    assert_eq!(status, 415);
    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "json_required");
    assert!(body["error"]["message"].is_string());
    handle.shutdown();
}

#[test]
fn the_config_can_let_another_name_and_page_in() {
    let (port, handle) = serve_fake_with_http(HttpConfig {
        allowed_hosts: vec!["host.docker.internal".into()],
        allowed_origins: vec!["https://ui.example".into()],
        token: None,
    });
    let host = "Host: host.docker.internal:8181";
    let page = "Origin: https://ui.example";
    let (status, body) = send(port, "POST", "/agents", &[host, page, JSON], CREATE);
    assert_eq!(status, 201, "{body}");
    let other = "Origin: https://ui.example.evil";
    let (status, _) = send(port, "POST", "/agents", &[host, other, JSON], CREATE);
    assert_eq!(status, 403);
    handle.shutdown();
}

#[test]
fn a_configured_token_is_required_everywhere_but_health() {
    let (port, handle) = serve_fake_with_http(HttpConfig {
        token: Some("s3cret".into()),
        ..HttpConfig::default()
    });
    let host = "Host: localhost";
    for headers in [
        vec![host, JSON],
        vec![host, JSON, "Authorization: Bearer s3cre"],
        vec![host, JSON, "Authorization: Bearer s3cretx"],
        vec![host, JSON, "Authorization: Basic s3cret"],
    ] {
        let (status, body) = send(port, "POST", "/agents", &headers, CREATE);
        assert_eq!(status, 401, "{headers:?}: {body}");
        assert!(!body.contains("s3cret"), "{body}");
        let (status, _) = send(port, "GET", "/v1/models", &headers, "");
        assert_eq!(status, 401, "{headers:?}");
    }
    let (status, _) = send(port, "GET", "/health", &[host], "");
    assert_eq!(status, 200);

    let auth = "Authorization: Bearer s3cret";
    let (status, body) = send(port, "POST", "/agents", &[host, JSON, auth], CREATE);
    assert_eq!(status, 201, "{body}");
    assert_eq!(agent_count(port, &[auth]), 1);
    handle.shutdown();
}
