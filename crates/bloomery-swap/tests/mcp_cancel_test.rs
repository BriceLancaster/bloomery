//! MCP generate_image must honor notifications/cancelled and interrupt ComfyUI.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    if buf.is_empty() {
        return None;
    }
    let header_end = buf.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let content_length = head
        .lines()
        .find_map(|line| {
            let lower = line.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    Some((method, path))
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn write_fake_nvidia_smi(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("nvidia-smi");
    std::fs::write(
        &path,
        "#!/bin/sh\ncase \"$*\" in\n  *compute-apps*) echo \"\" ;;\n  *) echo 200 ;;\nesac\n",
    )
    .unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

#[test]
fn mcp_generate_image_honors_cancellation() {
    let comfy_port = free_port();
    let basalt_port = free_port();
    let interrupted = Arc::new(AtomicBool::new(false));
    let interrupted_flag = Arc::clone(&interrupted);
    let prompt_seen = Arc::new(AtomicBool::new(false));
    let prompt_flag = Arc::clone(&prompt_seen);
    thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", comfy_port)).expect("bind fake comfy");
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some((method, path)) = read_http_request(&mut stream) else {
                continue;
            };
            if method == "POST" && path == "/prompt" {
                prompt_flag.store(true, Ordering::SeqCst);
                write_json(&mut stream, 200, r#"{"prompt_id":"p1","node_errors":{}}"#);
            } else if method == "GET" && path.starts_with("/history/") {
                write_json(&mut stream, 200, r#"{}"#);
            } else if method == "POST" && path == "/interrupt" {
                interrupted_flag.store(true, Ordering::SeqCst);
                write_json(&mut stream, 200, r#"{}"#);
            } else if method == "GET" && path == "/system_stats" {
                write_json(&mut stream, 200, r#"{"system":{}}"#);
            } else {
                write_json(&mut stream, 404, r#"{"error":"not_found"}"#);
            }
        }
    });
    thread::sleep(Duration::from_millis(50));

    let dir = std::env::temp_dir().join(format!(
        "bloomery-mcp-cancel-{}-{}",
        std::process::id(),
        comfy_port
    ));
    std::fs::create_dir_all(&dir).unwrap();
    write_fake_nvidia_smi(&dir);
    let lock = dir.join("swap.lock");
    let workflow =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen-image-2.1-turbo.json");
    let path_env = format!(
        "{}:{}",
        dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let mut child = Command::new(bin)
        .arg("--mcp")
        .env("PATH", path_env)
        .env("BLOOMERY_SWAP_COMFY_PORT", comfy_port.to_string())
        .env("BLOOMERY_SWAP_BASALT_PORT", basalt_port.to_string())
        .env("BLOOMERY_SWAP_WORKFLOW", &workflow)
        .env("BLOOMERY_SWAP_LOCK", &lock)
        .env("HOME", &dir)
        .env("XDG_CONFIG_HOME", dir.join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bloomery-swap --mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut lines = BufReader::new(stdout).lines();

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let init = lines.next().expect("initialize response").unwrap();
    assert!(init.contains("bloomery-swap"), "{init}");

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
    )
    .unwrap();
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"generate_image","arguments":{{"prompt":"a red bicycle"}}}}}}"#
    )
    .unwrap();
    stdin.flush().unwrap();

    let start = Instant::now();
    while !prompt_seen.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        prompt_seen.load(Ordering::SeqCst),
        "MCP generate_image never submitted a ComfyUI prompt"
    );

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","method":"notifications/cancelled","params":{{"requestId":2,"reason":"user cancelled"}}}}"#
    )
    .unwrap();
    stdin.flush().unwrap();

    let deadline = Instant::now() + Duration::from_secs(4);
    while !interrupted.load(Ordering::SeqCst) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(
        interrupted.load(Ordering::SeqCst),
        "MCP cancellation must interrupt the in-progress ComfyUI generation"
    );
}
