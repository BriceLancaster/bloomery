//! Stopping the daemon: replies under way are finished, the engine is let go
//! of, and a stop that cannot finish still ends. GPU-free.

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bloomery_daemon::http::serve_shared;
use bloomery_daemon::stop::stop;
use common::pager::{fresh_dir, pager_in};

fn soon(ms: u64) -> Instant {
    Instant::now() + Duration::from_millis(ms)
}

#[test]
fn the_engine_is_let_go_of_once_the_pager_is_free() {
    let (pager, _, _) = pager_in(&fresh_dir("bloomery-stop-free"), 16, None);
    let pager = Arc::new(Mutex::new(pager));
    let (_, handle) = serve_shared(Arc::clone(&pager), 0);

    // A task between two requests: nobody to join, but the pager is in use.
    let task = pager.lock().unwrap();
    assert!(!stop(&handle, &pager, soon(100)));
    assert!(!task.substrate().calls().contains(&"close".to_string()));
    drop(task);

    assert!(stop(&handle, &pager, soon(5_000)));
    let closed = pager.lock().unwrap().substrate().calls().to_vec();
    assert_eq!(closed.iter().filter(|c| *c == "close").count(), 1);
}

/// A failing test must not leave its daemon running.
#[cfg(not(feature = "llama"))]
struct KilledOnDrop(std::process::Child);

#[cfg(not(feature = "llama"))]
impl Drop for KilledOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The real daemon in front of a slow Basalt, asked to stop halfway through
/// a reply. Built with `llama` it needs a GPU to start at all.
#[cfg(not(feature = "llama"))]
#[test]
fn a_reply_under_way_is_finished_before_the_daemon_ends() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    let basalt = TcpListener::bind("127.0.0.1:0").unwrap();
    let basalt_port = basalt.local_addr().unwrap().port();
    let (asked, was_asked) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for mut stream in basalt.incoming().flatten() {
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let is_chat = buf[..n].starts_with(b"POST");
            if is_chat {
                asked.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(700));
            }
            let body = r#"{"loaded":true,"late":"but whole"}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });

    let dir = fresh_dir("bloomery-stop-signal");
    let port = {
        let free = TcpListener::bind("127.0.0.1:0").unwrap();
        free.local_addr().unwrap().port()
    };
    let config = dir.join("bloomery.toml");
    std::fs::write(
        &config,
        format!(
            r#"
port = {port}
data_dir = "{dir}"
tier = {{ name = "test", emulated = false }}
assay = {{ enabled = false, python = "python3" }}

[models]

[passthrough]
enabled = true
base_url = "http://127.0.0.1:{basalt_port}"
model = "m"
lock_path = "{dir}/swap.lock"
"#,
            dir = dir.display()
        ),
    )
    .unwrap();
    let mut daemon = KilledOnDrop(
        std::process::Command::new(env!("CARGO_BIN_EXE_bloomery-daemon"))
            .arg("--config")
            .arg(&config)
            .spawn()
            .unwrap(),
    );

    let deadline = soon(10_000);
    let mut chat = loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => break stream,
            Err(e) => assert!(Instant::now() < deadline, "the daemon never served: {e}"),
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    write!(
        chat,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    was_asked.recv_timeout(Duration::from_secs(10)).unwrap();

    // SAFETY: a plain kill(2) on the child this test started and has not
    // waited for yet, so the id is still its own.
    unsafe { libc::kill(daemon.0.id() as i32, libc::SIGTERM) };
    let mut reply = String::new();
    chat.read_to_string(&mut reply).unwrap();
    assert!(reply.contains("but whole"), "{reply:?}");
    assert_eq!(daemon.0.wait().unwrap().code(), Some(0));
}
