use bloomery_swap::config::EngineKind;
use bloomery_swap::host::Host;
use bloomery_swap::journal::{journal_path_for, read_journal, write_journal, RestoreJournal};
use bloomery_swap::live::LiveHost;
use bloomery_swap::proc::listener_pids;
use bloomery_swap::recover::recover_abandoned;
use bloomery_swap::SwapConfig;
use std::fs;
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// A port that nothing listens on and no other test here gets.
///
/// It is not found by binding one: a process that another test starts at that
/// moment has the socket too until it runs its program, and the port stays
/// taken after we let go of it. It lies below the range that the system picks
/// from for others.
fn free_port() -> u16 {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    loop {
        let n = std::process::id() * 16 + NEXT.fetch_add(1, Ordering::Relaxed);
        let port = 20_000 + (n % 12_000) as u16;
        if TcpStream::connect(("127.0.0.1", port)).is_err() {
            return port;
        }
    }
}

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-swap-llama-{}-{}",
        tag,
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_llama_launcher(dir: &Path, port: u16) -> PathBuf {
    let path = dir.join("start-llama-server.sh");
    let script = format!(
        "#!/bin/sh\npython3 - llama-server <<'PY'\nimport socket\ns=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\ns.bind(('127.0.0.1', {port})); s.listen(16)\nwhile True:\n    c,a=s.accept(); c.close()\nPY\n"
    );
    fs::write(&path, script).unwrap();
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).unwrap();
    path
}

fn wait_port(port: u16, up: bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let open = TcpStream::connect(("127.0.0.1", port)).is_ok();
        if open == up {
            return;
        }
        if Instant::now() >= deadline {
            panic!(
                "port {port} did not become {}",
                if up { "open" } else { "closed" }
            );
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn llama_cfg(dir: &Path, port: u16) -> SwapConfig {
    SwapConfig {
        engine: EngineKind::LlamaCpp,
        llama_port: port,
        llama_launcher: write_llama_launcher(dir, port),
        llama_log: dir.join("llama-server.log"),
        llama_match: "llama-server".into(),
        lock_path: dir.join("swap.lock"),
        ready_wait_secs: 5,
        stop_wait_secs: 2,
        poll_ms: 50,
        ..SwapConfig::default()
    }
}

fn start_llama(cfg: &SwapConfig) {
    let status = std::process::Command::new(&cfg.llama_launcher)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("start fake llama-server");
    std::mem::forget(status);
    wait_port(cfg.llama_port, true);
}

fn kill_listeners(port: u16) {
    for pid in listener_pids(port) {
        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
    }
}

#[test]
fn llama_cpp_stop_and_restore_restart_the_server() {
    let dir = tempfile_dir("stop-start");
    let port = free_port();
    let cfg = llama_cfg(&dir, port);
    start_llama(&cfg);
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(cfg.clone(), abort);

    assert!(host.basalt_running().unwrap());
    host.stop_basalt().expect("stop llama.cpp");
    wait_port(port, false);
    assert!(!host.basalt_running().unwrap());

    host.start_basalt().expect("restore llama.cpp");
    wait_port(port, true);
    assert!(host.basalt_running().unwrap());
    kill_listeners(port);
}

#[test]
fn llama_cpp_stop_refuses_a_listener_that_is_not_llama_server() {
    let dir = tempfile_dir("refuse");
    let port = free_port();
    let cfg = llama_cfg(&dir, port);
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            drop(stream);
        }
    });
    wait_port(port, true);
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(cfg, abort);
    let err = host
        .stop_basalt()
        .expect_err("must refuse foreign listener");
    let text = err.to_string();
    assert!(
        text.contains("llama.cpp") || text.contains("llama-server"),
        "{text}"
    );
    assert!(TcpStream::connect(("127.0.0.1", port)).is_ok());
}

#[test]
fn recover_restarts_llama_cpp_from_the_restore_journal() {
    let dir = tempfile_dir("recover");
    let port = free_port();
    let cfg = llama_cfg(&dir, port);
    let journal = RestoreJournal::from_config(&cfg, true, false);
    write_journal(&journal_path_for(&cfg), &journal).unwrap();
    let stored = read_journal(&journal_path_for(&cfg))
        .unwrap()
        .expect("journal");
    assert_eq!(stored.engine, EngineKind::LlamaCpp);
    assert_eq!(stored.llama_port, port);

    let restored = recover_abandoned(&cfg).expect("recover llama.cpp");
    assert!(restored);
    wait_port(port, true);
    kill_listeners(port);
}
