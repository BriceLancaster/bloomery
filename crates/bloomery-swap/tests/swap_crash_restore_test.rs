use bloomery_swap::chats::established_in_table;
use bloomery_swap::journal::{journal_path_for, write_journal, RestoreJournal};
use bloomery_swap::live::spawn_restore_watchdog_with;
use bloomery_swap::lock::restore_path;
use bloomery_swap::recover::{
    process_starttime, recover_abandoned, watchdog_pid_path, watchdog_running,
};
use bloomery_swap::SwapConfig;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn write_launcher(dir: &Path, port: u16) -> PathBuf {
    let path = dir.join("start-basalt.sh");
    let script = format!(
        "#!/bin/sh\npython3 - <<'PY'\nimport socket\ns=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\ns.bind(('127.0.0.1', {port})); s.listen(16)\nwhile True:\n    c,a=s.accept(); c.close()\nPY\n"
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

fn test_cfg(dir: &Path, basalt_port: u16, comfy_port: u16) -> SwapConfig {
    SwapConfig {
        basalt_port,
        comfy_port,
        basalt_launcher: write_launcher(dir, basalt_port),
        basalt_log: dir.join("basalt.log"),
        lock_path: dir.join("swap.lock"),
        ready_wait_secs: 5,
        stop_wait_secs: 2,
        ..SwapConfig::default()
    }
}

fn write_owed_restore(cfg: &SwapConfig, basalt_was_running: bool, started_comfy: bool) {
    let journal = RestoreJournal::from_config(cfg, basalt_was_running, started_comfy);
    write_journal(&journal_path_for(cfg), &journal).unwrap();
}

#[test]
fn recover_starts_basalt_when_a_swap_owed_restore() {
    let dir = tempfile_dir("owed");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port);
    write_owed_restore(&cfg, true, false);
    assert!(TcpStream::connect(("127.0.0.1", basalt_port)).is_err());

    let restored = recover_abandoned(&cfg).expect("recover");
    assert!(restored);
    wait_port(basalt_port, true);
    assert!(!restore_path(&cfg.lock_path).exists());
}

#[test]
fn recover_does_not_start_basalt_the_user_had_stopped() {
    let dir = tempfile_dir("left-stopped");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port);
    write_owed_restore(&cfg, false, false);

    let restored = recover_abandoned(&cfg).expect("recover");
    assert!(!restored);
    thread::sleep(Duration::from_millis(200));
    assert!(
        TcpStream::connect(("127.0.0.1", basalt_port)).is_err(),
        "must not start Basalt when it was already stopped"
    );
}

#[test]
fn watchdog_restores_basalt_after_the_swap_process_is_killed() {
    let dir = tempfile_dir("watch");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port);
    write_owed_restore(&cfg, true, false);

    let mut parent = Command::new("sleep")
        .arg("30")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("fake swap parent");
    let pid = parent.id();
    let starttime = process_starttime(pid).expect("starttime");
    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let journal = journal_path_for(&cfg);
    let mut watchdog = Command::new(bin)
        .arg("--watch-restore")
        .arg(&journal)
        .arg(pid.to_string())
        .arg(starttime)
        .env("BLOOMERY_SWAP_BASALT_PORT", basalt_port.to_string())
        .env("BLOOMERY_SWAP_BASALT_LAUNCHER", &cfg.basalt_launcher)
        .env("BLOOMERY_SWAP_LOCK", &cfg.lock_path)
        .env("BLOOMERY_SWAP_COMFY_PORT", comfy_port.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("watchdog");

    parent.kill().unwrap();
    let _ = parent.wait();
    wait_port(basalt_port, true);
    let _ = watchdog.wait();
}

#[test]
fn watchdog_exits_when_the_restore_journal_is_cleared() {
    let dir = tempfile_dir("watch-clear");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port);
    write_owed_restore(&cfg, true, false);
    let journal = journal_path_for(&cfg);
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_bloomery-swap"));
    spawn_restore_watchdog_with(&bin, &journal, None).expect("spawn watchdog");
    assert!(watchdog_running(&journal), "watchdog should be recorded");
    let first = fs::read_to_string(watchdog_pid_path(&journal)).unwrap();
    spawn_restore_watchdog_with(&bin, &journal, None).expect("second spawn");
    let second = fs::read_to_string(watchdog_pid_path(&journal)).unwrap();
    assert_eq!(first, second, "must not stack a second idle watchdog");

    fs::remove_file(&journal).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if !watchdog_running(&journal) {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("watchdog stayed alive after the restore journal was cleared");
}

#[test]
fn recover_refuses_while_user_comfy_is_still_running() {
    let dir = tempfile_dir("comfy-conflict");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port);
    let listener = TcpListener::bind(("127.0.0.1", comfy_port)).unwrap();
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0u8; 8];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(b"ok");
        }
    });
    wait_port(comfy_port, true);
    write_owed_restore(&cfg, true, false);

    let err = recover_abandoned(&cfg).expect_err("conflict");
    let text = err.to_string();
    assert!(text.contains("ComfyUI is still running"), "{text}");
    assert!(TcpStream::connect(("127.0.0.1", basalt_port)).is_err());
    assert!(restore_path(&cfg.lock_path).exists());
}

#[test]
fn established_table_counts_only_live_local_sockets() {
    let table = "\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
   0: 0100007F:1F91 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1\n\
   1: 0100007F:1F91 0100007F:C001 01 00000000:00000000 00:00000000 00000000     0        0 2\n\
   2: 0100007F:1F90 0100007F:C002 01 00000000:00000000 00:00000000 00000000     0        0 3\n";
    assert_eq!(established_in_table(table, 8081), 1);
}

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-swap-crash-{}-{}-{}",
        tag,
        std::process::id(),
        free_port()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}
