use bloomery_swap::host::Host;
use bloomery_swap::journal::{journal_path_for, write_journal, RestoreJournal};
use bloomery_swap::live::LiveHost;
use bloomery_swap::proc::{descendants, listener_pids, stop_matching};
use bloomery_swap::recover::{process_starttime, recover_abandoned};
use bloomery_swap::SwapConfig;
use std::fs;
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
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

fn write_launcher(dir: &Path, port: u16, start_delay_ms: u64) -> PathBuf {
    let path = dir.join("start-basalt.sh");
    let script = format!(
        "#!/bin/sh\npython3 - basalt <<'PY'\nimport socket, time\ntime.sleep({delay})\ns=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\ns.bind(('127.0.0.1', {port})); s.listen(16)\nwhile True:\n    c,a=s.accept(); c.close()\nPY\n",
        delay = start_delay_ms as f64 / 1000.0,
        port = port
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

fn test_cfg(dir: &Path, basalt_port: u16, comfy_port: u16, start_delay_ms: u64) -> SwapConfig {
    SwapConfig {
        basalt_port,
        comfy_port,
        basalt_launcher: write_launcher(dir, basalt_port, start_delay_ms),
        basalt_log: dir.join("basalt.log"),
        lock_path: dir.join("swap.lock"),
        ready_wait_secs: 5,
        stop_wait_secs: 2,
        poll_ms: 50,
        ..SwapConfig::default()
    }
}

fn write_owed_restore(cfg: &SwapConfig) {
    let journal = RestoreJournal::from_config(cfg, true, false);
    write_journal(&journal_path_for(cfg), &journal).unwrap();
}

fn parent_pid(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().nth(1)?.parse().ok()
}

fn is_descendant_of(pid: u32, ancestor: u32) -> bool {
    if pid == ancestor {
        return true;
    }
    descendants(ancestor).contains(&pid)
}

fn assert_independent_of(pid: u32, restorer: u32) {
    assert!(
        !is_descendant_of(pid, restorer),
        "restored Basalt pid {pid} is still in the process tree of restorer {restorer}"
    );
    let mut current = pid;
    for _ in 0..16 {
        let Some(parent) = parent_pid(current) else {
            break;
        };
        assert_ne!(
            parent, restorer,
            "restored Basalt pid {pid} still has restorer {restorer} in its parent chain"
        );
        if parent <= 1 {
            break;
        }
        current = parent;
    }
}

fn restored_basalt_pids(port: u16) -> Vec<u32> {
    let pids = listener_pids(port);
    assert!(!pids.is_empty(), "Basalt listener pid was not found");
    pids
}

fn cmdline(pid: u32) -> String {
    fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " "))
        .unwrap_or_default()
}

fn find_pids_with_cmd(needle: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let Ok(proc) = fs::read_dir("/proc") else {
        return out;
    };
    for entry in proc.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|s| s.parse().ok()) else {
            continue;
        };
        if cmdline(pid).contains(needle) {
            out.push(pid);
        }
    }
    out
}

fn wait_for_cmd(needle: &str) -> Vec<u32> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let pids = find_pids_with_cmd(needle);
        if !pids.is_empty() {
            return pids;
        }
        if Instant::now() >= deadline {
            panic!("process with cmdline containing {needle} did not start");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn kill_tree(pid: u32) {
    let mut tree = descendants(pid);
    tree.sort_unstable();
    tree.dedup();
    for target in tree.iter().rev() {
        unsafe {
            libc::kill(*target as i32, libc::SIGKILL);
        }
    }
}

fn stop_fake_basalt(port: u16) {
    let _ = stop_matching(
        port,
        Duration::from_secs(2),
        |cmd| cmd.contains("basalt"),
        "Basalt",
    );
    wait_port(port, false);
}

fn tempfile_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-swap-detach-{}-{}-{}",
        tag,
        std::process::id(),
        free_port()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn recover_leaves_basalt_independent_of_the_recover_process() {
    let dir = tempfile_dir("recover");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port, 0);
    write_owed_restore(&cfg);

    let restored = recover_abandoned(&cfg).expect("recover");
    assert!(restored);
    wait_port(basalt_port, true);

    let restorer = std::process::id();
    for pid in restored_basalt_pids(basalt_port) {
        assert_independent_of(pid, restorer);
    }

    stop_fake_basalt(basalt_port);
}

#[test]
fn cli_recover_leaves_basalt_running_after_the_recover_process_exits() {
    let dir = tempfile_dir("cli-recover");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port, 0);
    write_owed_restore(&cfg);

    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let status = Command::new(bin)
        .arg("--recover")
        .env("BLOOMERY_SWAP_BASALT_PORT", basalt_port.to_string())
        .env("BLOOMERY_SWAP_BASALT_LAUNCHER", &cfg.basalt_launcher)
        .env("BLOOMERY_SWAP_LOCK", &cfg.lock_path)
        .env("BLOOMERY_SWAP_COMFY_PORT", comfy_port.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("recover");
    assert!(status.success(), "recover should succeed");
    wait_port(basalt_port, true);
    thread::sleep(Duration::from_millis(200));
    assert!(
        TcpStream::connect(("127.0.0.1", basalt_port)).is_ok(),
        "restored Basalt must keep running after --recover exits"
    );

    stop_fake_basalt(basalt_port);
}

#[test]
fn live_host_restore_leaves_basalt_independent_of_the_host_process() {
    let dir = tempfile_dir("live-host");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port, 0);
    let abort = Arc::new(AtomicBool::new(false));
    let mut host = LiveHost::new(cfg, abort);

    host.start_basalt().expect("start Basalt");
    wait_port(basalt_port, true);

    let restorer = std::process::id();
    for pid in restored_basalt_pids(basalt_port) {
        assert_independent_of(pid, restorer);
    }

    host.stop_basalt()
        .expect("later stop must still find Basalt");
    wait_port(basalt_port, false);
}

#[test]
fn mcp_restored_basalt_survives_the_mcp_process_tree_being_killed() {
    let dir = tempfile_dir("mcp-tree");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let cfg = test_cfg(&dir, basalt_port, comfy_port, 0);
    write_owed_restore(&cfg);

    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let mut mcp = Command::new(bin)
        .arg("--mcp")
        .env("BLOOMERY_SWAP_BASALT_PORT", basalt_port.to_string())
        .env("BLOOMERY_SWAP_BASALT_LAUNCHER", &cfg.basalt_launcher)
        .env("BLOOMERY_SWAP_LOCK", &cfg.lock_path)
        .env("BLOOMERY_SWAP_COMFY_PORT", comfy_port.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("mcp");
    let mcp_pid = mcp.id();
    wait_port(basalt_port, true);
    assert!(
        mcp.try_wait().unwrap().is_none(),
        "MCP server must still be running after leftover restore"
    );

    for pid in restored_basalt_pids(basalt_port) {
        assert_independent_of(pid, mcp_pid);
    }

    kill_tree(mcp_pid);
    let _ = mcp.wait();
    thread::sleep(Duration::from_millis(200));
    assert!(
        TcpStream::connect(("127.0.0.1", basalt_port)).is_ok(),
        "restored Basalt must keep running after the MCP process tree is killed"
    );

    stop_fake_basalt(basalt_port);
}

#[test]
fn watchdog_restored_basalt_survives_the_watchdog_process_tree_being_killed() {
    let dir = tempfile_dir("watch-tree");
    let basalt_port = free_port();
    let comfy_port = free_port();
    let mut cfg = test_cfg(&dir, basalt_port, comfy_port, 1500);
    cfg.poll_ms = 500;
    write_owed_restore(&cfg);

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
    let watchdog_pid = watchdog.id();

    parent.kill().unwrap();
    let _ = parent.wait();
    let started = wait_for_cmd(&cfg.basalt_launcher.display().to_string());
    assert!(
        watchdog.try_wait().unwrap().is_none(),
        "watchdog must still be running when Basalt comes back so the tree kill is meaningful"
    );

    for pid in started {
        assert_independent_of(pid, watchdog_pid);
    }
    wait_port(basalt_port, true);
    for pid in restored_basalt_pids(basalt_port) {
        assert_independent_of(pid, watchdog_pid);
    }

    kill_tree(watchdog_pid);
    let _ = watchdog.wait();
    thread::sleep(Duration::from_millis(200));
    assert!(
        TcpStream::connect(("127.0.0.1", basalt_port)).is_ok(),
        "watchdog-restored Basalt must keep running after the watchdog process tree is killed"
    );

    stop_fake_basalt(basalt_port);
}
