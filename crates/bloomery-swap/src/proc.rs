use crate::error::SwapError;
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Start `program` in a new session and reparent it away from this process.
///
/// `setsid -f` forks, starts the program as a session leader, and exits, so
/// the restored process is not a child of the swap, watchdog, or daemon that
/// launched it.
pub fn spawn_detached(program: &Path, stdout: File, stderr: File) -> Result<(), SwapError> {
    let status = Command::new("setsid")
        .arg("-f")
        .arg("--")
        .arg(program)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .status()
        .map_err(|e| SwapError::Host(format!("start detached {}: {e}", program.display())))?;
    if status.success() {
        Ok(())
    } else {
        Err(SwapError::Host(format!(
            "detached start of {} failed: {status}",
            program.display()
        )))
    }
}

pub fn port_open(host: &str, port: u16) -> bool {
    crate::http::port_open(host, port)
}

pub fn listener_pids(port: u16) -> Vec<u32> {
    let mut pids = Vec::new();
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = fs::read_to_string(table) else {
            continue;
        };
        let inodes = listen_inodes(&text, port);
        if inodes.is_empty() {
            continue;
        }
        pids.extend(pids_for_inodes(&inodes));
    }
    pids.sort_unstable();
    pids.dedup();
    pids
}

pub fn listen_inodes(table: &str, port: u16) -> Vec<u64> {
    let want = format!("{port:04X}");
    let mut inodes = Vec::new();
    for line in table.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        let local = cols[1];
        let state = cols[3];
        if state != "0A" {
            continue;
        }
        let Some((_, port_hex)) = local.rsplit_once(':') else {
            continue;
        };
        if port_hex.eq_ignore_ascii_case(&want) {
            if let Ok(inode) = cols[9].parse::<u64>() {
                inodes.push(inode);
            }
        }
    }
    inodes
}

fn pids_for_inodes(inodes: &[u64]) -> Vec<u32> {
    let mut pids = Vec::new();
    let Ok(proc) = fs::read_dir("/proc") else {
        return pids;
    };
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let fd_dir = entry.path().join("fd");
        let Ok(fds) = fs::read_dir(fd_dir) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(target) = fs::read_link(fd.path()) else {
                continue;
            };
            let text = target.to_string_lossy();
            if let Some(inode) = text
                .strip_prefix("socket:[")
                .and_then(|s| s.strip_suffix(']'))
                .and_then(|s| s.parse::<u64>().ok())
            {
                if inodes.contains(&inode) {
                    pids.push(pid);
                    break;
                }
            }
        }
    }
    pids
}

pub fn cmdline(pid: u32) -> String {
    fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " "))
        .unwrap_or_default()
}

pub fn children_of(pid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let Ok(proc) = fs::read_dir("/proc") else {
        return out;
    };
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Some(child) = name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{child}/stat")) else {
            continue;
        };
        if parent_pid(&stat) == Some(pid) {
            out.push(child);
        }
    }
    out
}

fn parent_pid(stat: &str) -> Option<u32> {
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().nth(1)?.parse().ok()
}

fn process_state(stat: &str) -> Option<char> {
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().next()?.chars().next()
}

pub fn descendants(pid: u32) -> Vec<u32> {
    let mut all = vec![pid];
    let mut i = 0;
    while i < all.len() {
        for child in children_of(all[i]) {
            if !all.contains(&child) {
                all.push(child);
            }
        }
        i += 1;
    }
    all
}

pub fn signal_pids(pids: &[u32], sig: i32) {
    for pid in pids {
        unsafe {
            libc::kill(*pid as i32, sig);
        }
    }
}

fn reap_if_child(pid: u32) {
    unsafe {
        libc::waitpid(pid as i32, std::ptr::null_mut(), libc::WNOHANG);
    }
}

/// True when `pid` is gone or is a zombie waiting to be reaped.
///
/// `/proc/<pid>` still exists for a zombie, so existence alone is not
/// liveness. If this process is the parent, a non-blocking wait also
/// reaps the child so the zombie does not linger.
pub fn pid_is_gone(pid: u32) -> bool {
    reap_if_child(pid);
    match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        Ok(stat) => process_state(&stat) == Some('Z'),
    }
}

pub fn wait_gone(pids: &[u32], timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if pids.iter().all(|pid| pid_is_gone(*pid)) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

pub fn stop_matching(
    port: u16,
    timeout: Duration,
    matches: impl Fn(&str) -> bool,
    label: &str,
) -> Result<(), SwapError> {
    if !crate::http::port_open("127.0.0.1", port) && listener_pids(port).is_empty() {
        return Ok(());
    }
    let pids = listener_pids(port);
    if pids.is_empty() {
        return Err(SwapError::Host(format!(
            "{label} port {port} is open but the listener pid was not found"
        )));
    }
    let mut targets = Vec::new();
    for pid in pids {
        let cmd = cmdline(pid);
        if !matches(&cmd) {
            return Err(SwapError::Host(format!(
                "refusing to stop pid {pid} on port {port}: cmdline does not look like {label}"
            )));
        }
        targets.extend(descendants(pid));
    }
    targets.sort_unstable();
    targets.dedup();
    signal_pids(&targets, libc::SIGTERM);
    if wait_gone(&targets, timeout) {
        return Ok(());
    }
    signal_pids(&targets, libc::SIGKILL);
    if wait_gone(&targets, Duration::from_secs(5)) {
        Ok(())
    } else {
        Err(SwapError::Host(format!(
            "{label} processes still alive after SIGKILL: {targets:?}"
        )))
    }
}
