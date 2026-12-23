use bloomery_swap::proc::{pid_is_gone, wait_gone};
use std::fs;
use std::process::Command;
use std::time::{Duration, Instant};

fn process_state(pid: u32) -> Option<char> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after = stat.rsplit_once(')')?.1;
    after.split_whitespace().next()?.chars().next()
}

fn wait_until_zombie(pid: u32) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if process_state(pid) == Some('Z') {
            return;
        }
        if Instant::now() >= deadline {
            panic!("pid {pid} did not become a zombie");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
#[allow(clippy::zombie_processes)]
fn zombie_child_is_treated_as_gone() {
    let child = Command::new("sleep")
        .arg("0.05")
        .spawn()
        .expect("spawn sleep");
    let pid = child.id();
    wait_until_zombie(pid);
    assert!(
        fs::metadata(format!("/proc/{pid}")).is_ok(),
        "zombie must still have a /proc entry before wait_gone reaps it"
    );
    assert!(pid_is_gone(pid), "zombie must count as gone");
    drop(child);
}

#[test]
#[allow(clippy::zombie_processes)]
fn wait_gone_returns_for_unreaped_exited_child() {
    let child = Command::new("sleep")
        .arg("0.05")
        .spawn()
        .expect("spawn sleep");
    let pid = child.id();
    let start = Instant::now();
    assert!(
        wait_gone(&[pid], Duration::from_secs(2)),
        "wait_gone must not treat a zombie as still alive"
    );
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "wait_gone should return as soon as the child exits"
    );
}

#[test]
fn wait_gone_does_not_treat_live_process_as_gone() {
    let mut child = Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn sleep");
    let pid = child.id();
    assert!(!pid_is_gone(pid));
    assert!(!wait_gone(&[pid], Duration::from_millis(250)));
    let _ = child.kill();
    let _ = child.wait();
}
