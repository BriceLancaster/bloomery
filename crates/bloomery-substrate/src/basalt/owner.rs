//! Which daemon opened a Basalt session.
//!
//! A session outlives the daemon that opened it and keeps its slot, so a
//! killed daemon would leave the next one a Basalt with no room. Every
//! session is opened under a label that names its process, and a label whose
//! process is gone marks a session that nobody will drop.

use serde::Deserialize;
use serde_json::json;

use super::{http_json, BasaltSubstrate, SessionCreated};
use crate::SubstrateError;

#[derive(Deserialize)]
struct SessionList {
    sessions: Vec<ListedSession>,
}

#[derive(Deserialize)]
struct ListedSession {
    session_id: String,
    owner: Option<String>,
}

/// This process's label, or `None` where the system does not say enough to
/// tell a dead process from a living one.
///
/// The start time tells the process from a later one with the same id. The
/// boot and the PID namespace say where the id means anything at all: Basalt
/// may serve daemons in containers and on other machines.
pub(super) fn own_label() -> Option<String> {
    let pid = std::process::id();
    Some(format!("{}:{pid}-{}", place()?, start_time(pid)?))
}

/// Everything of a label before the process id.
fn place() -> Option<String> {
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let boot = boot.trim().get(..8)?;
    let namespace = std::fs::read_link("/proc/self/ns/pid").ok()?;
    let namespace: String = namespace
        .to_str()?
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    Some(format!("bloomery:{boot}:{namespace}"))
}

/// Field 22 of `/proc/<pid>/stat`. The second field is the program's name,
/// which may hold spaces and parentheses, so the count starts after it.
fn start_time(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, after_name) = stat.rsplit_once(')')?;
    after_name.split_whitespace().nth(19)?.parse().ok()
}

/// Whether `owner` names a process of this machine that has ended. Anything
/// that cannot be told, another program's label included, is not.
pub(super) fn is_gone(owner: &str) -> bool {
    let Some(process) = place().and_then(|p| owner.strip_prefix(&p)?.strip_prefix(':')) else {
        return false;
    };
    let Some((pid, started)) = process.split_once('-') else {
        return false;
    };
    let (Ok(pid), Ok(started)) = (pid.parse::<u32>(), started.parse::<u64>()) else {
        return false;
    };
    start_time(pid) != Some(started)
}

impl BasaltSubstrate {
    /// Opens a session under this process's label. When Basalt has no slot
    /// left, sessions of ended daemons are dropped first and it is asked
    /// once more.
    pub(super) fn open_session(&self, model: &str, n_ctx: u32) -> Result<String, SubstrateError> {
        let mut body = json!({ "model": model, "n_ctx": n_ctx });
        if let Some(label) = own_label() {
            body["owner"] = label.into();
        }
        let body = body.to_string();
        let ask = || {
            http_json("POST", &self.origin(), "/v1/native/sessions", Some(&body))
                .map_err(SubstrateError::Context)
        };
        let (mut status, mut text) = ask()?;
        if status != 200 && text.contains("no free native slot") && self.drop_orphans() > 0 {
            (status, text) = ask()?;
        }
        if status != 200 {
            return Err(SubstrateError::Context(format!(
                "create session HTTP {status}: {text}"
            )));
        }
        let created: SessionCreated = serde_json::from_str(&text)
            .map_err(|e| SubstrateError::Context(format!("create session JSON: {e}")))?;
        Ok(created.session_id)
    }

    /// Drops the sessions of daemons that ended without dropping them, and
    /// says how many. A Basalt without a session list has none to offer.
    pub(super) fn drop_orphans(&self) -> usize {
        let Ok((200, text)) = http_json("GET", &self.origin(), "/v1/native/sessions", None) else {
            return 0;
        };
        let Ok(list) = serde_json::from_str::<SessionList>(&text) else {
            return 0;
        };
        let dropped = list
            .sessions
            .iter()
            .filter(|s| s.owner.as_deref().is_some_and(is_gone))
            .filter(|s| self.drop_session(&s.session_id).is_ok())
            .count();
        if dropped > 0 {
            eprintln!(
                "bloomery-substrate: dropped {dropped} Basalt session(s) of a daemon that ended"
            );
        }
        dropped
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn a_label_outlives_its_process_only_as_gone() {
        let own = own_label().unwrap();
        assert!(own.len() <= 64, "Basalt takes 64 characters: {own}");
        assert!(!is_gone(&own));

        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        let label = format!("{}:{pid}-{}", place().unwrap(), start_time(pid).unwrap());
        assert!(!is_gone(&label));
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(is_gone(&label));
    }

    #[test]
    fn a_reused_process_id_does_not_keep_a_session() {
        let pid = std::process::id();
        let earlier = start_time(pid).unwrap() - 1;
        assert!(is_gone(&format!("{}:{pid}-{earlier}", place().unwrap())));
    }

    #[test]
    fn labels_from_elsewhere_are_left_alone() {
        for owner in [
            "",
            "someone",
            "bloomery",
            "bloomery:00000000:1:999999999-1",
            &format!("{}:x-1", place().unwrap()),
            &format!("{}:999999999", place().unwrap()),
        ] {
            assert!(!is_gone(owner), "{owner}");
        }
    }
}
