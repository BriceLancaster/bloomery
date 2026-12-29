//! Session images that go to files, against a small fake Basalt: through its
//! folder where it names one, and over HTTP where it does not.
#![cfg(feature = "basalt")]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use bloomery_substrate::basalt::{BasaltConfig, BasaltSubstrate};
use bloomery_substrate::{CtxHandle, Substrate, SubstrateError, SESSION_GONE, STATE_SIZE_MISMATCH};

const RAM_SHORT: &str =
    r#"{"error":{"code":"ram_short","message":"RAM is short for the session image"}}"#;

#[derive(Default)]
struct State {
    next: u64,
    sessions: HashMap<String, Vec<u8>>,
    /// The folder it names in its geometry.
    dir: Option<PathBuf>,
    /// Answers every save and load.
    refusal: Option<(u16, &'static str)>,
    /// Ends the connection after this many bytes of an image.
    cut_at: Option<usize>,
    /// Method and path of every request about an image.
    asked: Vec<String>,
}

struct Fake {
    url: String,
    state: Arc<Mutex<State>>,
}

impl Fake {
    fn start(dir: Option<&Path>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let state = Arc::new(Mutex::new(State {
            dir: dir.map(Path::to_path_buf),
            ..State::default()
        }));
        let served = Arc::clone(&state);
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                reader.read_line(&mut request).unwrap();
                let (mut line, mut len) = (String::new(), 0);
                while reader.read_line(&mut line).unwrap() > 2 {
                    if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = n.trim().parse().unwrap();
                    }
                    line.clear();
                }
                let mut body = vec![0; len];
                reader.read_exact(&mut body).unwrap();
                let mut words = request.split_whitespace();
                let (method, path) = (words.next().unwrap(), words.next().unwrap());
                let mut st = served.lock().unwrap();
                let (status, answer) = st.answer(method, path, body);
                let sent = match st.cut_at {
                    Some(at) if method == "GET" && path.ends_with("/state") => &answer[..at],
                    _ => &answer[..],
                };
                let head = format!(
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\n\r\n",
                    answer.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(sent);
            }
        });
        Self { url, state }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }
}

impl State {
    fn answer(&mut self, method: &str, path: &str, body: Vec<u8>) -> (u16, Vec<u8>) {
        if path == "/health" {
            return (200, br#"{"loaded":true}"#.to_vec());
        }
        if path.starts_with("/v1/native/geometry") {
            let geometry = serde_json::json!({
                "kv_bytes_per_token": 8, "running_bytes": 8, "slots": 1, "window": 64, "state_dir": self.dir,
            });
            return (200, geometry.to_string().into_bytes());
        }
        if (method, path) == ("POST", "/v1/native/sessions") {
            self.next += 1;
            let id = format!("s{}", self.next);
            self.sessions.insert(id.clone(), b"fresh".to_vec());
            return (200, format!(r#"{{"session_id":"{id}"}}"#).into_bytes());
        }
        let Some((id, op)) = path
            .strip_prefix("/v1/native/sessions/")
            .and_then(|rest| rest.split_once('/'))
        else {
            return (404, b"not found".to_vec());
        };
        self.asked.push(format!("{method} {op}"));
        if let Some((status, text)) = self.refusal {
            return (status, text.as_bytes().to_vec());
        }
        let Some(session) = self.sessions.get_mut(id) else {
            return (
                404,
                br#"{"error":{"message":"unknown native session"}}"#.to_vec(),
            );
        };
        let file = |dir: &Option<PathBuf>| {
            let asked: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let name = asked["file"].as_str().unwrap();
            let plain = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
            assert!(name.chars().all(plain) && name.len() <= 200, "{name}");
            dir.as_ref().unwrap().join(name)
        };
        match (method, op) {
            ("GET", "state") => (200, session.clone()),
            ("PUT", "state") => {
                *session = body;
                (204, Vec::new())
            }
            ("POST", "save") => {
                std::fs::write(file(&self.dir), session).unwrap();
                (200, b"{}".to_vec())
            }
            ("POST", "load") => {
                *session = std::fs::read(file(&self.dir)).unwrap();
                (200, b"{}".to_vec())
            }
            _ => (404, b"not found".to_vec()),
        }
    }
}

struct Setup {
    fake: Fake,
    s: BasaltSubstrate,
    ctx: CtxHandle,
    shared: PathBuf,
    /// Where the caller wants the image.
    image: PathBuf,
}

fn setup(name: &str, shares: bool) -> Setup {
    let dir = std::env::temp_dir().join(format!("bloomery-basalt-image-{name}-{shares}"));
    let _ = std::fs::remove_dir_all(&dir);
    let shared = dir.join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    let fake = Fake::start(shares.then_some(shared.as_path()));
    let mut s = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(fake.url.clone()),
        ..BasaltConfig::default()
    });
    let model = s.load_model(Path::new("/tmp/qwen4.basalt"), 99).unwrap();
    let ctx = s.create_context(model, 64).unwrap();
    // Larger than any buffer on the way.
    let session: Vec<u8> = (0..3_000_001u32).map(|i| (i % 251) as u8).collect();
    fake.state().sessions.insert("s1".into(), session);
    Setup {
        fake,
        s,
        ctx,
        shared,
        image: dir.join("a1.kvimg"),
    }
}

fn entries(dir: &Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

fn state_message<T: std::fmt::Debug>(r: Result<T, SubstrateError>) -> String {
    match r {
        Err(SubstrateError::State(msg)) => msg,
        other => panic!("expected a refused image, got {other:?}"),
    }
}

/// Through the folder nothing of the image goes over HTTP.
#[test]
fn an_image_goes_to_a_file_and_back() {
    for (shares, asked) in [
        (true, ["POST save", "POST load"]),
        (false, ["GET state", "PUT state"]),
    ] {
        let mut t = setup("round-trip", shares);
        let held = t.fake.state().sessions["s1"].clone();
        let len = t.s.save_state_to(t.ctx, &t.image).unwrap();
        assert_eq!(len, Some(held.len() as u64));
        assert_eq!(std::fs::read(&t.image).unwrap(), held);

        t.fake.state().sessions.insert("s1".into(), Vec::new());
        t.s.load_state_from(t.ctx, &t.image).unwrap();
        assert_eq!(t.fake.state().sessions["s1"], held);
        assert_eq!(t.fake.state().asked, asked);
        assert!(t.image.exists(), "a load leaves the file");
        assert_eq!(entries(&t.shared), 0);
    }
}

#[test]
fn a_refused_image_leaves_no_file_and_loses_none() {
    for shares in [true, false] {
        let mut t = setup("refused", shares);
        t.fake.state().refusal = Some((507, RAM_SHORT));
        let msg = state_message(t.s.save_state_to(t.ctx, &t.image));
        assert!(msg.contains("RAM is short"), "{msg}");
        assert!(!msg.contains(SESSION_GONE) && !msg.contains(STATE_SIZE_MISMATCH));
        assert!(!t.image.exists());

        std::fs::write(&t.image, b"saved").unwrap();
        let msg = state_message(t.s.load_state_from(t.ctx, &t.image));
        assert!(msg.contains("RAM is short"), "{msg}");
        assert!(!msg.contains(SESSION_GONE) && !msg.contains(STATE_SIZE_MISMATCH));
        assert_eq!(std::fs::read(&t.image).unwrap(), b"saved");
        assert_eq!(entries(&t.shared), 0);
    }
}

#[test]
fn a_lost_session_is_told_on_a_save_and_opened_again_for_a_load() {
    for shares in [true, false] {
        let mut t = setup("lost", shares);
        t.fake.state().sessions.clear();
        let msg = state_message(t.s.save_state_to(t.ctx, &t.image));
        assert!(msg.contains(SESSION_GONE), "{msg}");
        assert!(!t.image.exists());

        std::fs::write(&t.image, b"saved").unwrap();
        t.s.load_state_from(t.ctx, &t.image).unwrap();
        assert_eq!(t.fake.state().sessions["s2"], b"saved");
    }
}

/// Basalt stopped in the middle of a save.
#[test]
fn half_an_image_is_not_kept() {
    let mut t = setup("cut", false);
    t.fake.state().cut_at = Some(2_000_000);
    let msg = state_message(t.s.save_state_to(t.ctx, &t.image));
    assert!(msg.contains("cut short: 2000000 of 3000001"), "{msg}");
    assert!(!t.image.exists());
}

/// What a killed daemon left in Basalt's folder goes at the next start;
/// everything else there is somebody's.
#[cfg(target_os = "linux")]
#[test]
fn a_dead_daemons_files_leave_basalts_folder() {
    let t = setup("sweep", true);
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
    let ns = std::fs::read_link("/proc/self/ns/pid").unwrap();
    let ns: String = ns
        .to_str()
        .unwrap()
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    let place = format!("bloomery_{}_{ns}", &boot[..8]);
    let dead = t
        .shared
        .join(format!("{place}_{}-1.1.kvimg", std::process::id()));
    let other = t.shared.join("someone.kvimg");
    for f in [&dead, &other] {
        std::fs::write(f, b"x").unwrap();
    }
    let mut next = BasaltSubstrate::new(BasaltConfig {
        base_url: Some(t.fake.url.clone()),
        ..BasaltConfig::default()
    });
    next.load_model(Path::new("/tmp/qwen4.basalt"), 99).unwrap();
    assert!(!dead.exists());
    assert!(other.exists());
}
