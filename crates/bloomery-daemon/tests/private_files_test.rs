//! What is said to an agent is for this user only (`private`): the files of a
//! new daemon, those its engine writes, and those an older version left open.

mod common;

use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bloomery_core::journal::Journal;
use bloomery_daemon::agents::ImageStore;
use bloomery_daemon::pager::Pager;
use bloomery_substrate::fake::FakeSubstrate;
use common::pager::{fresh_dir, meta, ok, write_gguf};

const FOLDERS: [&str; 4] = ["agents", "images", "journal", "memory"];

fn set_mode(path: &Path, mode: u32) {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
}

/// The folders of `data` and their files that others can do anything with.
/// Says how many files it saw.
fn open_to_others(data: &Path) -> (Vec<PathBuf>, usize) {
    let (mut open, mut files) = (Vec::new(), 0);
    for folder in FOLDERS.map(|name| data.join(name)) {
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        let inside: Vec<_> = entries.map(|entry| entry.unwrap().path()).collect();
        files += inside.len();
        open.extend(inside.into_iter().chain([folder]).filter(|path| {
            let mode = std::fs::metadata(path).unwrap().permissions().mode();
            mode & 0o077 != 0
        }));
    }
    (open, files)
}

/// What a version before this one left, readable for everybody.
fn leave_open(data: &Path, files: &[&str]) {
    for file in files.iter().map(|file| data.join(file)) {
        let folder = file.parent().unwrap();
        std::fs::create_dir_all(folder).unwrap();
        set_mode(folder, 0o755);
        if !file.exists() {
            std::fs::write(&file, "").unwrap();
        }
        set_mode(&file, 0o644);
    }
}

fn pager(data: &Path, writes_files: bool) -> Pager<FakeSubstrate> {
    std::fs::create_dir_all(data.join("journal")).unwrap();
    set_mode(&data.join("journal"), 0o700);
    let journal = Journal::open(&data.join("journal/boot-1.jsonl")).unwrap();
    let images = ImageStore::open(&data.join("images")).unwrap();
    let mut fake = FakeSubstrate::new();
    (0..4).for_each(|_| fake.script_reply(ok("r")));
    fake.enable_token_log(true);
    if writes_files {
        fake.save_images_to_files();
    }
    let mut p = Pager::new(fake, journal, images, Box::new(|| Some(1 << 30)));
    let gguf = write_gguf(data, "m.gguf", b"weights");
    p.register_model("m", &gguf, meta(1), None).unwrap();
    p.keep_agents(&data.join("agents"), 30).unwrap();
    p
}

/// Both for an engine that hands its images over and one that writes them.
#[test]
fn nobody_else_can_open_what_an_agent_leaves() {
    for writes_files in [false, true] {
        let data = fresh_dir(&format!("bloomery-private-new-{writes_files}"));
        let mut p = pager(&data, writes_files);
        let id = p.create_agent("m", 70, None, 1_000).unwrap().id;
        p.infer(&id, "my secret", 16, None).unwrap();
        p.close();
        // The journal, the agent and its image.
        assert_eq!(open_to_others(&data), (vec![], 3), "{writes_files}");
    }
}

/// The agent an older version saved is closed to others, and still comes back.
#[test]
fn an_agent_an_older_version_left_open_is_closed_at_the_next_start() {
    let first = fresh_dir("bloomery-private-old");
    let mut p = pager(&first, false);
    let id = p.create_agent("m", 70, None, 1_000).unwrap().id;
    p.infer(&id, "my secret", 16, None).unwrap();
    p.close();
    // A copy, because the pager's end deletes its images.
    let data = fresh_dir("bloomery-private-old-next");
    for folder in ["agents", "images"] {
        std::fs::create_dir(data.join(folder)).unwrap();
        for file in std::fs::read_dir(first.join(folder)).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), data.join(folder).join(file.file_name())).unwrap();
            let name = format!("{folder}/{}", file.file_name().to_str().unwrap());
            leave_open(&data, &[&name]);
        }
    }
    assert_eq!(open_to_others(&data).0.len(), 4);

    let mut p = pager(&data, false);
    assert_eq!(open_to_others(&data), (vec![], 3));
    p.infer(&id, "which?", 16, None).unwrap();
    let calls = p.substrate().calls();
    assert!(calls.iter().any(|c| c.starts_with("load_state")));
}

/// The real daemon closes the journals and the memory store it finds.
#[test]
fn a_started_daemon_has_closed_its_journals_and_its_memory() {
    let data = fresh_dir("bloomery-private-daemon");
    leave_open(
        &data,
        &[
            "journal/boot-1.jsonl",
            "journal/tasks.jsonl",
            "memory/episodes.jsonl",
        ],
    );
    let port = {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        free.local_addr().unwrap().port()
    };
    let config = data.join("bloomery.toml");
    let text = format!(
        r#"
port = {port}
data_dir = "{dir}"
tier = {{ name = "test", emulated = false }}
assay = {{ enabled = false, python = "python3" }}
[models]
[passthrough]
enabled = true
base_url = "http://127.0.0.1:1"
model = "m"
lock_path = "{dir}/swap.lock"
"#,
        dir = data.display()
    );
    std::fs::write(&config, text).unwrap();
    let mut daemon = std::process::Command::new(env!("CARGO_BIN_EXE_bloomery-daemon"))
        .arg("--config")
        .arg(&config)
        .spawn()
        .unwrap();
    let end = Instant::now() + Duration::from_secs(10);
    while TcpStream::connect(("127.0.0.1", port)).is_err() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(20));
    }
    let found = open_to_others(&data);
    daemon.kill().unwrap();
    daemon.wait().unwrap();
    // And the journal of this start.
    assert_eq!(found, (vec![], 4));
}
