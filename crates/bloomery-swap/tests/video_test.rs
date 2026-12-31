//! `--video` and the MCP tool `generate_video`, against a fake ComfyUI.

use bloomery_swap::config::{Media, SoundNodes, SwapConfig, VideoConfig, VideoWorkflow};
use bloomery_swap::{comfy, SwapError};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::thread;

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n and the rest of a picture";

/// Every request the fake got, with the starting picture or video as it was
/// on disk when the prompt arrived.
#[derive(Default)]
struct Seen {
    requests: Vec<(String, Value)>,
    source: Option<Vec<u8>>,
}

struct Comfy {
    port: u16,
    dir: PathBuf,
    seen: Arc<Mutex<Seen>>,
}

impl Comfy {
    /// A ComfyUI whose finished prompt has `entry` as its history.
    fn start(tag: &str, entry: Value) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let dir = std::env::temp_dir().join(format!("bloomery-video-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("output")).unwrap();
        let seen = Arc::new(Mutex::new(Seen::default()));
        let (log, root) = (Arc::clone(&seen), dir.clone());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let Some((path, body)) = read_request(&mut stream) else {
                    continue;
                };
                let answer = match path.as_str() {
                    "/prompt" => json!({ "prompt_id": "p1", "node_errors": {} }),
                    "/history/p1" => json!({ "p1": entry }),
                    _ => json!({}),
                };
                let mut log = log.lock().unwrap();
                let source = ["image", "file"]
                    .iter()
                    .find_map(|input| body.pointer(&format!("/prompt/2/inputs/{input}")));
                if let Some(name) = source {
                    log.source =
                        std::fs::read(root.join("input").join(name.as_str().unwrap())).ok();
                }
                log.requests.push((path, body));
                drop(log);
                let text = answer.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        Self { port, dir, seen }
    }

    fn body(&self, path: &str) -> Option<Value> {
        let seen = self.seen.lock().unwrap();
        seen.requests
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, body)| body.clone())
    }

    fn config(&self) -> SwapConfig {
        let text = self.dir.join("text.json");
        let picture = self.dir.join("picture.json");
        std::fs::write(
            &text,
            json!({
                "1": { "class_type": "CLIPTextEncode", "inputs": { "text": "old", "clip": ["9", 0] } },
                "3": { "class_type": "RandomNoise", "inputs": { "noise_seed": 42 } },
                "4": { "class_type": "KSampler", "inputs": { "seed": ["3", 0], "steps": 4 } }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            &picture,
            json!({
                "1": { "class_type": "CLIPTextEncode", "inputs": { "text": "old" } },
                "2": { "class_type": "LoadImage", "inputs": { "image": "example.png" } }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            self.dir.join("extend.json"),
            json!({
                "1": { "class_type": "CLIPTextEncode", "inputs": { "text": "old" } },
                "2": { "class_type": "LoadVideo", "inputs": { "file": "example.mp4" } }
            })
            .to_string(),
        )
        .unwrap();
        SwapConfig {
            comfy_port: self.port,
            comfy_dir: self.dir.clone(),
            comfy_output_dir: self.dir.join("output"),
            poll_ms: 50,
            generate_wait_secs: 5,
            video: VideoConfig {
                text: Some(VideoWorkflow {
                    workflow: text,
                    prompt_node_id: 1,
                    source_node_id: None,
                    sound: None,
                }),
                picture: Some(VideoWorkflow {
                    workflow: picture,
                    prompt_node_id: 1,
                    source_node_id: Some(2),
                    sound: None,
                }),
                extend: Some(VideoWorkflow {
                    workflow: self.dir.join("extend.json"),
                    prompt_node_id: 1,
                    source_node_id: Some(2),
                    sound: None,
                }),
                ..VideoConfig::default()
            },
            ..SwapConfig::default()
        }
    }

    fn picture(&self) -> PathBuf {
        let path = self.dir.join("cat.png");
        std::fs::write(&path, PNG).unwrap();
        path
    }

    fn video(&self, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join("clip.mp4");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The binary with a swap.toml for this fake and an engine that is not
    /// running, so that a swap has nothing to stop or restore.
    fn binary(&self) -> Command {
        self.config();
        let smi = self.dir.join("nvidia-smi");
        std::fs::write(
            &smi,
            "#!/bin/sh\ncase \"$*\" in *compute-apps*) echo ;; *) echo 200 ;; esac\n",
        )
        .unwrap();
        std::fs::set_permissions(&smi, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dir = self.dir.display();
        let config = self.dir.join("swap.toml");
        std::fs::write(
            &config,
            format!(
                r#"
[basalt]
port = {}
[comfy]
port = {}
dir = "{dir}"
output_dir = "{dir}/output"
[swap]
lock_path = "{dir}/swap.lock"
[video.text]
workflow = "{dir}/text.json"
prompt_node_id = 1
[video.picture]
workflow = "{dir}/picture.json"
prompt_node_id = 1
image_node_id = 2
[video.extend]
workflow = "{dir}/extend.json"
prompt_node_id = 1
video_node_id = 2
"#,
                free_port(),
                self.port
            ),
        )
        .unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_bloomery-swap"));
        command
            .arg("--config")
            .arg(config)
            .env("HOME", &self.dir)
            .env(
                "PATH",
                format!("{dir}:{}", std::env::var("PATH").unwrap_or_default()),
            );
        command
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn read_request(stream: &mut TcpStream) -> Option<(String, Value)> {
    let mut reader = BufReader::new(stream);
    let mut first = String::new();
    reader.read_line(&mut first).ok()?;
    let path = first.split_whitespace().nth(1)?.to_string();
    let mut length = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = n.trim().parse().ok()?;
        }
        if line.trim().is_empty() {
            break;
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).ok()?;
    Some((path, serde_json::from_slice(&body).unwrap_or(Value::Null)))
}

/// An MP4 with only what the swap reads: how many frames, and is there sound.
fn mp4(frames: u32, sound: bool) -> Vec<u8> {
    let boxed = |kind: &str, body: Vec<u8>| {
        let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend(kind.bytes().chain(body));
        out
    };
    let track = |handler: &str| {
        let stts = [0, 1, frames, 512].map(u32::to_be_bytes).concat();
        let hdlr = [&[0; 8], handler.as_bytes()].concat();
        let minf = boxed("minf", boxed("stbl", boxed("stts", stts)));
        boxed("trak", boxed("mdia", [boxed("hdlr", hdlr), minf].concat()))
    };
    let mut tracks = track("vide");
    if sound {
        tracks.extend(track("soun"));
    }
    [boxed("ftyp", b"isom".to_vec()), boxed("moov", tracks)].concat()
}

/// What ComfyUI leaves in the history: its LoadVideo shows the file it
/// loaded, and its SaveVideo the one it made.
fn saved_video() -> Value {
    json!({
        "status": { "status_str": "success", "completed": true },
        "outputs": { "6": {
            "images": [{ "filename": "start-1-2.mp4", "subfolder": "bloomery-swap", "type": "input" }],
            "animated": [true]
        }, "75": {
            "images": [{ "filename": "clip_00001_.mp4", "subfolder": "video", "type": "output" }],
            "animated": [true]
        }}
    })
}

fn generate(cfg: &SwapConfig) -> Result<PathBuf, SwapError> {
    comfy::generate(cfg, "a cat jumps", &AtomicBool::new(false))
}

fn input_files(comfy: &Comfy) -> usize {
    std::fs::read_dir(comfy.dir.join("input/bloomery-swap"))
        .map(|files| files.count())
        .unwrap_or(0)
}

#[test]
fn a_video_from_text_gets_the_prompt_and_a_new_seed() {
    let comfy = Comfy::start("text", saved_video());
    let cfg = comfy.config().for_video(None).unwrap();
    assert_eq!(cfg.media, Media::Video);
    let path = generate(&cfg).unwrap();
    assert_eq!(path, comfy.dir.join("output/video/clip_00001_.mp4"));

    let sent = comfy.body("/prompt").unwrap();
    assert_eq!(sent["prompt"]["1"]["inputs"]["text"], "a cat jumps");
    assert!(sent["prompt"]["1"]["inputs"].get("prompt").is_none());
    let seed = &sent["prompt"]["3"]["inputs"]["noise_seed"];
    assert!(seed.is_u64() && seed != 42, "{seed}");
    assert_eq!(sent["prompt"]["4"]["inputs"]["seed"], json!(["3", 0]));
    assert!(comfy.body("/interrupt").is_none());
}

#[test]
fn a_video_from_a_picture_hands_comfyui_a_copy_and_removes_it() {
    let comfy = Comfy::start("picture", saved_video());
    let picture = comfy.picture();
    let cfg = comfy.config().for_video(Some(&picture)).unwrap();
    generate(&cfg).unwrap();

    assert_eq!(comfy.seen.lock().unwrap().source.as_deref(), Some(PNG));
    assert_eq!(input_files(&comfy), 0, "the copy is temporary");
    assert!(picture.exists());
}

#[test]
fn a_longer_video_starts_from_a_copy_and_the_old_one_stays() {
    let comfy = Comfy::start("extend", saved_video());
    let old = mp4(121, true);
    let video = comfy.video(&old);
    let cfg = comfy.config().for_longer_video(&video).unwrap();
    assert_eq!(
        generate(&cfg).unwrap(),
        comfy.dir.join("output/video/clip_00001_.mp4")
    );

    let seen = comfy.seen.lock().unwrap().source.take();
    assert!(seen.as_ref() == Some(&old), "ComfyUI got another file");
    assert_eq!(input_files(&comfy), 0, "the copy is temporary");
    assert!(
        std::fs::read(&video).unwrap() == old,
        "the old video changed"
    );
    let sent = comfy.body("/prompt").unwrap();
    assert_eq!(sent["prompt"]["1"]["inputs"]["text"], "a cat jumps");
}

#[test]
fn a_video_that_cannot_get_longer_is_refused_before_any_swap() {
    let comfy = Comfy::start("bad-extend", saved_video());
    let cfg = comfy.config();
    let fails = |cfg: &SwapConfig, video: &Path, why: &str| {
        let err = cfg.for_longer_video(video).unwrap_err().to_string();
        assert!(err.contains(why), "{err}");
    };
    let good = mp4(49, true);
    cfg.for_longer_video(&comfy.video(&good)).unwrap();
    fails(
        &SwapConfig::default(),
        &comfy.video(&good),
        "[video.extend]",
    );
    fails(&cfg, Path::new("clip.mp4"), "full path");
    fails(&cfg, &comfy.dir.join("gone.mp4"), "no such file");
    fails(&cfg, &comfy.picture(), "not an MP4");
    fails(&cfg, &comfy.video(&mp4(48, true)), "at least 49");
    fails(&cfg, &comfy.video(&mp4(121, false)), "no sound");

    // A node whose file comes from another node can't be given one.
    let linked = json!({
        "1": { "class_type": "CLIPTextEncode", "inputs": { "text": "old" } },
        "2": { "class_type": "SaveVideo", "inputs": { "video": ["1", 0] } }
    });
    std::fs::write(comfy.dir.join("extend.json"), linked.to_string()).unwrap();
    fails(&cfg, &comfy.video(&good), "video node 2");
}

#[test]
fn video_helper_suite_files_count_and_previews_do_not() {
    let entry = json!({ "outputs": {
        "1": { "images": [{ "filename": "frame.png", "subfolder": "", "type": "output" }] },
        "2": { "gifs": [{ "filename": "preview.mp4", "subfolder": "", "type": "temp" }] },
        "3": { "gifs": [{ "filename": "final.webm", "subfolder": "", "type": "output" }] }
    }});
    let comfy = Comfy::start("vhs", entry);
    let cfg = comfy.config().for_video(None).unwrap();
    assert_eq!(generate(&cfg).unwrap(), comfy.dir.join("output/final.webm"));
}

#[test]
fn a_workflow_that_saves_no_video_is_an_error_at_once() {
    let entry = json!({
        "status": { "status_str": "success" },
        "outputs": { "1": { "images": [{ "filename": "a.png", "type": "output" }] } }
    });
    let comfy = Comfy::start("none", entry);
    let cfg = comfy.config().for_video(None).unwrap();
    let err = generate(&cfg).unwrap_err().to_string();
    assert!(err.contains("without saving a file"), "{err}");
}

#[test]
fn a_timeout_stops_this_prompt_only() {
    let comfy = Comfy::start("timeout", json!({}));
    let mut base = comfy.config();
    base.video.generate_wait_secs = Some(0);
    let cfg = base.for_video(None).unwrap();
    let err = generate(&cfg).unwrap_err().to_string();
    assert!(err.contains("timed out"), "{err}");
    assert_eq!(comfy.body("/queue"), Some(json!({ "delete": ["p1"] })));
    assert_eq!(comfy.body("/interrupt"), Some(json!({ "prompt_id": "p1" })));
}

#[test]
fn a_bad_request_is_refused_before_any_swap() {
    let comfy = Comfy::start("bad", saved_video());
    let cfg = comfy.config();
    let fails = |cfg: &SwapConfig, image: Option<&Path>, why: &str| {
        let err = cfg.for_video(image).unwrap_err().to_string();
        assert!(err.contains(why), "{err}");
    };
    fails(&SwapConfig::default(), None, "[video.text]");
    fails(
        &SwapConfig::default(),
        Some(&comfy.picture()),
        "[video.picture]",
    );
    fails(&cfg, Some(Path::new("cat.png")), "full path");
    fails(&cfg, Some(&comfy.dir.join("gone.png")), "no such file");
    let notes = comfy.dir.join("notes.png");
    std::fs::write(&notes, "text").unwrap();
    fails(&cfg, Some(&notes), "not a PNG");

    let mut wrong_node = cfg.clone();
    wrong_node.video.picture.as_mut().unwrap().source_node_id = Some(1);
    fails(&wrong_node, Some(&comfy.picture()), "image node 1");

    let ui = json!({ "nodes": [], "definitions": { "subgraphs": [{ "id": "a" }] } });
    std::fs::write(comfy.dir.join("text.json"), ui.to_string()).unwrap();
    fails(&cfg, None, "Export (API)");
}

#[test]
fn the_command_prints_the_video_path() {
    let comfy = Comfy::start("cli", saved_video());
    comfy.picture();
    let out = comfy
        .binary()
        .current_dir(&comfy.dir)
        .args(["--video", "--prompt", "a cat jumps", "--image", "cat.png"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let answer: Value = serde_json::from_str(&stdout).unwrap();
    let file = comfy.dir.join("output/video/clip_00001_.mp4");
    assert_eq!(answer["videos"], json!([file]));
    assert!(answer.get("images").is_none());
    assert_eq!(comfy.seen.lock().unwrap().source.as_deref(), Some(PNG));
}

#[test]
fn the_command_makes_a_video_longer() {
    let comfy = Comfy::start("cli-extend", saved_video());
    let old = mp4(121, true);
    comfy.video(&old);
    let out = comfy
        .binary()
        .current_dir(&comfy.dir)
        .args(["--video", "--prompt", "it lands", "--extend", "clip.mp4"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
    let file = comfy.dir.join("output/video/clip_00001_.mp4");
    assert_eq!(answer["videos"], json!([file]));
    assert!(comfy.seen.lock().unwrap().source.as_ref() == Some(&old));
}

#[test]
fn arguments_that_do_not_go_together_are_refused() {
    let comfy = Comfy::start("cli-bad", saved_video());
    let clip = comfy.video(&mp4(121, true)).display().to_string();
    let cat = comfy.picture().display().to_string();
    for args in [
        vec!["--image", &cat],
        vec!["--extend", &clip],
        vec!["--video", "--image", &cat, "--extend", &clip],
    ] {
        let out = comfy
            .binary()
            .args(["--prompt", "a cat"])
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
    }
    assert!(comfy.body("/prompt").is_none());
}

fn mcp(mut command: Command, calls: &[Value]) -> Vec<Value> {
    let mut child = command
        .arg("--mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let answers = calls
        .iter()
        .map(|call| {
            writeln!(stdin, "{call}").unwrap();
            serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap()
        })
        .collect();
    drop(stdin);
    child.wait().unwrap();
    answers
}

#[test]
fn the_mcp_tool_makes_a_video() {
    let comfy = Comfy::start("mcp", saved_video());
    let picture = comfy.picture();
    let clip = comfy.video(&mp4(121, true));
    let call = |arguments: Value| {
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": { "name": "generate_video", "arguments": arguments } })
    };
    let answers = mcp(
        comfy.binary(),
        &[
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
            call(json!({ "prompt": "it jumps", "image": picture })),
            call(json!({ "prompt": "it jumps", "image": "/nowhere/cat.png" })),
            call(json!({ "prompt": "it lands", "extend": clip, "image": null })),
            call(json!({ "prompt": "it lands", "extend": clip, "image": picture })),
        ],
    );
    let tool = &answers[0]["result"]["tools"][1];
    assert_eq!(tool["name"], "generate_video");
    assert_eq!(tool["inputSchema"]["required"], json!(["prompt"]));
    assert!(tool["inputSchema"]["properties"]["image"].is_object());
    assert!(tool["inputSchema"]["properties"]["extend"].is_object());

    let file = comfy.dir.join("output/video/clip_00001_.mp4");
    for answer in [&answers[1], &answers[3]] {
        let text = answer["result"]["content"][0]["text"].as_str().unwrap();
        let answer: Value = serde_json::from_str(text).unwrap();
        assert_eq!(answer, json!({ "videos": [file] }));
    }
    for answer in [&answers[2], &answers[4]] {
        assert_eq!(answer["result"]["isError"], true);
    }
}

#[test]
fn without_a_video_section_there_is_only_the_picture_tool() {
    let comfy = Comfy::start("mcp-off", saved_video());
    let mut command = comfy.binary();
    std::fs::write(comfy.dir.join("swap.toml"), "").unwrap();
    command.env("BLOOMERY_SWAP_LOCK", comfy.dir.join("swap.lock"));
    let answers = mcp(
        command,
        &[json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" })],
    );
    let tools = answers[0]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "generate_image");
}

#[test]
fn the_shipped_workflows_fit_the_documented_settings() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("workflows");
    let comfy = Comfy::start("shipped", saved_video());
    let workflow = |name: &str, source_node_id| {
        Some(VideoWorkflow {
            workflow: folder.join(name),
            prompt_node_id: 5,
            source_node_id,
            sound: None,
        })
    };
    let mut cfg = comfy.config();
    cfg.video.picture = workflow("ltx-2.5-picture.json", Some(6));
    cfg.for_video(Some(&comfy.picture())).unwrap();
    cfg.video.extend = workflow("ltx-2.5-extend.json", Some(6));
    cfg.for_longer_video(&comfy.video(&mp4(49, true))).unwrap();
    cfg.video.extend.as_mut().unwrap().sound = Some(SOUND);
    cfg.for_longer_video(&comfy.video(&mp4(49, true))).unwrap();
    for name in ["ltx-2.5-text.json", "wan-2.1-1.3b-text.json"] {
        cfg.video.text = workflow(name, None);
        cfg.for_video(None).unwrap();
    }
}

/// Someone who changes how much of the old video the model gets has to change
/// it in each of these places.
#[test]
fn the_extend_workflow_agrees_with_itself_on_its_frames() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("workflows/ltx-2.5-extend.json");
    let api: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let input = |node: &str, name: &str| api[node]["inputs"][name].clone();
    let old = input("11", "length").as_i64().unwrap();
    let new = input("76", "length").as_i64().unwrap();
    assert_eq!(input("11", "batch_index"), -old);
    // One old frame more, which shows how far the colors moved.
    assert_eq!(input("51", "batch_index"), old - 1);
    assert_eq!(input("51", "length"), new + 1);
    assert_eq!(input("76", "batch_index"), 1);
    assert_eq!(input("24", "expression"), format!("{old} / a"));
    assert_eq!(input("20", "length"), old + new);
    assert_eq!((old % 8, (old + new) % 8), (1, 1), "the model's frame grid");
    assert!(input("21", "frames_number").as_i64().unwrap() > old + new);
}

/// A joined video reads as 24.0008 frames a second. A new part made at that rate has
/// another H.264 header, and then ComfyUI encodes the old part again.
#[test]
fn the_extend_workflow_makes_the_new_part_at_the_exact_frame_rate() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("workflows/ltx-2.5-extend.json");
    let api: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let users = |link: Value| {
        let mut users: Vec<String> = Vec::new();
        for (id, node) in api.as_object().unwrap() {
            for (name, value) in node["inputs"].as_object().unwrap() {
                if *value == link {
                    users.push(format!("{id} {name}"));
                }
            }
        }
        users.sort();
        users
    };
    assert_eq!(users(serde_json::json!(["10", 2])), ["57 values.a"]);
    assert_eq!(
        users(serde_json::json!(["57", 0])),
        [
            "21 frame_rate",
            "24 values.a",
            "54 fps",
            "65 values.b",
            "8 frame_rate"
        ]
    );
}

/// The joined video gets one sound, made of the old and the new one. The sound of
/// a new part on its own would start with 21 ms of silence.
#[test]
fn the_extend_workflow_joins_the_sound_before_it_is_encoded() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("workflows/ltx-2.5-extend.json");
    let api: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let input = |node: u32, name: &str| api[node.to_string()]["inputs"][name].clone();
    let link = |node: u32| json!([node.to_string(), 0]);
    assert_eq!(input(55, "complete_audio"), link(74));
    assert!(input(54, "audio").is_null());
    assert_eq!(
        (input(74, "audio1"), input(74, "audio2")),
        (link(67), link(68))
    );
    // Both parts are measured before the volume changes, and equally quiet.
    let measured = [(SOUND.old_node_id, 69), (SOUND.new_node_id, 53)];
    for (preview, sound) in measured {
        let quiet = input(preview, "audio")[0]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(input(quiet, "audio"), link(sound));
        assert_eq!(input(quiet, "volume"), -12);
    }
    assert_eq!(input(SOUND.volume_node_id, "audio"), link(53));
    // Without the swap's settings, nothing is cut off and nothing gets louder.
    assert_eq!(input(SOUND.volume_node_id, "volume"), 0);
    assert!(input(SOUND.frames_node_id, "value").as_i64().unwrap() > 1_000_000);
}

/// The nodes of `ltx-2.5-extend.json`, as documented.
const SOUND: SoundNodes = SoundNodes {
    frames_node_id: 64,
    old_node_id: 72,
    new_node_id: 73,
    volume_node_id: 68,
};

/// A FLAC file of four equal samples.
fn flac(sample: i16) -> Vec<u8> {
    let mut info = [0u8; 34];
    // 44100 Hz, one channel, 16 bits.
    info[10..14].copy_from_slice(&[0x0a, 0xc4, 0x40, 0xf0]);
    let head = [0xff, 0xf8, 0x60, 0x08, 0x00, 0x03, 0x00];
    let [high, low] = sample.to_be_bytes();
    let body = [0x00, high, low, 0, 0];
    [&b"fLaC\x80\x00\x00\x22"[..], &info, &head, &body].concat()
}

/// Makes a video longer with sound that has to be measured, and returns what
/// ComfyUI was asked for.
fn longer_with_sound(tag: &str, old: &[u8], new: &[u8]) -> Vec<Value> {
    let mut entry = saved_video();
    for node in [SOUND.old_node_id, SOUND.new_node_id] {
        entry["outputs"][node.to_string()] = json!({
            "audio": [{ "filename": format!("{node}.flac"), "subfolder": "", "type": "temp" }]
        });
    }
    let comfy = Comfy::start(tag, entry);
    let temp = comfy.dir.join("temp");
    std::fs::create_dir_all(&temp).unwrap();
    std::fs::write(temp.join("72.flac"), old).unwrap();
    std::fs::write(temp.join("73.flac"), new).unwrap();
    let workflow = comfy.dir.join("sound.json");
    let api = json!({
        "1": { "class_type": "CLIPTextEncode", "inputs": { "text": "old" } },
        "2": { "class_type": "LoadVideo", "inputs": { "file": "example.mp4" } },
        "3": { "class_type": "RandomNoise", "inputs": { "noise_seed": 42 } },
        "64": { "class_type": "PrimitiveInt", "inputs": { "value": 10000000 } },
        "66": { "class_type": "LoadAudio", "inputs": { "audio": "example.mp4" } },
        "68": { "class_type": "AudioAdjustVolume", "inputs": { "volume": 0 } }
    });
    std::fs::write(&workflow, api.to_string()).unwrap();
    let mut cfg = comfy.config();
    cfg.video.extend = Some(VideoWorkflow {
        workflow,
        prompt_node_id: 1,
        source_node_id: Some(2),
        sound: Some(SOUND),
    });
    let video = comfy.video(&mp4(241, true));
    let made = generate(&cfg.for_longer_video(&video).unwrap()).unwrap();
    assert_eq!(made, comfy.dir.join("output/video/clip_00001_.mp4"));
    let seen = comfy.seen.lock().unwrap();
    let sent = seen.requests.iter().filter(|(path, _)| path == "/prompt");
    sent.map(|(_, body)| body.clone()).collect()
}

#[test]
fn the_new_sound_is_measured_first_and_then_gets_its_volume() {
    // 6 dB apart.
    let sent = longer_with_sound("sound", &flac(0x0400), &flac(0x0800));
    let [first, second] = &sent[..] else {
        panic!("{} prompts", sent.len());
    };
    assert_eq!(first["partial_execution_targets"], json!(["72", "73"]));
    assert!(second.get("partial_execution_targets").is_none());
    let (first, second) = (&first["prompt"], &second["prompt"]);
    assert_eq!(second["64"]["inputs"]["value"], 241);
    let file = &second["2"]["inputs"]["file"];
    assert!(file.as_str().unwrap().starts_with("bloomery-swap/start-"));
    assert_eq!(&second["66"]["inputs"]["audio"], file);
    assert_eq!(first["68"]["inputs"]["volume"], 0);
    assert_eq!(second["68"]["inputs"]["volume"], -6);
    // Anything else that differs would make ComfyUI start over.
    let mut same = second.clone();
    same["68"]["inputs"]["volume"] = json!(0);
    assert_eq!(first, &same);
}

#[test]
fn sound_that_cannot_be_measured_keeps_its_volume() {
    let sent = longer_with_sound("no-sound", &flac(0x0400), b"no FLAC");
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1]["prompt"]["68"]["inputs"]["volume"], 0);
}
