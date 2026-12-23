use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn help_exits_zero_and_names_prompt() {
    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let out = Command::new(bin).arg("--help").output().expect("run help");
    assert!(out.status.success(), "help should succeed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let text = format!("{stdout}{stderr}");
    assert!(
        text.contains("--prompt"),
        "help must mention --prompt: {text}"
    );
    assert!(
        text.contains("bloomery-swap"),
        "help must name the command: {text}"
    );
}

#[test]
fn missing_prompt_is_an_error() {
    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let out = Command::new(bin).output().expect("run");
    assert!(!out.status.success());
}

#[test]
fn mcp_generate_image_description_names_supported_engines() {
    let bin = env!("CARGO_BIN_EXE_bloomery-swap");
    let dir = std::env::temp_dir().join(format!(
        "bloomery-mcp-tools-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = Command::new(bin)
        .arg("--mcp")
        .env("BLOOMERY_SWAP_LOCK", dir.join("swap.lock"))
        .env("HOME", &dir)
        .env("XDG_CONFIG_HOME", dir.join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn bloomery-swap --mcp");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut lines = BufReader::new(stdout).lines();

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let _init = lines.next().expect("initialize response").unwrap();

    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{{}}}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let listed = lines.next().expect("tools/list response").unwrap();
    let _ = child.kill();
    let _ = child.wait();

    assert!(
        listed.contains(
            "Swap the GPU from Basalt, llama.cpp, or Ollama to ComfyUI, generate one or more images, then restore that engine."
        ),
        "generate_image must describe every supported engine: {listed}"
    );
    assert!(
        !listed.contains("Swap the GPU from Basalt to ComfyUI"),
        "generate_image must not describe a Basalt-only swap: {listed}"
    );
}
