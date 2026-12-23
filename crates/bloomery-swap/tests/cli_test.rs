use std::process::Command;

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
