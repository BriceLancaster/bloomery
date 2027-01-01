//! Scripts that a test writes and runs.

use std::path::Path;
use std::process::Command;

/// Writes a program to `path`, ready to be run.
///
/// Never with `fs::write`. A child that another test's thread starts while
/// this process has the file open for writing holds it open too, until it runs
/// its own program, and the script then fails with "Text file busy". A shell
/// has the file to itself.
pub fn write_script(path: &Path, text: &str) {
    let written = Command::new("sh")
        .args(["-c", r#"printf %s "$1" > "$0" && chmod 755 "$0""#])
        .arg(path)
        .arg(text)
        .status()
        .unwrap();
    assert!(written.success(), "{}", path.display());
}
