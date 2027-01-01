//! Files that hold what was said to an agent: nobody else on this machine
//! may read them.
//!
//! Their folder is closed to others, which covers every file in it from the
//! moment it is made, whoever makes it: llama.cpp and Basalt write images
//! themselves. The files are closed too, for when one is moved or copied.
//! Older versions left both open, so [`folder`] closes what it finds.

use std::fs::{DirBuilder, OpenOptions, Permissions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

/// What the group and everybody else may do.
const OTHERS: u32 = 0o077;

/// Makes the folder at `path` if it is missing, and closes it and the files
/// in it to other users. One that cannot be closed, as on a file system that
/// knows no permissions, is said and used all the same.
pub fn folder(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match DirBuilder::new().mode(0o700).create(path) {
        Err(e) if !path.is_dir() => return Err(e),
        _ => {}
    }
    if let Err(e) = close(path).and_then(|()| close_files(path)) {
        eprintln!(
            "bloomery-daemon: warning: other users may be able to read {}: {e}",
            path.display()
        );
    }
    Ok(())
}

fn close_files(folder: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        // Not what a link points to.
        if entry.file_type()?.is_file() {
            match close(&entry.path()) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
    }
    Ok(())
}

/// Takes the rights of others away from the file or folder at `path`.
pub(crate) fn close(path: &Path) -> io::Result<()> {
    let mode = std::fs::metadata(path)?.permissions().mode();
    if mode & OTHERS == 0 {
        return Ok(());
    }
    std::fs::set_permissions(path, Permissions::from_mode(mode & !OTHERS))
}

/// `std::fs::write` to a file that is made for this user only.
pub(crate) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut new = OpenOptions::new();
    let mut file = new
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)
}
