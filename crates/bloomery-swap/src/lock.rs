use crate::error::SwapError;
use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Exclusive flock held for the life of one swap.
pub struct SwapLock {
    _file: File,
}

impl SwapLock {
    pub fn acquire(path: &Path) -> Result<Self, SwapError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    SwapError::Io(format!(
                        "could not create lock dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|e| SwapError::Io(format!("could not open lock {}: {e}", path.display())))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(SwapError::Busy);
        }
        Ok(Self { _file: file })
    }
}

/// Restore obligation written beside the swap lock.
pub fn restore_path(lock_path: &Path) -> std::path::PathBuf {
    lock_path.with_extension("restore")
}

/// True when another process currently holds the swap lock.
pub fn swap_in_progress(path: &Path) -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(path) else {
        return false;
    };
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        unsafe {
            libc::flock(file.as_raw_fd(), libc::LOCK_UN);
        }
        false
    } else {
        true
    }
}
