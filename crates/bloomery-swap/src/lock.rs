use crate::error::SwapError;
use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::{Duration, Instant};

/// How long [`SwapLock::acquire`] keeps trying. [`swap_in_progress`] holds a
/// shared lock for the microseconds it looks, and the daemon looks before
/// every inference: that must not read as another swap.
const PROBE_GRACE: Duration = Duration::from_millis(250);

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
        let deadline = Instant::now() + PROBE_GRACE;
        while unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            if Instant::now() >= deadline {
                return Err(SwapError::Busy);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(Self { _file: file })
    }
}

/// Restore obligation written beside the swap lock.
pub fn restore_path(lock_path: &Path) -> std::path::PathBuf {
    lock_path.with_extension("restore")
}

/// True when another process currently holds the swap lock.
///
/// Looks with a shared lock, so any number of requests can look at once
/// without taking each other for a swap.
pub fn swap_in_progress(path: &Path) -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(path) else {
        return false;
    };
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
    if rc == 0 {
        unsafe {
            libc::flock(file.as_raw_fd(), libc::LOCK_UN);
        }
        false
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The daemon looks at the lock before every inference, so looking must
    /// neither block a swap nor pass for one.
    #[test]
    fn looking_at_the_lock_is_not_a_swap() {
        let path = std::env::temp_dir().join(format!("bloomery-lock-looks-{}", std::process::id()));
        drop(SwapLock::acquire(&path).unwrap());
        let looking = std::sync::atomic::AtomicBool::new(true);
        std::thread::scope(|s| {
            let looks: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| {
                        let mut seen = 0;
                        while looking.load(std::sync::atomic::Ordering::Relaxed) {
                            seen += u32::from(swap_in_progress(&path));
                        }
                        seen
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_millis(100));
            looking.store(false, std::sync::atomic::Ordering::Relaxed);
            for look in looks {
                assert_eq!(look.join().unwrap(), 0, "one look took another for a swap");
            }
        });

        let held = SwapLock::acquire(&path).unwrap();
        assert!(swap_in_progress(&path));
        assert!(matches!(SwapLock::acquire(&path), Err(SwapError::Busy)));
        drop(held);
        let _ = std::fs::remove_file(&path);
    }
}
