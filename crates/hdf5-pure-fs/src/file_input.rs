//! Read-only opening of a file under a shared lock.

use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use crate::error::FileError;
use crate::lock::{self, LockMode};
use crate::regular_file;

/// Reads the whole file at `path`, holding a shared lock while it reads a regular file.
///
/// # Errors
///
/// Returns [`FileError::WouldBlock`] if another handle holds a conflicting lock, and
/// [`FileError::Io`] if opening, inspecting, locking, or reading the file fails, subject to `mode`.
pub fn read_file(path: &Path, mode: LockMode) -> Result<Vec<u8>, FileError<'_>> {
    let mut bytes = Vec::new();
    open_shared(path, mode)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Opens `path` for reading, with a shared lock if it is a regular file.
pub(crate) fn open_shared(path: &Path, mode: LockMode) -> Result<File, FileError<'_>> {
    let file = File::open(path)?;
    // Locking a device or a pipe would block unrelated writers.
    if regular_file::is_regular_file(&file)? {
        lock::lock_shared(&file, path, mode)?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::error::FileError;
    use crate::lock::LockMode;

    #[test]
    fn read_file_rejects_a_locked_file_and_reads_it_after_the_unlock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("locked.bin");
        fs::write(&path, b"contents").unwrap();
        let holder = fs::File::options().write(true).open(&path).unwrap();
        holder.lock().unwrap();

        let err = super::read_file(&path, LockMode::BestEffort).unwrap_err();
        assert!(
            matches!(err, FileError::WouldBlock(actual) if actual == path),
            "{err:?}"
        );

        drop(holder);
        assert_eq!(
            super::read_file(&path, LockMode::BestEffort).unwrap(),
            b"contents"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn read_file_reads_a_pipe_without_locking_it() {
        use std::io::Write as _;
        use std::os::fd::{AsRawFd as _, OwnedFd};
        use std::path::Path;

        let (reader, mut writer) = std::io::pipe().unwrap();
        let holder = fs::File::from(OwnedFd::from(reader));
        holder.lock().unwrap();
        writer.write_all(b"contents").unwrap();
        drop(writer);
        let path = format!("/proc/self/fd/{}", holder.as_raw_fd());

        assert_eq!(
            super::read_file(Path::new(&path), LockMode::Enabled).unwrap(),
            b"contents"
        );
    }
}
