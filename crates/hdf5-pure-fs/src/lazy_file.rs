//! Deferred file creation adapter implementing [`Write`].

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

/// A [`Write`] adapter that creates its destination file on the first [`Write::write`] call.
///
/// Calling [`Write::flush`] or dropping the adapter before any write leaves the filesystem
/// untouched.
#[derive(Debug)]
pub struct LazyFile {
    path: PathBuf,
    file: Option<fs::File>,
}

impl LazyFile {
    /// Returns a deferred writer for `path` without creating or truncating the file.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            file: None,
        }
    }
}

impl Write for LazyFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let file = match &mut self.file {
            Some(f) => f,
            slot => slot.insert(fs::File::create(&self.path)?),
        };
        file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        // Flushing an unopened destination must not create or truncate it.
        match &mut self.file {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{ErrorKind, Write};

    use super::LazyFile;

    #[test]
    fn flush_without_write_leaves_missing_and_existing_files_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("absent.bin");
        let mut absent_writer = LazyFile::new(&missing);
        absent_writer.flush().unwrap();
        drop(absent_writer);
        assert!(!missing.exists());

        let existing = dir.path().join("existing.bin");
        fs::write(&existing, b"preserved").unwrap();
        let mut existing_writer = LazyFile::new(&existing);
        existing_writer.flush().unwrap();
        drop(existing_writer);
        assert_eq!(fs::read(&existing).unwrap(), b"preserved");
    }

    #[test]
    fn drop_without_write_leaves_destination_absent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("unwritten.bin");
        let writer = LazyFile::new(&path);
        drop(writer);
        assert!(!path.exists());
    }

    #[test]
    fn write_creates_destination_on_first_write_and_writes_all_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("created.bin");
        let mut writer = LazyFile::new(&path);
        assert!(!path.exists());

        writer.write_all(b"hello ").unwrap();
        writer.write_all(b"world").unwrap();
        writer.flush().unwrap();
        drop(writer);

        assert_eq!(fs::read(&path).unwrap(), b"hello world");
    }

    #[test]
    fn write_to_missing_parent_returns_not_found_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing-dir").join("out.bin");
        let mut writer = LazyFile::new(&path);
        let err = writer.write(b"data").unwrap_err();
        drop(writer);
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }
}
