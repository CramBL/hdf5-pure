//! Deferred file creation adapter implementing [`Write`].

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

/// A [`Write`] adapter that creates or truncates its destination file on the first [`Write::write`]
/// call.
///
/// Calling [`Write::flush`] or dropping the adapter before any write leaves the filesystem
/// untouched.
#[derive(Debug)]
pub struct DeferredFileWriter {
    path: PathBuf,
    file: Option<fs::File>,
}

impl DeferredFileWriter {
    /// Returns a deferred writer for `path` without creating or truncating the file.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            file: None,
        }
    }
}

impl Write for DeferredFileWriter {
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

    use super::DeferredFileWriter;

    #[test]
    fn flush_without_write_leaves_missing_and_existing_files_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("absent.bin");
        let mut absent_writer = DeferredFileWriter::new(&missing);
        absent_writer.flush().unwrap();
        drop(absent_writer);
        assert!(!missing.exists());

        let existing = dir.path().join("existing.bin");
        fs::write(&existing, b"preserved").unwrap();
        let mut existing_writer = DeferredFileWriter::new(&existing);
        existing_writer.flush().unwrap();
        drop(existing_writer);
        assert_eq!(fs::read(&existing).unwrap(), b"preserved");
    }

    #[test]
    fn drop_without_write_leaves_missing_and_existing_files_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("unwritten.bin");
        let absent_writer = DeferredFileWriter::new(&missing);
        drop(absent_writer);
        assert!(!missing.exists());

        let existing = dir.path().join("existing.bin");
        fs::write(&existing, b"preserved").unwrap();
        let existing_writer = DeferredFileWriter::new(&existing);
        drop(existing_writer);
        assert_eq!(fs::read(&existing).unwrap(), b"preserved");
    }

    #[test]
    fn write_creates_and_truncates_destination_on_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let created = dir.path().join("created.bin");
        let mut writer = DeferredFileWriter::new(&created);
        assert!(!created.exists());

        writer.write_all(b"hello ").unwrap();
        writer.write_all(b"world").unwrap();
        writer.flush().unwrap();
        drop(writer);
        assert_eq!(fs::read(&created).unwrap(), b"hello world");

        let existing = dir.path().join("existing.bin");
        fs::write(&existing, b"longer previous contents").unwrap();
        let mut truncating_writer = DeferredFileWriter::new(&existing);
        assert_eq!(fs::read(&existing).unwrap(), b"longer previous contents");

        truncating_writer.write_all(b"short").unwrap();
        truncating_writer.flush().unwrap();
        drop(truncating_writer);
        assert_eq!(fs::read(&existing).unwrap(), b"short");
    }

    #[test]
    fn write_to_missing_parent_returns_not_found_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing-dir").join("out.bin");
        let mut writer = DeferredFileWriter::new(&path);
        let err = writer.write(b"data").unwrap_err();
        drop(writer);
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }
}
