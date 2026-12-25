//! The destination of a whole-file write: [`FileOutput`] opens the file when the first byte is
//! ready, locks it, and only then truncates it.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write as _};
use std::path::Path;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_io::__private::{ByteWriter, IoWriter};

use crate::error::FileError;
use crate::file_identity::FileIdentity;
use crate::lock::{self, LockMode};
use crate::regular_file;

/// A [`ByteWriter`] onto the file at a path, opened on the first byte.
///
/// An output that receives no byte leaves the file at the path untouched. Regular files are locked
/// with [`LockMode::BestEffort`] resolved against `HDF5_USE_FILE_LOCKING` and only then truncated.
/// Devices and pipes are written without a lock and without truncation. [`finish`](Self::finish)
/// flushes the buffered bytes.
#[derive(Debug)]
pub struct FileOutput<'a> {
    path: &'a Path,
    source: Option<FileIdentity>,
    writer: Option<IoWriter<BufWriter<File>>>,
}

impl<'a> FileOutput<'a> {
    /// Returns an output for `path` without opening it.
    ///
    /// `source` is the identity of the file the output is read from, if any. The first write
    /// returns [`FileError::SameAsSource`] if the file it opens has that identity.
    pub fn new(path: &'a Path, source: Option<FileIdentity>) -> Self {
        Self {
            path,
            source,
            writer: None,
        }
    }

    /// Flushes the buffered bytes to the file.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if the flush fails.
    pub fn finish(self) -> io::Result<()> {
        if let Some(writer) = self.writer {
            writer.into_inner().flush()?;
        }
        Ok(())
    }

    fn open_writer(&mut self) -> Result<&mut IoWriter<BufWriter<File>>, FileError<'a>> {
        Ok(match &mut self.writer {
            Some(writer) => writer,
            slot => slot.insert(IoWriter::new(BufWriter::new(open_and_truncate(
                self.path,
                false,
                LockMode::BestEffort,
                self.source,
            )?))),
        })
    }
}

impl<'a> ByteWriter for FileOutput<'a> {
    type Error = FileError<'a>;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        Ok(self.open_writer()?.put(bytes)?)
    }

    fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
        Ok(self.open_writer()?.put_zeros(n)?)
    }

    fn position(&self) -> PhysicalAddress {
        self.writer
            .as_ref()
            .map_or(PhysicalAddress::new(0), ByteWriter::position)
    }
}

/// Opens `path` for writing, and for reading if `read` is set, locks it exclusively, and then
/// truncates it.
///
/// Creates the file if it is missing. The advisory lock uses `mode` resolved against
/// `HDF5_USE_FILE_LOCKING`. A device or a pipe is returned without a lock and without truncation.
///
/// # Errors
///
/// Returns [`FileError::SameAsSource`] if the opened file has the identity `source`, and
/// [`FileError::WouldBlock`] if another handle holds a conflicting lock and the resolved mode is
/// [`LockMode::Enabled`] or [`LockMode::BestEffort`], both before the file changes. Returns
/// [`FileError::Io`] if opening, inspecting, or truncating the file fails, or if locking fails
/// with an I/O error and the resolved mode is [`LockMode::Enabled`].
pub(crate) fn open_and_truncate(
    path: &Path,
    read: bool,
    mode: LockMode,
    source: Option<FileIdentity>,
) -> Result<File, FileError<'_>> {
    let file = OpenOptions::new()
        .read(read)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    // Locking a device or a pipe would block unrelated writers, and neither can be truncated.
    if !regular_file::is_regular_file(&file)? {
        return Ok(file);
    }
    if let Some(source) = source
        && let Some(destination) = FileIdentity::of(&file)?
        && destination.is_same_file(source)
    {
        return Err(FileError::SameAsSource(path));
    }
    lock::lock_exclusive(&file, path, mode)?;
    file.set_len(0)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(target_os = "linux")]
    use std::io::ErrorKind;
    #[cfg(target_os = "linux")]
    use std::path::Path;

    use hdf5_pure_io::__private::ByteWriter as _;

    use super::FileOutput;
    use crate::error::FileError;
    use crate::file_backend::FileBackend;
    use crate::lock::LockMode;

    #[test]
    fn unused_output_leaves_existing_file_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("untouched.bin");
        fs::write(&path, b"original").unwrap();

        let output = FileOutput::new(&path, None);
        output.finish().unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"original");
    }

    #[test]
    fn output_rejects_locked_file_without_truncating() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("locked.bin");
        fs::write(&path, b"original").unwrap();
        let held = FileBackend::open_exclusive(&path, LockMode::Enabled).unwrap();

        let mut output = FileOutput::new(&path, None);
        let err = output.put(b"replacement").unwrap_err();
        assert!(
            matches!(err, FileError::WouldBlock(actual) if actual == path),
            "{err:?}"
        );

        drop(held);
        assert_eq!(fs::read(&path).unwrap(), b"original");
    }

    #[test]
    fn output_rejects_same_source_identity_without_truncating() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("same.bin");
        fs::write(&path, b"original").unwrap();
        let source = FileBackend::open(&path).unwrap();
        let identity = source.identity().unwrap();

        let mut output = FileOutput::new(&path, identity);
        let err = output.put(b"replacement").unwrap_err();
        assert!(
            matches!(err, FileError::SameAsSource(actual) if actual == path),
            "{err:?}"
        );

        drop(source);
        assert_eq!(fs::read(&path).unwrap(), b"original");
    }

    #[test]
    fn output_truncates_and_writes_new_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("overwrite.bin");
        fs::write(&path, b"longer original contents").unwrap();

        let mut output = FileOutput::new(&path, None);
        output.put(b"short").unwrap();
        output.finish().unwrap();

        assert_eq!(fs::read(&path).unwrap(), b"short");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn output_returns_storage_full_when_the_buffer_overflows_onto_a_full_device() {
        let mut output = FileOutput::new(Path::new("/dev/full"), None);
        let err = output.put(&vec![0xA5; 100_000]).unwrap_err();
        let FileError::Io(io_error) = err else {
            panic!("expected FileError::Io, got {err:?}");
        };
        assert_eq!(io_error.kind(), ErrorKind::StorageFull);
    }
}
