//! The destination of a whole-file write: [`open_truncated`] truncates a file only after the lock,
//! and [`FileOutput`] opens it when the first byte is ready.

use alloc::format;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_fs::__private::{self as hdf5_fs, FileBackend, FileIdentity};
use hdf5_pure_io::__private::{ByteWriter, IoWriter, StorageBackend};

use crate::error::Error;
use crate::file_lock::{self, FileLocking};

/// A [`ByteWriter`] onto the file at a path, which [`open_truncated`] opens on the first byte.
///
/// An output that receives no byte leaves the file at the path untouched. [`finish`](Self::finish)
/// flushes the buffered bytes.
pub struct FileOutput<'a> {
    path: &'a Path,
    source: Option<FileIdentity>,
    writer: Option<IoWriter<BufWriter<File>>>,
}

impl<'a> FileOutput<'a> {
    /// Returns an output for `path` without opening it.
    ///
    /// `source` is the identity of the file the output is read from, if any, which
    /// [`open_truncated`] rejects as the destination.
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
    /// Returns [`Error::Io`] if the flush fails.
    pub fn finish(self) -> Result<(), Error> {
        if let Some(writer) = self.writer {
            writer.into_inner().flush()?;
        }
        Ok(())
    }

    fn open_writer(&mut self) -> Result<&mut IoWriter<BufWriter<File>>, Error> {
        Ok(match &mut self.writer {
            Some(writer) => writer,
            slot => slot.insert(IoWriter::new(BufWriter::new(open_truncated(
                self.path,
                &mut OpenOptions::new(),
                FileLocking::BestEffort,
                self.source,
            )?))),
        })
    }
}

impl ByteWriter for FileOutput<'_> {
    type Error = Error;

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

/// Opens `path` for writing, locks it, and then truncates it.
///
/// Creates the file if it is missing. Applies `options` to the open and resolves `locking` against
/// `HDF5_USE_FILE_LOCKING`, as [`file_lock::acquire_exclusive`] does. The lock lasts until the
/// returned file is dropped. A device or a pipe is returned without a lock and without
/// truncation.
///
/// # Errors
///
/// Returns [`Error::RepackUnsupported`] if the opened file has the identity `source`. Returns
/// [`Error::FileLocked`] if another handle holds a conflicting lock on the file, which stays
/// unchanged, or [`Error::Io`] if opening, locking, or truncating fails.
pub fn open_truncated(
    path: &Path,
    options: &mut OpenOptions,
    locking: FileLocking,
    source: Option<FileIdentity>,
) -> Result<File, Error> {
    let file = options
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    // Locking a device or a pipe would block unrelated writers, and neither can be truncated.
    if !hdf5_fs::is_regular_file(&file)? {
        return Ok(file);
    }
    let mut backend = FileBackend::from_std(file)?;
    if let Some(source) = source
        && let Some(destination) = backend.identity()?
        && destination.is_same_file(source)
    {
        return Err(Error::RepackUnsupported(format!(
            "the destination {path:?} is the source file"
        )));
    }
    file_lock::acquire_exclusive(&backend, locking, path)?;
    backend.set_len(0)?;
    Ok(backend.into_std())
}
