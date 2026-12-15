use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_fs::__private::{self as hdf5_fs, FileBackend};
use hdf5_pure_io::__private::{ByteWriter, IoWriter, StorageBackend};

use crate::error::Error;
use crate::file_lock::{self, FileLocking};

/// A [`ByteWriter`] onto the file at a path, which [`open_truncated`] opens on the first byte.
///
/// An output that receives no byte leaves the file at the path untouched. [`finish`](Self::finish)
/// flushes the buffered bytes.
pub struct FileOutput<'a> {
    path: &'a Path,
    writer: Option<IoWriter<BufWriter<File>>>,
}

impl<'a> FileOutput<'a> {
    pub fn new(path: &'a Path) -> Self {
        Self { path, writer: None }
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

pub fn open_truncated(
    path: &Path,
    options: &mut OpenOptions,
    locking: FileLocking,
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
    file_lock::acquire_exclusive(&backend, locking, path)?;
    backend.set_len(0)?;
    Ok(backend.into_std())
}
