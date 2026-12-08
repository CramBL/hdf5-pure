//! Operating-system file adapter implementing [`ByteStore`].

use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};

use super::store::ByteStore;

/// A [`ByteStore`] backed by a [`fs::File`].
///
/// Positioned reads and writes seek the wrapped [`fs::File`] before performing I/O, moving its
/// file cursor on each call.
pub(crate) struct OsFile {
    file: fs::File,
}

impl OsFile {
    /// Wraps an open [`fs::File`] as a [`ByteStore`].
    pub(crate) fn new(file: fs::File) -> Self {
        Self { file }
    }

    /// Consumes the adapter and returns the wrapped [`fs::File`].
    pub(crate) fn into_inner(self) -> fs::File {
        self.file
    }
}

impl ByteStore for OsFile {
    type Error = io::Error;

    fn len(&self) -> io::Result<u64> {
        self.file.metadata().map(|metadata| metadata.len())
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut file = &self.file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(bytes)
    }

    fn set_len(&mut self, len: u64) -> io::Result<()> {
        self.file.set_len(len)
    }

    fn sync_data(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.sync_data()
    }

    fn sync_all(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.sync_all()
    }
}
