//! Operating-system file adapter implementing [`ByteStore`].

use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};

use hdf5_pure_io::__private::ByteStore;

/// A [`ByteStore`] backed by a [`fs::File`].
///
/// Positioned reads and writes seek the wrapped [`fs::File`] before performing I/O, moving its
/// file cursor on each call.
pub struct OsFile {
    file: fs::File,
}

impl OsFile {
    /// Wraps an open [`fs::File`] as a [`ByteStore`].
    pub fn new(file: fs::File) -> Self {
        Self { file }
    }

    /// Consumes the adapter and returns the wrapped [`fs::File`].
    pub fn into_inner(self) -> fs::File {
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::ErrorKind;

    use hdf5_pure_io::__private::ByteStore;

    use super::OsFile;
    use crate::file;

    #[test]
    fn byte_store_reads_writes_resizes_and_syncs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("store.bin");
        file::write_file(&path, b"abcdef").unwrap();

        let mut store = OsFile::new(file::open_read_write(&path).unwrap());
        assert_eq!(store.len().unwrap(), 6);

        let mut buf = [0u8; 3];
        store.read_exact_at(2, &mut buf).unwrap();
        assert_eq!(&buf, b"cde");

        store.write_all_at(1, b"ZZ").unwrap();
        store.write_all_at(6, b"gh").unwrap();
        assert_eq!(store.len().unwrap(), 8);
        store.sync_data().unwrap();

        store.set_len(5).unwrap();
        assert_eq!(store.len().unwrap(), 5);
        store.sync_all().unwrap();
        drop(store);

        assert_eq!(fs::read(&path).unwrap(), b"aZZde");
    }

    #[test]
    fn read_exact_at_past_eof_returns_unexpected_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.bin");
        file::write_file(&path, b"ab").unwrap();

        let store = OsFile::new(file::open_read_write(&path).unwrap());
        let mut buf = [0u8; 4];
        let err = store.read_exact_at(0, &mut buf).unwrap_err();
        drop(store);
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[test]
    fn into_inner_returns_wrapped_file_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inner.bin");
        file::write_file(&path, b"payload").unwrap();

        let store = OsFile::new(file::open_read_write(&path).unwrap());
        let mut handle = store.into_inner();
        assert_eq!(file::read_all_from_start(&mut handle).unwrap(), b"payload");
        drop(handle);
    }
}
