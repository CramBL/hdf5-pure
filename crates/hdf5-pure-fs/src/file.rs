//! Operating-system file helpers for opening, reading, writing, and loading mirror images.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use hdf5_pure_io::__private::{MirrorImage, ReadSeekSource};

use crate::file_backend::FileBackend;

/// Opens `path` read-only and wraps it in a [`ReadSeekSource`].
///
/// Seeks to the end of the file to record its byte length.
///
/// # Errors
///
/// Returns an [`io::Error`] if opening `path` or seeking to its end fails.
pub fn open_read_seek(path: impl AsRef<Path>) -> io::Result<ReadSeekSource<File>> {
    let file = open_read(path)?;
    ReadSeekSource::from_io(file)
}

/// Opens `path` in read-only mode.
///
/// # Errors
///
/// Returns an [`io::Error`] if opening `path` fails.
pub fn open_read(path: impl AsRef<Path>) -> io::Result<File> {
    File::open(path)
}

/// Opens an existing file at `path` for reading and writing without truncating it.
///
/// # Errors
///
/// Returns an [`io::Error`] if opening `path` for reading and writing fails.
pub fn open_read_write(path: impl AsRef<Path>) -> io::Result<File> {
    OpenOptions::new().read(true).write(true).open(path)
}

/// Reads the entire contents of `path` into a byte vector.
///
/// # Errors
///
/// Returns an [`io::Error`] if reading `path` fails.
pub fn read_file(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    fs::read(path)
}

/// Writes `bytes` to `path`, creating the file if it does not exist and replacing any existing
/// contents.
///
/// # Errors
///
/// Returns an [`io::Error`] if creating, truncating, or writing `path` fails.
pub fn write_file(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    fs::write(path, bytes)
}

/// Reads `file` from offset 0 into a [`MirrorImage`] backed by [`FileBackend`].
///
/// Seeks `file` to offset 0 before reading, regardless of its current cursor position.
///
/// # Errors
///
/// Returns an [`io::Error`] if seeking to offset 0 or reading `file` fails.
pub fn read_mirror(mut file: File) -> io::Result<MirrorImage<FileBackend>> {
    let bytes = read_all_from_start(&mut file)?;
    Ok(MirrorImage::new(FileBackend::from_std(file)?, bytes))
}

/// Seeks `file` to offset 0 and reads its entire contents into a byte vector.
///
/// # Errors
///
/// Returns an [`io::Error`] if seeking to offset 0 or reading to the end fails.
pub fn read_all_from_start(file: &mut File) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};

    use hdf5_pure_core::Source;
    use hdf5_pure_io::__private::FileImage;

    #[test]
    fn write_file_and_read_file_roundtrip_and_replace_contents() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.bin");

        super::write_file(&path, b"first payload").unwrap();
        assert_eq!(super::read_file(&path).unwrap(), b"first payload");

        super::write_file(&path, b"short").unwrap();
        assert_eq!(super::read_file(&path).unwrap(), b"short");
    }

    #[test]
    fn open_read_and_open_read_seek_return_not_found_for_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.bin");

        let err = super::open_read(&missing).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound);

        let Err(err) = super::open_read_seek(&missing) else {
            panic!("expected open_read_seek to reject missing path");
        };
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn open_read_write_allows_reading_and_in_place_updates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("editable.bin");
        super::write_file(&path, b"abcdef").unwrap();

        let mut handle = super::open_read_write(&path).unwrap();
        let mut prefix = [0u8; 2];
        handle.read_exact(&mut prefix).unwrap();
        assert_eq!(&prefix, b"ab");

        handle.seek(SeekFrom::Start(2)).unwrap();
        handle.write_all(b"ZZ").unwrap();
        drop(handle);

        assert_eq!(super::read_file(&path).unwrap(), b"abZZef");
    }

    #[test]
    fn open_read_seek_measures_file_length_and_reads_slices() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stream.bin");
        super::write_file(&path, b"0123456789").unwrap();

        let source = super::open_read_seek(&path).unwrap();
        assert_eq!(source.len(), 10);
        assert_eq!(source.read_exact_at(3, 4).unwrap(), b"3456");
        drop(source);
    }

    #[test]
    fn read_all_from_start_rewinds_moved_cursor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cursor.bin");
        super::write_file(&path, b"payload bytes").unwrap();

        let mut handle = super::open_read(&path).unwrap();
        handle.seek(SeekFrom::Start(7)).unwrap();
        assert_eq!(
            super::read_all_from_start(&mut handle).unwrap(),
            b"payload bytes"
        );
        drop(handle);
    }

    #[test]
    fn read_mirror_rewinds_handle_and_persists_mutations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mirror.bin");
        super::write_file(&path, b"abcdef").unwrap();

        let mut handle = super::open_read_write(&path).unwrap();
        handle.seek(SeekFrom::Start(4)).unwrap();

        let mut mirror = super::read_mirror(handle).unwrap();
        assert_eq!(mirror.as_slice(), Some(&b"abcdef"[..]));
        mirror.write_at(1, b"ZZ").unwrap();
        mirror.append(b"!").unwrap();
        mirror.sync_data().unwrap();
        drop(mirror);

        assert_eq!(super::read_file(&path).unwrap(), b"aZZdef!");
    }
}
