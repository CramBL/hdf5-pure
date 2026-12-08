use std::fs;
use std::io::{self, ErrorKind};

use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private::StorageBackend;

use crate::file_backend::FileBackend;
use crate::probing_source::ProbingSource;

#[derive(Debug)]
enum ProbeError {
    Format(FormatError),
    Io(io::Error),
}

impl From<FormatError> for ProbeError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<io::Error> for ProbeError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[test]
fn probing_source_reads_within_bounds_and_exposes_borrowed_file_backend() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("probe.bin");
    fs::write(&path, b"01234567").unwrap();

    let backing = FileBackend::open(&path).unwrap();
    let source = ProbingSource::new(&backing, 8);
    assert_eq!(source.len(), 8);
    assert_eq!(StorageBackend::len(source.backend()).unwrap(), 8);
    assert_eq!(source.read_exact_at(2, 4).unwrap(), b"2345");
    drop(backing);
}

#[test]
fn probing_source_read_past_recorded_length_returns_unexpected_source_eof_without_io_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bounded.bin");
    fs::write(&path, b"01234567").unwrap();

    let backing = FileBackend::open(&path).unwrap();
    let source = ProbingSource::new(&backing, 4);
    let err = source
        .finish(source.read_exact_at(2, 4).map_err(ProbeError::from))
        .unwrap_err();
    drop(backing);

    let ProbeError::Format(FormatError::UnexpectedSourceEof {
        expected,
        available,
    }) = err
    else {
        panic!("expected UnexpectedSourceEof, got {err:?}");
    };
    assert_eq!((expected, available), (6, 4));
}

#[test]
fn probing_source_finish_restores_captured_io_error_once_on_short_backing_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("truncated.bin");
    fs::write(&path, b"ab").unwrap();

    let backing = FileBackend::open(&path).unwrap();
    let source = ProbingSource::new(&backing, 8);
    let raw = source.read_exact_at(0, 4);
    let err = source.finish(raw.map_err(ProbeError::from)).unwrap_err();
    let ProbeError::Io(io_err) = err else {
        panic!("expected ProbeError::Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::UnexpectedEof);

    let follow_up = source
        .finish::<(), ProbeError>(Err(ProbeError::Format(FormatError::UnexpectedSourceEof {
            expected: 9,
            available: 8,
        })))
        .unwrap_err();
    drop(backing);
    let ProbeError::Format(FormatError::UnexpectedSourceEof {
        expected,
        available,
    }) = follow_up
    else {
        panic!("expected ProbeError::Format after captured I/O error was taken, got {follow_up:?}");
    };
    assert_eq!((expected, available), (9, 8));
}
