//! Borrowed [`StorageBackend`] adapter implementing [`Source`] with backend error capture.

use alloc::format;
use core::cell::RefCell;

use hdf5_pure_core::{FormatError, Source};

use super::storage::{self, StorageBackend, StorageError};

/// A borrowed [`StorageBackend`] implementing [`Source`] with backend error capture.
///
/// Performs positioned reads through the borrowed [`StorageBackend`] within the recorded byte
/// length. Call [`finish`](Self::finish) after a fallible traversal to recover any captured
/// [`StorageBackend::Error`].
#[derive(Debug)]
pub struct ProbingSource<'a, S: StorageBackend> {
    backend: &'a S,
    len: u64,
    backend_error: RefCell<Option<S::Error>>,
}

impl<'a, S: StorageBackend> ProbingSource<'a, S> {
    /// Borrows `backend` for reading up to `len` bytes.
    pub fn new(backend: &'a S, len: u64) -> Self {
        Self {
            backend,
            len,
            backend_error: RefCell::new(None),
        }
    }

    /// Returns the borrowed [`StorageBackend`].
    pub fn backend(&self) -> &'a S {
        self.backend
    }

    /// Replaces a traversal failure with a captured backend error if one was recorded.
    ///
    /// # Errors
    ///
    /// Returns `E` converted from the captured [`StorageBackend::Error`] if `result` is `Err` and
    /// a read recorded one, clearing the stored error. Otherwise returns `result`'s error.
    pub fn finish<T, E>(&self, result: Result<T, E>) -> Result<T, E>
    where
        E: From<S::Error>,
    {
        result.map_err(|error| {
            self.backend_error
                .borrow_mut()
                .take()
                .map_or(error, E::from)
        })
    }
}

impl<S: StorageBackend> Source for ProbingSource<'_, S> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let Self {
            backend,
            len,
            backend_error,
        } = self;
        storage::read_bounded(*backend, *len, offset, buf).map_err(|error| match error {
            StorageError::Backend(error) => {
                let message = format!("{error}");
                *backend_error.borrow_mut() = Some(error);
                FormatError::Source(message)
            }
            StorageError::Format(error) => error,
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use core::fmt;

    use hdf5_pure_core::{FormatError, Source as _};

    use super::ProbingSource;
    use crate::image::{InMemoryBackend, StorageBackend};

    #[test]
    fn probing_source_reads_within_bounds_and_exposes_in_memory_backend() {
        let backing = InMemoryBackend::from_vec(b"01234567".to_vec());
        let source = ProbingSource::new(&backing, 8);
        assert_eq!(source.len(), 8);
        assert_eq!(StorageBackend::len(source.backend()).unwrap(), 8);
        assert_eq!(source.read_exact_at(2, 4).unwrap(), b"2345");
    }

    #[test]
    fn probing_source_read_past_recorded_length_returns_unexpected_source_eof() {
        let backing = InMemoryBackend::from_vec(b"01234567".to_vec());
        let source = ProbingSource::new(&backing, 4);
        let err = source.finish(source.read_exact_at(2, 4)).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedSourceEof {
                expected: 6,
                available: 4,
            }
        );
    }

    #[test]
    fn probing_source_finish_restores_in_memory_short_read_error_once() {
        let backing = InMemoryBackend::from_vec(b"ab".to_vec());
        let source = ProbingSource::new(&backing, 8);
        let raw = source.read_exact_at(0, 4);
        let expected_inner = FormatError::UnexpectedSourceEof {
            expected: 4,
            available: 2,
        };
        assert_eq!(raw, Err(FormatError::Source(format!("{expected_inner}"))));
        let err = source.finish(raw).unwrap_err();
        assert_eq!(err, expected_inner);

        let follow_up = source
            .finish::<(), FormatError>(Err(FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8,
            }))
            .unwrap_err();
        assert_eq!(
            follow_up,
            FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8,
            }
        );
    }

    #[test]
    fn probing_source_finish_restores_custom_backend_error_once() {
        let backing = FailingReadBackend {
            failure: BackendFailure("bus fault"),
        };
        let source = ProbingSource::new(&backing, 8);
        let raw = source.read_exact_at(0, 4);
        assert_eq!(
            raw,
            Err(FormatError::Source(format!("{}", backing.failure)))
        );
        let err = source.finish(raw.map_err(ProbeError::from)).unwrap_err();
        assert_eq!(err, ProbeError::Backend(BackendFailure("bus fault")));

        let follow_up = source
            .finish::<(), ProbeError>(Err(ProbeError::Format(FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8,
            })))
            .unwrap_err();
        assert_eq!(
            follow_up,
            ProbeError::Format(FormatError::UnexpectedSourceEof {
                expected: 9,
                available: 8,
            })
        );
    }

    struct FailingReadBackend {
        failure: BackendFailure,
    }

    impl StorageBackend for FailingReadBackend {
        type Error = BackendFailure;

        fn len(&self) -> Result<u64, BackendFailure> {
            Ok(8)
        }

        fn read_exact_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), BackendFailure> {
            Err(self.failure)
        }

        fn write_all_at(&mut self, _offset: u64, _bytes: &[u8]) -> Result<(), BackendFailure> {
            Err(self.failure)
        }

        fn set_len(&mut self, _len: u64) -> Result<(), BackendFailure> {
            Err(self.failure)
        }

        fn sync_data(&mut self) -> Result<(), BackendFailure> {
            Err(self.failure)
        }

        fn sync_all(&mut self) -> Result<(), BackendFailure> {
            Err(self.failure)
        }
    }

    #[derive(Debug, Eq, PartialEq)]
    enum ProbeError {
        Backend(BackendFailure),
        Format(FormatError),
    }

    impl From<FormatError> for ProbeError {
        fn from(error: FormatError) -> Self {
            Self::Format(error)
        }
    }

    impl From<BackendFailure> for ProbeError {
        fn from(error: BackendFailure) -> Self {
            Self::Backend(error)
        }
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct BackendFailure(&'static str);

    impl fmt::Display for BackendFailure {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }
}
