//! Positioned-I/O source for SWMR readers.

use alloc::boxed::Box;
#[cfg(feature = "std")]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use core::fmt;
#[cfg(feature = "std")]
use core::time::Duration;
#[cfg(feature = "std")]
use std::io;
#[cfg(feature = "std")]
use std::thread;

#[cfg(feature = "std")]
use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _};
#[cfg(feature = "std")]
use hdf5_pure_core::MetadataBytes;
#[cfg(feature = "std")]
use hdf5_pure_core::MetadataCacheConfig;
#[cfg(feature = "std")]
use hdf5_pure_core::MetadataCacheStats;
#[cfg(feature = "std")]
use hdf5_pure_core::PhysicalAddress;
#[cfg(feature = "std")]
use hdf5_pure_core::Source;
use hdf5_pure_core::Superblock;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::SohmTable;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::FileBackend;
#[cfg(feature = "std")]
use hdf5_pure_io::__private::LockedMetadataCache;
use hdf5_pure_metadata::__private::ImageBounds;

use crate::error::{Error, FormatError};

/// A positioned-I/O [`Source`] for a SWMR reader with an optional metadata cache.
///
/// [`Source::len`] queries the live file length, and [`Source::read_at`] and
/// [`Source::read_exact_at`] read against live extents through the inner [`RefreshableSource`]
/// without updating its cached length.
/// [`refreshed_len`](Self::refreshed_len) returns the byte length observed at open or during the
/// last successful [`try_refresh`](Self::try_refresh). Metadata reads use the cache when enabled,
/// and [`invalidate_metadata_cache`](Self::invalidate_metadata_cache) removes all cached entries
/// after a refresh or a checksum mismatch.
#[cfg(feature = "std")]
pub struct SwmrSource {
    source: Box<dyn RefreshableSource>,
    cache: Option<LockedMetadataCache>,
}

#[cfg(feature = "std")]
impl SwmrSource {
    /// Wraps `source` with an optional metadata cache configured by `metadata_cache`.
    pub fn new(
        source: impl RefreshableSource + 'static,
        metadata_cache: MetadataCacheConfig,
    ) -> Self {
        Self {
            source: Box::new(source),
            cache: metadata_cache
                .is_enabled()
                .then(|| LockedMetadataCache::new(metadata_cache)),
        }
    }

    /// Queries the inner source for its updated length and runs `validate` against a view bounded
    /// by that length.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if querying the file's length fails. Propagates validation errors
    /// inside the inner `Result`.
    pub fn try_refresh(
        &mut self,
        mut validate: impl FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        self.source.try_refresh(&mut validate)
    }

    /// Runs `read`, making up to [`SWMR_METADATA_READ_ATTEMPTS`] attempts on checksum mismatches.
    ///
    /// Invalidates the metadata cache on each checksum mismatch and pauses between attempts with
    /// [`sleep_before_retry`].
    ///
    /// # Errors
    ///
    /// Returns the error from `read` on the first error that is not a checksum mismatch, or after
    /// [`SWMR_METADATA_READ_ATTEMPTS`] checksum mismatches.
    pub fn retry_checksum_read<T, E: ChecksumMismatchError>(
        &self,
        mut read: impl FnMut(&Self, bool) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut attempt = 0;
        loop {
            attempt += 1;
            let last_attempt = attempt >= SWMR_METADATA_READ_ATTEMPTS;
            match read(self, last_attempt) {
                Ok(value) => return Ok(value),
                Err(error) if error.is_checksum_mismatch() => {
                    self.invalidate_metadata_cache();
                    if last_attempt {
                        return Err(error);
                    }
                    sleep_before_retry(attempt);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Removes all entries from the metadata cache when caching is enabled.
    pub fn invalidate_metadata_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.invalidate_all();
        }
    }

    /// Returns the byte length cached at open or during the last successful refresh.
    pub fn refreshed_len(&self) -> u64 {
        self.source.len()
    }

    fn read_uncached_metadata(
        &self,
        offset: u64,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = self.source.read_exact_at_live(offset, len)?;
        let start = PhysicalAddress::new(self.source.metadata_origin()?).checked_add(offset)?;
        let range = FileRange::new(start, len as u64)?;
        MetadataBytes::owned(range, bytes)
    }
}

#[cfg(feature = "std")]
impl Source for SwmrSource {
    #[inline]
    fn len(&self) -> u64 {
        self.source.live_len()
    }

    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.source.read_at_live(offset, buf)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.source.read_exact_at_live(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        match &self.cache {
            Some(_) => Ok(self.read_metadata(offset, len)?.into_vec()),
            None => self.source.read_exact_at_live(offset, len),
        }
    }

    #[inline]
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.source.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        match &self.cache {
            Some(cache) => {
                cache.read_through(offset, len, || self.read_uncached_metadata(offset, len))
            }
            None => self.read_uncached_metadata(offset, len),
        }
    }

    #[inline]
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.cache.as_ref().and_then(LockedMetadataCache::stats)
    }

    #[inline]
    fn reset_metadata_cache_stats(&self) {
        if let Some(cache) = &self.cache {
            cache.reset_stats();
        }
    }
}

#[cfg(feature = "std")]
impl fmt::Debug for SwmrSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwmrSource").finish_non_exhaustive()
    }
}

/// A [`Source`] whose cached length can be refreshed and whose live extent can be read without
/// updating that cached length.
#[cfg(feature = "std")]
pub trait RefreshableSource: Source + Send + Sync {
    /// Queries the file's current length, runs `validate` against a [`Source`] bounded by that
    /// length, and commits the updated length only if `validate` returns `Ok`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if querying the file's length fails.
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>>;

    /// Returns the current readable byte length without updating the cached length.
    fn live_len(&self) -> u64 {
        self.len()
    }

    /// Reads into `buf` at `offset` against the current readable extent without updating the
    /// cached length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + buf.len()` overflows [`u64`],
    /// [`FormatError::UnexpectedSourceEof`] if the range exceeds the current extent, or
    /// [`FormatError::Source`] if querying the file's length or reading bytes fails.
    fn read_at_live(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.read_at(offset, buf)
    }

    /// Reads `len` bytes at `offset` into a new vector against the current readable extent
    /// without updating the cached length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + len` overflows [`u64`],
    /// [`FormatError::UnexpectedSourceEof`] if the range exceeds the current extent, or
    /// [`FormatError::Source`] if querying the file's length or reading bytes fails.
    fn read_exact_at_live(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.read_exact_at(offset, len)
    }
}

#[cfg(feature = "fs")]
impl RefreshableSource for FileBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        Self::try_refresh_len(self, validate)
    }

    fn live_len(&self) -> u64 {
        Self::live_len(self)
    }

    fn read_at_live(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        Self::read_at_live(self, offset, buf)
    }

    fn read_exact_at_live(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Self::read_exact_at_live(self, offset, len)
    }
}

/// Superblock and shared-message metadata validated during a SWMR refresh before updating the file state.
#[derive(Debug)]
pub struct RefreshedSuperblock {
    /// Parsed superblock from the refreshed view.
    pub superblock: Superblock,
    /// Offset and length widths from the refreshed superblock.
    pub widths: FormatWidths,
    /// Validated file extent and address map of the refreshed image.
    pub opened: ImageBounds,
    /// Shared-message master table read from the refreshed superblock extension, if present.
    pub sohm_table: Option<Box<SohmTable>>,
}

/// Classifies an error as a metadata checksum mismatch eligible for SWMR retry.
pub trait ChecksumMismatchError {
    /// Returns `true` if this error is or wraps [`FormatError::ChecksumMismatch`].
    fn is_checksum_mismatch(&self) -> bool;
}

impl ChecksumMismatchError for FormatError {
    fn is_checksum_mismatch(&self) -> bool {
        matches!(self, Self::ChecksumMismatch { .. })
    }
}

impl ChecksumMismatchError for Error {
    fn is_checksum_mismatch(&self) -> bool {
        if let Self::Format(error)
        | Self::AttributeDecode { source: error, .. }
        | Self::CopyScreenUnreadable { source: error, .. } = self
        {
            error.is_checksum_mismatch()
        } else if let Self::PersistedFreeSpace { source, .. } = self {
            source.is_checksum_mismatch()
        } else {
            false
        }
    }
}

/// Pauses for a linear microsecond delay before the next SWMR retry attempt.
///
/// Sleeps for `attempt` multiples of 50 microseconds.
#[cfg(feature = "std")]
pub fn sleep_before_retry(attempt: u32) {
    thread::sleep(Duration::from_micros(
        SWMR_RETRY_BACKOFF_STEP_MICROS * u64::from(attempt),
    ));
}

/// The maximum number of attempts for a SWMR metadata read or superblock refresh.
///
/// libhdf5 defaults to 100 read attempts for checksummed SWMR metadata
/// (`H5F_SWMR_METADATA_READ_ATTEMPTS` in `H5Fprivate.h` and `H5C__load_entry` in `H5Centry.c`,
/// HDF5 2.2.0).
pub const SWMR_METADATA_READ_ATTEMPTS: u32 = 100;
#[cfg(feature = "std")]
const SWMR_RETRY_BACKOFF_STEP_MICROS: u64 = 50;

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::string::String;

    use hdf5_pure_core::{Datatype, MessageType, RelativeAddress};
    use rstest::rstest;

    use super::ChecksumMismatchError as _;
    use crate::error::{Error, FormatError};

    #[rstest]
    #[case::checksum_mismatch(checksum_mismatch(), true)]
    #[case::other_format_error(FormatError::InvalidBTreeSignature, false)]
    fn format_error_classifies_checksum_mismatch(
        #[case] error: FormatError,
        #[case] expected: bool,
    ) {
        assert_eq!(error.is_checksum_mismatch(), expected);
    }

    #[rstest]
    #[case::direct_format(Error::Format(checksum_mismatch()), true)]
    #[case::attribute_decode(
        Error::AttributeDecode {
            name: String::from("a"),
            source: checksum_mismatch(),
        },
        true
    )]
    #[case::copy_screen_unreadable(
        Error::CopyScreenUnreadable {
            message: MessageType::DATATYPE,
            source: checksum_mismatch(),
        },
        true
    )]
    #[case::persisted_free_space(
        Error::PersistedFreeSpace {
            manager_slot: 0,
            header_address: RelativeAddress::new(64),
            section_list_address: None,
            section: None,
            source: Box::new(Error::Format(checksum_mismatch())),
        },
        true
    )]
    #[case::non_checksum_format(Error::Format(FormatError::InvalidBTreeSignature), false)]
    #[case::non_checksum_persisted_free_space(
        Error::PersistedFreeSpace {
            manager_slot: 0,
            header_address: RelativeAddress::new(64),
            section_list_address: None,
            section: None,
            source: Box::new(Error::Format(FormatError::InvalidBTreeSignature)),
        },
        false
    )]
    #[case::unsupported_attribute_datatype(
        Error::AttributeDatatypeUnsupported {
            name: String::from("a"),
            datatype: Datatype::i32(),
        },
        false
    )]
    #[case::unrelated_error(Error::StaleHandle, false)]
    fn error_classifies_wrapped_checksum_mismatches(#[case] error: Error, #[case] expected: bool) {
        assert_eq!(error.is_checksum_mismatch(), expected);
    }

    fn checksum_mismatch() -> FormatError {
        FormatError::ChecksumMismatch {
            expected: 1,
            computed: 2,
        }
    }
}
