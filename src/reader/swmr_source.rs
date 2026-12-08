//! Positioned-I/O source for SWMR readers.

use std::io;

use hdf5_pure_core::__private::{FileRange, MetadataBytesExt};
use hdf5_pure_core::{MetadataBytes, PhysicalAddress};
use hdf5_pure_fs::__private::FileBackend;
use hdf5_pure_io::__private::LockedMetadataCache;

use crate::address::ImageBounds;
use crate::error::{Error, FormatError};
use crate::source::{MetadataCacheConfig, MetadataCacheStats, Source};
use crate::superblock::Superblock;
use crate::width::FormatWidths;

/// A positioned-I/O [`Source`] for a SWMR reader with an optional metadata cache.
///
/// [`Source::len`] queries the live file length, and [`Source::read_at`] and
/// [`Source::read_exact_at`] read against live extents through the inner [`RefreshableSource`]
/// without updating its cached length.
/// [`refreshed_len`](Self::refreshed_len) returns the byte length observed at open or during the
/// last successful [`try_refresh`](Self::try_refresh). Metadata reads use the cache when enabled,
/// and [`invalidate_metadata_cache`](Self::invalidate_metadata_cache) removes all cached entries
/// after a refresh.
pub(super) struct SwmrSource {
    source: Box<dyn RefreshableSource>,
    cache: Option<LockedMetadataCache>,
}

impl SwmrSource {
    /// Wraps `source` with an optional metadata cache configured by `metadata_cache`.
    pub(super) fn new(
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
    pub(super) fn try_refresh(
        &mut self,
        mut validate: impl FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        self.source.try_refresh(&mut validate)
    }

    /// Removes all entries from the metadata cache when caching is enabled.
    pub(super) fn invalidate_metadata_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.invalidate_all();
        }
    }

    /// Returns the byte length cached at open or during the last successful refresh.
    pub(super) fn refreshed_len(&self) -> u64 {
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

impl Source for SwmrSource {
    fn len(&self) -> u64 {
        self.source.live_len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.source.read_at_live(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.source.read_exact_at_live(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        match &self.cache {
            Some(_) => Ok(self.read_metadata(offset, len)?.into_vec()),
            None => self.source.read_exact_at_live(offset, len),
        }
    }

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

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.cache.as_ref().and_then(LockedMetadataCache::stats)
    }

    fn reset_metadata_cache_stats(&self) {
        if let Some(cache) = &self.cache {
            cache.reset_stats();
        }
    }
}

/// A [`Source`] whose cached length can be refreshed and whose live extent can be read without
/// updating that cached length.
pub(super) trait RefreshableSource: Source + Send + Sync {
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

impl RefreshableSource for FileBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        FileBackend::try_refresh_len(self, validate)
    }

    fn live_len(&self) -> u64 {
        FileBackend::live_len(self)
    }

    fn read_at_live(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        FileBackend::read_at_live(self, offset, buf)
    }

    fn read_exact_at_live(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        FileBackend::read_exact_at_live(self, offset, len)
    }
}

/// Superblock metadata validated during a SWMR refresh before committing the updated file state.
pub(super) struct RefreshedSuperblock {
    pub(super) superblock: Superblock,
    pub(super) widths: FormatWidths,
    pub(super) opened: ImageBounds,
}
