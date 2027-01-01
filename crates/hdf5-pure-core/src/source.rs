//! Random-access byte sources and metadata-cache settings.
//!
//! Readers read file bytes through [`Source`]. Callers configure bounded metadata caching with
//! [`MetadataCacheConfig`] and inspect counters and occupancy through [`MetadataCacheStats`].

use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;

use crate::address::PhysicalAddress;
use crate::error::FormatError;
use crate::fallible_alloc;
use crate::metadata_bytes::{MetadataBytes, MetadataBytesExt as _, MetadataFrame};
use crate::read_at::ReadAt;
use crate::region::FileRange;

/// A random-access, read-only source of the bytes of an HDF5 file.
///
/// Read offsets are byte positions measured from the beginning of the source. Implementations
/// fill the complete requested buffer or return an error.
///
/// Blanket implementations forward every method through `&S` and [`Box<S>`](Box), including
/// `&dyn Source` and `Box<dyn Source>`, in `no_std` builds with `alloc`.
///
/// # Implementing `Source`
///
/// Implement [`len`](Source::len) and [`read_at`](Source::read_at). The other methods have default
/// implementations.
///
/// The reader treats a source as immutable. Its length must remain accurate and constant, and
/// repeated reads must return the same bytes. Use `hdf5_pure::File::open_swmr` to read a file that
/// another process is appending to. Implementations over mutable handles must synchronize access,
/// as `hdf5_pure::ReadSeekSource` does with a mutex.
///
/// Metadata parsers call [`read_metadata`](Source::read_metadata), which may borrow resident
/// bytes or share an immutable allocation. Its default calls
/// [`read_metadata_at`](Source::read_metadata_at). A source with base-relative offsets also
/// implements [`metadata_origin`](Source::metadata_origin) to identify its physical origin.
///
/// To cache metadata reads, pass a [`MetadataCacheConfig`] through
/// `hdf5_pure::FileAccessProperties::with_metadata_cache` when opening with
/// `hdf5_pure::File::from_source_with_options`. A wrapper that forwards metadata reads also
/// forwards [`metadata_cache_stats`](Source::metadata_cache_stats) and
/// [`reset_metadata_cache_stats`](Source::reset_metadata_cache_stats).
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{FormatError, Source};
///
/// struct SliceSource<'a>(&'a [u8]);
///
/// impl Source for SliceSource<'_> {
///     fn len(&self) -> u64 {
///         self.0.len() as u64
///     }
///
///     fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
///         let end = offset
///             .checked_add(buf.len() as u64)
///             .ok_or(FormatError::OffsetOverflow {
///                 offset,
///                 length: buf.len() as u64,
///             })?;
///         let available = self.len();
///         let slice = usize::try_from(offset)
///             .ok()
///             .zip(usize::try_from(end).ok())
///             .and_then(|(start, stop)| self.0.get(start..stop))
///             .ok_or(FormatError::UnexpectedSourceEof {
///                 expected: end,
///                 available,
///             })?;
///         buf.copy_from_slice(slice);
///         Ok(())
///     }
/// }
///
/// let source = SliceSource(&[10, 20, 30, 40]);
/// assert_eq!(source.read_exact_at(1, 2)?, [20, 30]);
/// let metadata = source.read_metadata(2, 2)?;
/// assert_eq!(metadata.as_ref(), &[30, 40]);
/// assert_eq!(metadata.offset(), 2);
/// # Ok::<(), FormatError>(())
/// ```
#[expect(
    clippy::len_without_is_empty,
    reason = "`len` here is a file's byte length, not a container's count — the shape of \
              `std::fs::Metadata::len`, which ships without an `is_empty` for the same \
              reason. An HDF5 file is never empty (the signature alone is eight bytes), so \
              an `is_empty` on this trait would be a public method with no caller, and one \
              an implementation could contradict its own `len` with"
)]
pub trait Source {
    /// Returns the number of readable bytes in the source.
    ///
    /// Report the actual readable extent. The default [`read_exact_at`](Self::read_exact_at)
    /// checks this bound before allocating a buffer whose length may come from an untrusted
    /// file. An overstated extent permits allocations larger than the readable data.
    fn len(&self) -> u64;

    /// Reads exactly `buf.len()` bytes at `offset` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the request ends past
    /// [`len`](Self::len), [`FormatError::OffsetOverflow`] if `offset + buf.len()`
    /// exceeds [`u64::MAX`], and [`FormatError::Source`] if a backend read fails.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError>;

    /// Reads `len` bytes at `offset` into a new vector.
    ///
    /// Checks `offset + len` against [`len`](Self::len) before allocating the
    /// buffer or calling [`read_at`](Self::read_at).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + len` exceeds
    /// [`u64::MAX`], [`FormatError::UnexpectedSourceEof`] if `offset + len`
    /// exceeds the source extent, or [`FormatError::AllocationFailed`] if
    /// reserving the output buffer fails. Propagates errors from [`read_at`](Self::read_at).
    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        let end = offset
            .checked_add(len as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: len as u64,
            })?;
        if end > self.len() {
            return Err(FormatError::UnexpectedSourceEof {
                expected: end,
                available: self.len(),
            });
        }
        let mut buf = fallible_alloc::zeroed_bytes(len)?;
        self.read_at(offset, &mut buf)?;
        Ok(buf)
    }

    /// Reads metadata bytes through the source's metadata cache, where enabled.
    ///
    /// The default implementation performs an uncached exact read. Raw dataset
    /// payload readers intentionally call [`read_exact_at`](Self::read_exact_at)
    /// instead, so a metadata cache does not retain user data chunks.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`read_exact_at`](Self::read_exact_at).
    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.read_exact_at(offset, len)
    }

    /// Returns the physical file position represented by source offset zero.
    ///
    /// The default is zero. A base-relative view adds its base to its inner source's origin.
    /// Metadata owners returned by [`read_metadata`](Self::read_metadata) use physical positions,
    /// while read offsets remain relative to this origin.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a view's physical origin exceeds [`u64::MAX`].
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(0)
    }

    /// Reads metadata with immutable ownership and a checked physical range.
    ///
    /// Returns exactly `len` bytes at physical position
    /// [`metadata_origin`](Self::metadata_origin) `+ offset`. An override may borrow resident
    /// bytes or share an allocation. The default takes ownership of the vector returned by
    /// [`read_metadata_at`](Self::read_metadata_at), preserving overrides of that method.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if the owned adapter returns a different byte count,
    /// [`FormatError::OffsetOverflow`] if the physical range exceeds [`u64::MAX`], and errors from
    /// [`read_metadata_at`](Self::read_metadata_at) or [`metadata_origin`](Self::metadata_origin).
    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = self.read_metadata_at(offset, len)?;
        require_metadata_length(offset, len, bytes.len())?;
        MetadataBytes::owned(metadata_range(self.metadata_origin()?, offset, len)?, bytes)
    }

    /// Returns metadata-cache statistics, or `None` if caching is disabled.
    ///
    /// The default returns `None`. A wrapper that forwards metadata reads to an inner source
    /// must also forward this method and
    /// [`reset_metadata_cache_stats`](Self::reset_metadata_cache_stats).
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        None
    }

    /// Resets cumulative metadata-cache counters, retaining cached entries.
    ///
    /// The default does nothing. Cache implementations preserve the current entry and byte counts.
    fn reset_metadata_cache_stats(&self) {}
}

// Forward `Source` through references and boxes so `&S`, `&dyn Source`,
// and `Box<dyn Source>` are all usable wherever an `S: Source` is.
impl<S: Source + ?Sized> Source for &S {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        (**self).read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        (**self).metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = (**self).read_metadata(offset, len)?;
        require_metadata_length(offset, len, bytes.len())?;
        Ok(bytes)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        (**self).metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        (**self).reset_metadata_cache_stats();
    }
}

impl<S: Source + ?Sized> Source for Box<S> {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        (**self).read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        (**self).read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        (**self).metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = (**self).read_metadata(offset, len)?;
        require_metadata_length(offset, len, bytes.len())?;
        Ok(bytes)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        (**self).metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        (**self).reset_metadata_cache_stats();
    }
}

impl Source for MetadataFrame<'_> {
    fn len(&self) -> u64 {
        self.bytes().len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        ReadAt::read_into(self.bytes(), PhysicalAddress::new(offset), buf)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin().get())
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let physical = metadata_range(self.origin().get(), offset, len)?;
        let local = metadata_range(0, offset, len)?;
        MetadataBytes::borrowed(physical, local.slice(self.bytes())?)
    }
}

/// Initial metadata-cache settings for streaming file access.
///
/// Bounds the bytes retained for metadata reads when a file is opened with
/// `hdf5_pure::FileAccessProperties::with_metadata_cache`, including through
/// `hdf5_pure::File::open_with_options`, `hdf5_pure::File::open_swmr_with_options`, and
/// `hdf5_pure::File::from_source_with_options`. Raw dataset payload reads use
/// [`Source::read_exact_at`] and are not admitted to this cache.
///
/// libhdf5 sets its metadata-cache budget with `H5Pset_mdc_config`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::MetadataCacheConfig;
///
/// let config = MetadataCacheConfig::new(1024 * 1024).with_max_entry_bytes(16 * 1024);
/// assert_eq!(config.max_bytes(), 1024 * 1024);
/// assert_eq!(config.max_entry_bytes(), 16 * 1024);
/// assert!(config.is_enabled());
/// assert!(!MetadataCacheConfig::disabled().is_enabled());
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetadataCacheConfig {
    max_bytes: usize,
    max_entry_bytes: usize,
}

impl MetadataCacheConfig {
    /// Creates a metadata-cache configuration with a total byte budget.
    ///
    /// The default entry cap is the smaller of 64 KiB and the total byte budget. Use
    /// [`with_max_entry_bytes`](Self::with_max_entry_bytes) to change the entry cap.
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        let max_entry_bytes = if max_bytes < DEFAULT_METADATA_CACHE_MAX_ENTRY_BYTES {
            max_bytes
        } else {
            DEFAULT_METADATA_CACHE_MAX_ENTRY_BYTES
        };
        Self {
            max_bytes,
            max_entry_bytes,
        }
    }

    /// Returns a configuration that disables metadata caching.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            max_bytes: 0,
            max_entry_bytes: 0,
        }
    }

    /// Sets the total metadata-cache byte budget.
    ///
    /// Clamps [`max_entry_bytes`](Self::max_entry_bytes) to `max_bytes` if the entry cap exceeds
    /// the new budget.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        if self.max_entry_bytes > max_bytes {
            self.max_entry_bytes = max_bytes;
        }
        self
    }

    /// Sets the maximum size of a single metadata read admitted to the cache.
    #[must_use]
    pub const fn with_max_entry_bytes(mut self, max_entry_bytes: usize) -> Self {
        self.max_entry_bytes = max_entry_bytes;
        self
    }

    /// Returns the total metadata-cache byte budget.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the maximum size of one cached metadata entry.
    #[must_use]
    pub const fn max_entry_bytes(&self) -> usize {
        self.max_entry_bytes
    }

    /// Returns `true` if both [`max_bytes`](Self::max_bytes) and
    /// [`max_entry_bytes`](Self::max_entry_bytes) are nonzero.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.max_bytes > 0 && self.max_entry_bytes > 0
    }
}

impl Default for MetadataCacheConfig {
    /// Returns [`MetadataCacheConfig::disabled`].
    fn default() -> Self {
        Self::disabled()
    }
}

/// Cumulative metadata-cache counters and current occupancy.
///
/// Returned by [`Source::metadata_cache_stats`] and `hdf5_pure::File::metadata_cache_stats`.
/// Counters accumulate from file opening or the last call to
/// [`Source::reset_metadata_cache_stats`] or `hdf5_pure::File::reset_metadata_cache_stats`.
/// [`entries`](Self::entries) and [`bytes`](Self::bytes) report the currently retained entries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MetadataCacheStats {
    hits: u64,
    misses: u64,
    oversize_reads: u64,
    evictions: u64,
    invalidations: u64,
    entries: usize,
    bytes: usize,
}

impl MetadataCacheStats {
    /// Returns the number of metadata reads served from the cache.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the number of eligible metadata reads absent from the cache.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Returns the number of metadata reads exceeding the entry or total byte budget.
    ///
    /// These reads are included in [`reads`](Self::reads) and excluded from
    /// [`misses`](Self::misses) and [`hit_rate`](Self::hit_rate).
    #[must_use]
    pub const fn oversize_reads(&self) -> u64 {
        self.oversize_reads
    }

    /// Returns the number of entries evicted to satisfy [`MetadataCacheConfig::max_bytes`].
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Returns the number of entries invalidated by overlapping in-place writes, SWMR refreshes,
    /// or SWMR checksum-mismatch retries.
    ///
    /// Returns zero for a non-SWMR read-only session. Increasing the byte budget does not prevent
    /// invalidation when in-place writes overwrite cached metadata or a SWMR reader clears the
    /// cache on `hdf5_pure::File::refresh` or a metadata checksum mismatch.
    #[must_use]
    pub const fn invalidations(&self) -> u64 {
        self.invalidations
    }

    /// Returns the number of cached entries.
    ///
    /// Dividing [`bytes`](Self::bytes) by this count gives the mean retained capacity per entry.
    #[must_use]
    pub const fn entries(&self) -> usize {
        self.entries
    }

    /// Returns the payload capacity retained by cache entries.
    ///
    /// Compare against [`MetadataCacheConfig::max_bytes`]. Owners held outside the cache may keep
    /// allocations alive after eviction. Ownership bookkeeping is excluded.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns the sum of hits, misses, and reads too large to admit.
    ///
    /// [`hit_rate`](Self::hit_rate) excludes reads too large to admit from its denominator.
    #[must_use]
    pub const fn reads(&self) -> u64 {
        self.hits
            .saturating_add(self.misses)
            .saturating_add(self.oversize_reads)
    }

    /// Returns the fraction of eligible metadata reads served from the cache.
    ///
    /// Returns `None` before the first eligible read. Reads too large to admit are excluded.
    #[must_use]
    pub fn hit_rate(&self) -> Option<f64> {
        let eligible = self.hits.saturating_add(self.misses);
        if eligible == 0 {
            return None;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a hit rate is a ratio, and f64 holds these counts exactly far past any \
                      read count a process will reach"
        )]
        Some(self.hits as f64 / eligible as f64)
    }
}

/// The counters and occupancy a workspace crate supplies to construct a [`MetadataCacheStats`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MetadataCacheStatsFields {
    /// Metadata reads served from the cache.
    pub hits: u64,
    /// Eligible metadata reads absent from the cache.
    pub misses: u64,
    /// Metadata reads exceeding the entry or total byte budget.
    pub oversize_reads: u64,
    /// Entries evicted to satisfy [`MetadataCacheConfig::max_bytes`].
    pub evictions: u64,
    /// Entries invalidated by overlapping in-place writes or SWMR refreshes.
    pub invalidations: u64,
    /// Entries currently retained in the cache.
    pub entries: usize,
    /// Payload capacity currently retained by cached entries, in bytes.
    pub bytes: usize,
}

impl MetadataCacheStatsFields {
    /// Constructs a [`MetadataCacheStats`] from the supplied counters and occupancy.
    pub const fn build(self) -> MetadataCacheStats {
        let Self {
            hits,
            misses,
            oversize_reads,
            evictions,
            invalidations,
            entries,
            bytes,
        } = self;
        MetadataCacheStats {
            hits,
            misses,
            oversize_reads,
            evictions,
            invalidations,
            entries,
            bytes,
        }
    }
}

fn metadata_range(origin: u64, offset: u64, len: usize) -> Result<FileRange, FormatError> {
    FileRange::new(
        PhysicalAddress::new(origin).checked_add(offset)?,
        len as u64,
    )
}

fn require_metadata_length(offset: u64, len: usize, actual: usize) -> Result<(), FormatError> {
    if actual != len {
        return Err(FormatError::Source(format!(
            "the source returned {actual} bytes for a {len}-byte read at offset {offset}"
        )));
    }
    Ok(())
}

/// Default maximum size of one entry admitted to a streaming metadata cache.
const DEFAULT_METADATA_CACHE_MAX_ENTRY_BYTES: usize = 64 * 1024;

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::ToString as _;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;

    use rstest::rstest;

    use super::MetadataCacheConfig;
    use super::Source;
    use crate::address::PhysicalAddress;
    use crate::error::FormatError;
    use crate::region::FileRange;

    #[test]
    fn metadata_read_preserves_legacy_override_and_vector_allocation() {
        struct LegacySource {
            payload: Cell<Option<Vec<u8>>>,
            request: Cell<Option<(u64, usize)>>,
        }
        impl Source for LegacySource {
            fn len(&self) -> u64 {
                16
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), FormatError> {
                Err(FormatError::Source("unexpected payload read".into()))
            }
            fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
                self.request.set(Some((offset, len)));
                Ok(self.payload.take().unwrap())
            }
        }
        let payload = vec![1, 2, 3];
        let pointer = payload.as_ptr();
        let source = LegacySource {
            payload: Cell::new(Some(payload)),
            request: Cell::new(None),
        };
        let bytes = source.read_metadata(4, 3).unwrap();
        assert_eq!(bytes.as_ref(), &[1, 2, 3]);
        assert_eq!(bytes.offset(), 4);
        assert_eq!(bytes.as_ptr(), pointer);
        let owned = bytes.into_vec().unwrap();
        assert_eq!(owned.as_ptr(), pointer);
        assert_eq!(source.request.get(), Some((4, 3)));
    }

    #[rstest]
    #[case::small(2, 3, 4, 5)]
    #[case::large(0x1_0000_00f0, 64, 0x1_0000_0100, 4_294_967_600)]
    fn source_preflight_preserves_positions_without_backend_reads(
        #[case] offset: u64,
        #[case] len: usize,
        #[case] available: u64,
        #[case] expected: u64,
    ) {
        let source = ReadCountingSource {
            extent: available,
            reads: Cell::new(0),
        };
        let error = FormatError::UnexpectedSourceEof {
            expected,
            available,
        };
        assert_eq!(source.read_exact_at(offset, len).unwrap_err(), error);
        assert_eq!(source.reads.get(), 0);
        let range = FileRange::new(PhysicalAddress::new(offset), len as u64).unwrap();
        assert_eq!(range.require_within(available).unwrap_err(), error);
        assert_eq!(
            error.to_string(),
            format!(
                "unexpected source EOF: need end position {expected}, source extent is {available}"
            )
        );
    }

    #[test]
    fn source_preflight_reports_address_overflow_without_backend_reads() {
        assert_eq!(
            ReadCountingSource {
                extent: u64::MAX,
                reads: Cell::new(0)
            }
            .read_exact_at(u64::MAX, 1)
            .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        );
    }

    #[test]
    fn source_references_forward_metadata_reads() {
        struct MetadataSource {
            metadata_reads: Cell<usize>,
        }

        impl Source for MetadataSource {
            fn len(&self) -> u64 {
                16
            }

            fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
                buf.fill(0);
                Ok(())
            }

            fn read_metadata_at(&self, _offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
                self.metadata_reads.set(self.metadata_reads.get() + 1);
                Ok(vec![0xAB; len])
            }
        }

        fn read_metadata_via_trait<T: Source>(source: T) -> Vec<u8> {
            source.read_metadata_at(4, 3).unwrap()
        }

        let source = MetadataSource {
            metadata_reads: Cell::new(0),
        };

        assert_eq!(read_metadata_via_trait(&source), vec![0xAB; 3]);
        assert_eq!(source.metadata_reads.get(), 1);
    }

    #[rstest]
    #[case::shrink_clamps_entry_cap(MetadataCacheConfig::new(4096), 1024, 1024, 1024, true)]
    #[case::shrink_to_zero_disables(MetadataCacheConfig::new(4096), 0, 0, 0, false)]
    #[case::shrink_below_explicit_entry_cap_clamps(
        MetadataCacheConfig::new(4096).with_max_entry_bytes(8192),
        2048,
        2048,
        2048,
        true
    )]
    #[case::grow_preserves_entry_cap(
        MetadataCacheConfig::new(1024).with_max_entry_bytes(256),
        8192,
        8192,
        256,
        true
    )]
    #[case::grow_from_disabled_preserves_zero_entry_cap(
        MetadataCacheConfig::disabled(),
        4096,
        4096,
        0,
        false
    )]
    fn metadata_cache_config_with_max_bytes_clamps_entry_cap(
        #[case] initial: MetadataCacheConfig,
        #[case] new_max_bytes: usize,
        #[case] expected_max_bytes: usize,
        #[case] expected_max_entry_bytes: usize,
        #[case] expected_enabled: bool,
    ) {
        let updated = initial.with_max_bytes(new_max_bytes);
        assert_eq!(updated.max_bytes(), expected_max_bytes);
        assert_eq!(updated.max_entry_bytes(), expected_max_entry_bytes);
        assert_eq!(updated.is_enabled(), expected_enabled);
    }

    struct ReadCountingSource {
        extent: u64,
        reads: Cell<u32>,
    }

    impl Source for ReadCountingSource {
        fn len(&self) -> u64 {
            self.extent
        }
        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), FormatError> {
            self.reads.set(self.reads.get() + 1);
            Err(FormatError::Internal("unexpected backend read".into()))
        }
    }
}
