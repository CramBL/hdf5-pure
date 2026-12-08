//! Store-backed [`FileImage`] without a whole-file memory mirror.

use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, FileRange};
use hdf5_pure_core::{FormatError, MetadataBytes, MetadataCacheConfig, MetadataCacheStats, Source};

use crate::source::LockedMetadataCache;

use super::buffer::{BufferedWrites, WriteBuffering};
use super::file_image::FileImage;
use super::store::{self, ByteStore, ImageError};
use super::zeros;

/// A store-backed image without a whole-file mirror: reads are positioned I/O
/// against the backing store, served through a bounded metadata cache when one is
/// configured.
///
/// This is the backing a bounded read-write open uses,
/// and the reason [`FileImage`] exists. Resident memory is the cache budget
/// plus whatever the caller is parsing, independent of the file's size.
///
/// The end-of-file cursor is explicit ([`len`](Source::len)), seeded from the
/// store's real length at open and advanced by [`append`](FileImage::append) and appending
/// [`fill_zeros`](FileImage::fill_zeros). It is not re-read from the backing store, so it stays
/// the authority even if the backing cursor moves.
///
/// Every mutation invalidates the cache entries it overlaps *before* the write
/// reaches the store, so a concurrent-looking read can miss a fresh byte but
/// never return a stale one.
///
/// Without a mirror, every read overlays pending writes from [`BufferedWrites`] onto bytes read
/// from the backing store until those writes are flushed.
pub(crate) struct HandleImage<S: ByteStore> {
    writes: BufferedWrites<S>,
    /// Logical end-of-file, initialized from the store length at open.
    ///
    /// Updated after accepted appends, including zero batches, and successful truncation.
    len: u64,
    /// Bounded cache for metadata reads, bypassed when disabled.
    metadata_cache: LockedMetadataCache,
}

impl<S: ByteStore> HandleImage<S> {
    /// Wraps a backing `store` whose current length is `len`, caching metadata reads under
    /// `cache` (use [`MetadataCacheConfig::disabled`] to disable caching).
    pub(crate) fn new(store: S, len: u64, cache: MetadataCacheConfig) -> Self {
        Self {
            writes: BufferedWrites::new(store, len),
            len,
            metadata_cache: LockedMetadataCache::new(cache),
        }
    }

    /// Drops every cached read overlapping `[offset, offset + len)`.
    ///
    /// Called before each mutation. It is a no-op when caching is disabled or `len` is zero.
    fn invalidate(&self, offset: u64, len: u64) {
        self.metadata_cache.invalidate_overlapping(
            offset,
            ByteLength::new(len).to_usize().unwrap_or(usize::MAX),
        );
    }
}

impl<S: ByteStore> Source for HandleImage<S> {
    fn len(&self) -> u64 {
        self.len
    }

    /// Reads bytes from the backing store and overlays any pending writes.
    ///
    /// The backing read is clamped to the store's *real* length, not the
    /// image's: a pending append leaves addresses that are readable by this
    /// image's contract but do not exist yet in the store, and reading past the
    /// end of a store is an error, not a short read. Those addresses are covered
    /// by the pending writes that created them, which the overlay then supplies.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let end = store::checked_range_end(offset, buf.len(), self.len)?;
        let stored = self.writes.stored_len();
        // Where the backing store runs out inside this window: everything below comes
        // from the store, everything above it exists only as a pending write.
        let stored_end = stored.clamp(offset, end);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "stored_end is clamped to [offset, offset + buf.len()), so this is at \
                      most buf.len()"
        )]
        let take = (stored_end - offset) as usize;
        if take > 0 {
            self.writes.read_stored_at(offset, &mut buf[..take])?;
        }
        buf[take..].fill(0);
        debug_assert!(
            stored_end >= end || self.writes.covers(stored_end, end),
            "read of [{offset}, {end}) reaches past the store's {stored} bytes into a \
             range no pending write covers, so it would return zeros"
        );
        self.writes.overlay(offset, buf);
        Ok(())
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Ok(self.read_metadata(offset, len)?.into_vec())
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.metadata_cache.read_through(offset, len, || {
            MetadataBytes::from_vec(offset, self.read_exact_at(offset, len)?)
        })
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.metadata_cache.stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.metadata_cache.reset_stats();
    }
}

impl<S: ByteStore> FileImage for HandleImage<S> {
    type Error = S::Error;

    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, ImageError<S::Error>> {
        self.writes.disk_bytes()
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.writes.read_stored_at(offset, bytes)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, ImageError<S::Error>> {
        let addr = self.len;
        let new_len = addr
            .checked_add(bytes.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset: addr,
                length: bytes.len() as u64,
            })?;
        // The trait requires this invalidation. It is redundant for *this*
        // image implementation because reads past end-of-file are rejected: the
        // only way a cached entry can cover an address an append reuses is a
        // preceding `truncate`, which already invalidated everything it
        // discarded. It is kept because the obligation belongs to the contract,
        // not to this implementation's read-bounds policy.
        self.invalidate(addr, bytes.len() as u64);
        self.writes.write_at(addr, bytes)?;
        self.len = new_len;
        Ok(addr)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), ImageError<S::Error>> {
        // The mirror image fails loudly on this in every build because it indexes
        // its buffer, so this one must too so it does not extend the store behind the
        // `len` cursor and leave a later `append` overwriting what was written.
        // A caller bug that is a panic on one backing and silent corruption on the
        // other is exactly what the two being interchangeable has to rule out.
        let end = store::checked_range_end(offset, bytes.len(), self.len)?;
        debug_assert!(end <= self.len);
        self.invalidate(offset, bytes.len() as u64);
        self.writes.write_at(offset, bytes)
    }

    fn fill_zeros(&mut self, range: FileRange) -> Result<(), ImageError<S::Error>> {
        let append = zeros::appends(range, self.len())?;
        let bypass = self.writes.begin_zero_range(range.length())?;
        zeros::emit(range, |offset, bytes| {
            self.invalidate(offset, bytes.len() as u64);
            self.writes.write_zero_chunk(offset, bytes, bypass)?;
            if append {
                self.len += bytes.len() as u64;
            }
            Ok(())
        })
    }

    fn truncate(&mut self, len: u64) -> Result<(), ImageError<S::Error>> {
        if len > self.len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: len,
                available: self.len,
            }
            .into());
        }
        self.invalidate(len, self.len - len);
        self.writes.set_len(len)?;
        self.len = len;
        Ok(())
    }

    fn sync_data(&mut self) -> Result<(), ImageError<S::Error>> {
        self.writes.sync_data()
    }

    fn sync_all(&mut self) -> Result<(), ImageError<S::Error>> {
        self.writes.sync_all()
    }

    fn ordering_barrier(&mut self) -> Result<(), ImageError<S::Error>> {
        self.writes.ordering_barrier()
    }

    fn flush(&mut self) -> Result<(), ImageError<S::Error>> {
        self.writes.flush()
    }

    fn discard_pending_writes(&mut self) {
        self.writes.discard_pending_writes();
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), ImageError<S::Error>> {
        self.writes.set_mode(mode)
    }

    // No `as_slice`: withholding the whole-file slice is what this image is for.
}
