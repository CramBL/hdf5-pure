use std::fs;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::MetadataBytes;

use crate::convert::Narrow;
use crate::error::{Error, FormatError};
use crate::source::{LockedMetadataCache, MetadataCacheConfig, MetadataCacheStats, Source};

use super::buffer::{BufferedWrites, WriteBuffering};
use super::file_image::FileImage;
use super::persisted;
use super::zeros;

/// A file-backed image that holds no whole-file mirror: reads are positioned I/O
/// against the handle, served through a bounded metadata cache when one is
/// configured. This is the backing a bounded read-write open uses,
/// and the reason [`FileImage`] exists — resident memory is the cache budget
/// plus whatever the caller is parsing, independent of the file's size.
///
/// The end-of-file cursor is explicit ([`len`](Source::len)), seeded from the
/// file's real length at open and advanced by [`append`](FileImage::append) and appending
/// [`fill_zeros`](FileImage::fill_zeros). It is not re-read from the filesystem, so it stays the
/// authority even if the handle's own cursor moves.
///
/// Every mutation invalidates the cache entries it overlaps *before* the write
/// reaches the disk, so a concurrent-looking read can miss a fresh byte but
/// never return a stale one.
///
/// Holding no mirror is also what makes this the image that has to *overlay* its
/// pending writes onto every read: it has no second copy of the bytes to keep
/// current, so a buffered write is visible only through [`BufferedWrites`] until
/// it lands.
pub(crate) struct HandleImage {
    writes: BufferedWrites,
    /// Logical end-of-file, initialized from the file length at open.
    ///
    /// Updated after accepted appends, including zero batches, and successful truncation.
    len: u64,
    /// Bounded cache for metadata reads, bypassed when disabled.
    metadata_cache: LockedMetadataCache,
}

impl HandleImage {
    /// Wrap an open read/write `handle` whose current length is `len`, caching
    /// metadata reads under `cache` (see [`MetadataCacheConfig::disabled`] to
    /// opt out).
    pub(crate) fn new(handle: fs::File, len: u64, cache: MetadataCacheConfig) -> Self {
        Self {
            writes: BufferedWrites::new(handle, len),
            len,
            metadata_cache: LockedMetadataCache::new(cache),
        }
    }

    /// Drop every cached read overlapping `[offset, offset + len)`. Called before
    /// each mutation; a no-op when caching is off or the range is empty.
    fn invalidate(&self, offset: u64, len: u64) {
        self.metadata_cache
            .invalidate_overlapping(offset, len.to_usize().unwrap_or(usize::MAX));
    }
}

impl Source for HandleImage {
    fn len(&self) -> u64 {
        self.len
    }

    /// Bytes from the file, with every pending write patched over them.
    ///
    /// The disk read is clamped to the file's *real* length rather than the
    /// image's: a pending append leaves addresses that are readable by this
    /// image's contract but do not exist yet on disk, and `read_exact` past the
    /// end of a file is an error, not a short read. Those addresses are covered
    /// by the pending writes that created them, which the overlay then supplies.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: buf.len() as u64,
            })?;
        if end > self.len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: end,
                available: self.len,
            });
        }
        let on_disk = self.writes.on_disk_len();
        // Where the disk runs out inside this window: everything below comes off
        // the file, everything above it exists only as a pending write.
        let disk_end = on_disk.clamp(offset, end);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "disk_end is clamped to [offset, offset + buf.len()), so this is at \
                      most buf.len()"
        )]
        let take = (disk_end - offset) as usize;
        if take > 0 {
            persisted::read_at_handle(self.writes.handle(), on_disk, offset, &mut buf[..take])?;
        }
        buf[take..].fill(0);
        debug_assert!(
            disk_end >= end || self.writes.covers(disk_end, end),
            "read of [{offset}, {end}) reaches past the file's {on_disk} bytes into a \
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

impl FileImage for HandleImage {
    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        self.writes.disk_bytes()
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        persisted::read_at_handle(
            self.writes.handle(),
            self.writes.on_disk_len(),
            offset,
            bytes,
        )
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        let addr = self.len;
        // The trait requires this invalidation. It is redundant for *this*
        // image implementation because reads past end-of-file are rejected: the
        // only way a cached entry can cover an address an append reuses is a
        // preceding `truncate`, which already invalidated everything it
        // discarded. It is kept because the obligation belongs to the contract,
        // not to this implementation's read-bounds policy.
        self.invalidate(addr, bytes.len() as u64);
        self.writes.write_at(addr, bytes)?;
        self.len += bytes.len() as u64;
        Ok(addr)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        // The mirror image fails loudly on this in every build — it indexes its
        // buffer — so this one must too rather than extend the file behind the
        // `len` cursor and leave a later `append` overwriting what was written.
        // A caller bug that is a panic on one backing and silent corruption on the
        // other is exactly what the two being interchangeable has to rule out.
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: bytes.len() as u64,
            })?;
        if end > self.len {
            return Err(FormatError::UnexpectedSourceEof {
                expected: end,
                available: self.len,
            }
            .into());
        }
        debug_assert!(end <= self.len);
        self.invalidate(offset, bytes.len() as u64);
        self.writes.write_at(offset, bytes)
    }

    fn fill_zeros(&mut self, range: FileRange) -> Result<(), Error> {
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

    fn truncate(&mut self, len: u64) -> Result<(), Error> {
        debug_assert!(
            len <= self.len,
            "truncate would grow the image: {len} > {}",
            self.len
        );
        self.invalidate(len, self.len.saturating_sub(len));
        self.writes.set_len(len)?;
        self.len = len;
        Ok(())
    }

    fn sync_data(&mut self) -> Result<(), Error> {
        self.writes.sync_data()
    }

    fn sync_all(&mut self) -> Result<(), Error> {
        self.writes.sync_all()
    }

    fn ordering_barrier(&mut self) -> Result<(), Error> {
        self.writes.ordering_barrier()
    }

    fn flush(&mut self) -> Result<(), Error> {
        self.writes.flush()
    }

    fn discard_pending_writes(&mut self) {
        self.writes.discard_pending_writes();
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error> {
        self.writes.set_mode(mode)
    }

    // No `as_slice`: withholding the whole-file slice is what this image is for.
}
