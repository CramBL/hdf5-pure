//! The [`FileImage`] trait for reading and mutating an editing session's bytes.

#[cfg(test)]
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, Source};

use super::buffer::WriteBuffering;
use super::store::ImageError;
use super::zeros;

/// The file bytes a mutating session works on.
///
/// Implementations keep the image and the backing store consistent, and are free to
/// choose the order in which they update them. See [`MirrorImage`](super::MirrorImage) for why
/// the mirror writes to the store first.
pub(crate) trait FileImage: Source {
    /// The storage error type wrapped by [`ImageError::Storage`].
    type Error;

    /// Reads file bytes directly through the backing store.
    ///
    /// Pending writes remain buffered.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if reading from the backing store fails, or a bounds error
    /// if the range exceeds the recorded physical length or cannot be represented.
    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError>;

    /// Reads the complete file through the retained backing store.
    ///
    /// Reads the length from the store, including partial writes after a storage failure.
    /// Pending writes remain buffered, and any session lock remains held.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if reading the length or bytes fails, or
    /// [`ImageError::Format`] if the length exceeds [`usize::MAX`].
    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, ImageError<Self::Error>>;

    /// Appends `bytes` at end-of-file and returns the pre-call [`Source::len`].
    ///
    /// Extends [`Source::len`] by `bytes.len()`. See [`crate::image`] for why callers rely on
    /// exact extension.
    ///
    /// An implementation that caches reads must invalidate any entry covering the appended range.
    /// A preceding [`truncate`](Self::truncate) can make an address readable, then cached, then
    /// appended over. An implementation that also rejects reads past end-of-file satisfies this
    /// through its `truncate` alone, since nothing above the original end could have been cached.
    /// The obligation is stated here because it belongs to the contract and not to that policy.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if writing fails, or [`ImageError::Format`] if reading or
    /// representing a clean gap between pending writes fails.
    fn append(&mut self, bytes: &[u8]) -> Result<u64, ImageError<Self::Error>>;

    /// Overwrites `[offset, offset + bytes.len())` in place.
    ///
    /// The range must already exist. The engine computes it from its own allocation, so a range
    /// past end-of-file is a caller bug, and implementations may assert it.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if writing fails, or [`ImageError::Format`] if the range
    /// overflows, exceeds [`Source::len`], cannot be represented, or a clean-gap read fails.
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), ImageError<Self::Error>>;

    /// Appends or overwrites zeros using a bounded scratch buffer.
    ///
    /// A nonempty range must start at the current [`Source::len`] or lie wholly within the
    /// image. An empty range is a no-op at any address. Implementations invalidate cached
    /// reads before changing their bytes and extend the logical image after each accepted
    /// append batch. On error, completed batches remain part of the image, and the failing
    /// write may have changed a prefix in the backing store.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Format`] wrapping [`FormatError::UnexpectedSourceEof`] if a nonempty
    /// range exceeds the current length without starting there. Returns [`ImageError::Format`] if
    /// a mirror cannot represent the range or if reading or representing a clean gap between
    /// pending writes fails. Returns [`ImageError::Storage`] if writing fails.
    ///
    /// # Performance
    ///
    /// Zero scratch is at most 64 KiB. Pending writes, flush buffers, clean-gap reads, and
    /// mirror storage require separate memory. Images backed by
    /// [`BufferedWrites`](super::buffer::BufferedWrites) drain pending writes once before
    /// issuing a request at least as large as the byte budget directly. Unbuffered and bypassed
    /// fills may issue one store write per batch. Smaller buffered requests use the ordinary
    /// adjacent-write coalescing policy.
    fn fill_zeros(&mut self, range: FileRange) -> Result<(), ImageError<Self::Error>> {
        let append = zeros::appends(range, self.len())?;
        zeros::emit(range, |offset, bytes| {
            if append {
                self.append(bytes)?;
                Ok(())
            } else {
                self.write_at(offset, bytes)
            }
        })
    }

    /// Shrinks the image to `len` bytes and resizes the backing store.
    ///
    /// `len` must not exceed the current [`Source::len`]. This operation cannot grow an image,
    /// and implementations may assert that precondition. The same cache-invalidation obligation
    /// as [`append`](Self::append) applies to the discarded range.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if resizing or flushing surviving writes fails, or
    /// [`ImageError::Format`] if `len` cannot be represented or reading a clean gap fails.
    fn truncate(&mut self, len: u64) -> Result<(), ImageError<Self::Error>>;

    /// Issues buffered writes and synchronizes store data to durable storage.
    ///
    /// File-length changes require [`sync_all`](Self::sync_all). Callers using
    /// [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose) use [`flush`](Self::flush) for append
    /// ordering without requesting durability.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if writing or synchronizing content fails, or
    /// [`ImageError::Format`] if reading or representing a clean gap between pending ranges fails.
    fn sync_data(&mut self) -> Result<(), ImageError<Self::Error>>;

    /// Issues buffered writes and synchronizes store data and metadata to durable storage.
    ///
    /// Allocation publication uses this after changing the file's recorded EOF under
    /// [`SyncPolicy::Always`](crate::SyncPolicy::Always).
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if writing or synchronizing content or metadata fails, or
    /// [`ImageError::Format`] if reading or representing a clean gap between pending ranges fails.
    fn sync_all(&mut self) -> Result<(), ImageError<Self::Error>>;

    /// Drains operation buffering at a general editor ordering point.
    ///
    /// [`WriteBuffering::Session`] retains its dirty bytes. Append allocation and reference
    /// publication use [`flush`](Self::flush) to drain every buffering mode.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if issuing operation-buffered writes fails, or
    /// [`ImageError::Format`] if reading or representing a clean gap between pending ranges fails.
    fn ordering_barrier(&mut self) -> Result<(), ImageError<Self::Error>>;

    /// Issues every pending write without requesting durability.
    ///
    /// Every buffering mode is drained, including [`WriteBuffering::Session`]. Successful
    /// completion orders the pending writes before any subsequently issued reference.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if issuing pending writes fails, or [`ImageError::Format`]
    /// if reading or representing a clean gap between pending ranges fails.
    fn flush(&mut self) -> Result<(), ImageError<Self::Error>>;

    /// Discards queued writes without issuing them.
    ///
    /// Already issued bytes and the logical image length remain unchanged. The caller establishes
    /// whether allocator rollback or rejection of further session writes is required.
    fn discard_pending_writes(&mut self);

    /// Switches to `mode` for subsequent writes, flushing any buffered writes first.
    ///
    /// Deliberately not defaulted: an image that silently ignored this would be a SWMR writer
    /// coalescing the ordered writes its readers depend on.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Storage`] if flushing pending writes fails, or [`ImageError::Format`]
    /// if reading or representing a clean gap between pending ranges fails.
    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), ImageError<Self::Error>>;

    /// Returns the whole image as one slice when the backing holds the file in memory.
    ///
    /// Returns `Some` only for a backing that already holds the file in memory. A caller must
    /// always have a [`Source`] path for the `None` case. This is a fast path, not a capability
    /// check.
    ///
    /// Buffering does not withdraw this slice: an image that lends its buffer out keeps that
    /// buffer current as it writes, and defers only writes to the backing store.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }
}
