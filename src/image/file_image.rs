use hdf5_pure_core::__private::FileRange;

use crate::error::{Error, FormatError};
use crate::source::Source;

use super::buffer::WriteBuffering;
use super::zeros;

/// The file bytes a mutating session works on.
///
/// Implementors keep the image and the file on disk consistent, and are free to
/// choose the order in which they update them; see [`MirrorImage`](super::MirrorImage) for why the
/// mirror writes to disk first.
pub(crate) trait FileImage: Source + Send + Sync {
    /// Reads file bytes directly through the disk handle.
    ///
    /// Pending writes remain buffered.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if seeking or reading fails, or a bounds error if the
    /// range exceeds the recorded physical length or cannot be represented.
    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError>;

    /// Reads the complete file through the retained disk handle.
    ///
    /// Reads the length from the handle, including partial writes after an I/O failure.
    /// Pending writes remain buffered, and the session lock remains held.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading the length or bytes fails, or [`Error::Format`] if the
    /// length exceeds [`usize::MAX`].
    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, Error>;

    /// Append `bytes` at end-of-file, returning the absolute address they were
    /// written at — which is the pre-call [`Source::len`]. Extends `len` by
    /// exactly `bytes.len()`; see the module docs for why callers rely on that.
    ///
    /// An implementation that caches reads must invalidate any entry covering
    /// the appended range: a preceding [`truncate`](Self::truncate) can make an
    /// address readable, then cached, then appended over. An implementation that
    /// also refuses reads past end-of-file satisfies this through its `truncate`
    /// alone, since nothing above the original end could have been cached; the
    /// obligation is stated here because it belongs to the contract rather than
    /// to that policy.
    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error>;

    /// Overwrite `[offset, offset + bytes.len())` in place. The range must
    /// already exist; the engine computes it from its own allocation, so a
    /// range past end-of-file is a bug rather than a bad file, and
    /// implementations may assert it.
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error>;

    /// Appends or overwrites zeros using a bounded scratch buffer.
    ///
    /// A nonempty range must start at the current [`Source::len`] or lie wholly within the
    /// image. An empty range is a no-op at any address. Implementations invalidate cached
    /// reads before changing their bytes and extend the logical image after each accepted
    /// append batch. On error, completed batches remain part of the image, and the failing
    /// write may have changed a prefix on disk.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if a nonempty range exceeds the current
    /// length without starting there. Returns [`Error::Io`] if writing fails, or
    /// [`Error::Format`] if a mirror cannot represent the range or reading or representing
    /// a clean gap between pending writes fails.
    ///
    /// # Performance
    ///
    /// Zero scratch is at most 64 KiB. Pending writes, flush buffers, clean-gap reads, and
    /// mirror storage require separate memory. Native images drain pending writes once before
    /// issuing a request at least as large as the byte budget directly. Unbuffered and bypassed
    /// fills may issue one physical write per batch. Smaller buffered requests use the ordinary
    /// adjacent-write coalescing policy.
    fn fill_zeros(&mut self, range: FileRange) -> Result<(), Error> {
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

    /// Shrink the image to `len` bytes, physically shortening the file. `len`
    /// must not exceed the current [`Source::len`]: this cannot grow an image,
    /// and implementations may assert that rather than define a growth
    /// semantics no caller wants.
    ///
    /// The same cache-invalidation obligation as [`append`](Self::append)
    /// applies to the discarded range.
    fn truncate(&mut self, len: u64) -> Result<(), Error>;

    /// Issues buffered writes and forces file content to durable storage.
    ///
    /// File-length changes require [`sync_all`](Self::sync_all). Callers using
    /// [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose) use [`flush`](Self::flush) for append
    /// ordering without requesting durability.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if writing or synchronizing content fails, or [`Error::Format`] if
    /// reading or representing a clean gap between pending ranges fails.
    fn sync_data(&mut self) -> Result<(), Error>;

    /// Issues buffered writes and forces file content and metadata to durable storage.
    ///
    /// Allocation publication uses this after changing the file's recorded EOF under
    /// [`SyncPolicy::Always`](crate::SyncPolicy::Always).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if writing or synchronizing content or metadata fails, or
    /// [`Error::Format`] if reading or representing a clean gap between pending ranges fails.
    fn sync_all(&mut self) -> Result<(), Error>;

    /// Drains operation buffering at a general editor ordering point.
    ///
    /// [`WriteBuffering::Session`] retains its dirty bytes. Append allocation and reference
    /// publication use [`flush`](Self::flush) to drain every buffering mode.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if issuing operation-buffered writes fails, or [`Error::Format`] if
    /// reading or representing a clean gap between pending ranges fails.
    fn ordering_barrier(&mut self) -> Result<(), Error>;

    /// Issues every pending write without requesting durability.
    ///
    /// Every buffering mode is drained, including [`WriteBuffering::Session`]. Successful
    /// completion orders the pending writes before any subsequently issued reference.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if issuing pending writes fails, or [`Error::Format`] if reading
    /// or representing a clean gap between pending ranges fails.
    fn flush(&mut self) -> Result<(), Error>;

    /// Discards queued writes without issuing them.
    ///
    /// Already issued bytes and the logical image length remain unchanged. The caller establishes
    /// whether allocator rollback or rejection of further session writes is required.
    fn discard_pending_writes(&mut self);

    /// Adopt `mode` for every write from here on, flushing anything already
    /// buffered that the new mode would not have held.
    ///
    /// Deliberately not defaulted: an image that silently ignored this would be a
    /// SWMR writer coalescing the ordered writes its readers depend on, and the
    /// only sound default — do nothing — is exactly that bug.
    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error>;

    /// The whole image as one slice, for parsers that walk bytes directly.
    ///
    /// `Some` only for a backing that already holds the file in memory. A
    /// caller must always have a [`Source`] path for the `None` case; this is a
    /// fast path, not a capability check.
    ///
    /// Buffering does not withdraw it: an image that lends its buffer out keeps
    /// that buffer current as it writes, and defers only the *disk* write.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }
}
