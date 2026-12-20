//! The [`EditImage`] trait adapting [`FileImage`] to [`Error`].

#[cfg(test)]
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, Source};
use hdf5_pure_io::__private::{FileImage, StorageError, WriteBuffering};

use crate::error::Error;

/// Storage image for editing sessions whose mutating operations return [`Error`].
///
/// Mirrors [`FileImage`] while reporting backend and format failures through [`Error`].
/// Every [`FileImage`] whose [`StorageError`] converts into [`Error`] implements this trait,
/// so [`WriteEngine`](crate::edit::WriteEngine) stores any compatible image behind
/// `Box<dyn EditImage + Send>`.
pub trait EditImage: Source {
    /// Reads file bytes directly through the backing store, leaving pending writes buffered.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if reading from the backing store fails, or a bounds error
    /// if the range exceeds the recorded physical length or cannot be represented.
    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError>;

    /// Reads the complete file through the retained backing store, leaving pending writes
    /// buffered.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the length exceeds [`usize::MAX`], or the backend error if
    /// reading the length or bytes fails.
    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, Error>;

    /// Appends `bytes` at end-of-file and returns the pre-call [`Source::len`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if extending the length overflows `u64`, a merged pending run
    /// exceeds [`usize::MAX`], or reading or representing a clean gap fails. Returns the backend
    /// error if writing fails.
    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error>;

    /// Overwrites `[offset, offset + bytes.len())` in place within [`Source::len`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the range overflows `u64`, exceeds [`Source::len`], or cannot
    /// be represented, or if reading or representing a clean gap fails. Returns the backend error
    /// if writing fails.
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error>;

    /// Appends or overwrites zeros across `range` using a bounded scratch buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if a nonempty range exceeds [`Source::len`] without starting
    /// there, or if reading or representing a clean gap fails. Returns the backend error if
    /// writing fails.
    fn fill_zeros(&mut self, range: FileRange) -> Result<(), Error>;

    /// Shrinks the image to `len` bytes and resizes the backing store.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `len` exceeds [`Source::len`], or if `len` or a clean gap
    /// between surviving pending writes cannot be represented or read. Returns the backend error
    /// if resizing or flushing surviving writes fails.
    fn truncate(&mut self, len: u64) -> Result<(), Error>;

    /// Issues buffered writes and synchronizes store data to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading or representing a clean gap between pending ranges
    /// fails. Returns the backend error if writing or synchronizing content fails.
    fn sync_data(&mut self) -> Result<(), Error>;

    /// Issues buffered writes and synchronizes store data and metadata to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading or representing a clean gap between pending ranges
    /// fails. Returns the backend error if writing or synchronizing content or metadata fails.
    fn sync_all(&mut self) -> Result<(), Error>;

    /// Drains operation buffering at a general editor ordering point.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading or representing a clean gap between pending ranges
    /// fails. Returns the backend error if issuing operation-buffered writes fails.
    fn ordering_barrier(&mut self) -> Result<(), Error>;

    /// Issues every pending write without requesting durability.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading or representing a clean gap between pending ranges
    /// fails. Returns the backend error if issuing pending writes fails.
    fn flush(&mut self) -> Result<(), Error>;

    /// Discards queued writes without issuing them.
    fn discard_pending_writes(&mut self);

    /// Discards queued writes without issuing them under [`WriteBuffering::Operation`].
    fn discard_operation_writes(&mut self);

    /// Switches to `mode` for subsequent writes, flushing any buffered writes first.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if reading or representing a clean gap between pending ranges
    /// fails. Returns the backend error if flushing pending writes fails.
    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error>;
}

impl<I> EditImage for I
where
    I: FileImage + ?Sized,
    Error: From<StorageError<I::Error>>,
{
    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        FileImage::read_disk_at(self, offset, bytes)
    }

    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        FileImage::disk_bytes(self).map_err(Error::from)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        FileImage::append(self, bytes).map_err(Error::from)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        FileImage::write_at(self, offset, bytes).map_err(Error::from)
    }

    fn fill_zeros(&mut self, range: FileRange) -> Result<(), Error> {
        FileImage::fill_zeros(self, range).map_err(Error::from)
    }

    fn truncate(&mut self, len: u64) -> Result<(), Error> {
        FileImage::truncate(self, len).map_err(Error::from)
    }

    fn sync_data(&mut self) -> Result<(), Error> {
        FileImage::sync_data(self).map_err(Error::from)
    }

    fn sync_all(&mut self) -> Result<(), Error> {
        FileImage::sync_all(self).map_err(Error::from)
    }

    fn ordering_barrier(&mut self) -> Result<(), Error> {
        FileImage::ordering_barrier(self).map_err(Error::from)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FileImage::flush(self).map_err(Error::from)
    }

    fn discard_pending_writes(&mut self) {
        FileImage::discard_pending_writes(self);
    }

    fn discard_operation_writes(&mut self) {
        FileImage::discard_operation_writes(self);
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error> {
        FileImage::set_write_buffering(self, mode).map_err(Error::from)
    }
}
