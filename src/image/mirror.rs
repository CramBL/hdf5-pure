//! Whole-file mirrored [`FileImage`] over a [`ByteStore`].

use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, FileRange, MetadataBytesExt};
use hdf5_pure_core::{FormatError, MetadataBytes, PhysicalAddress, Source};

use crate::source::BytesSource;

use super::buffer::{BufferedWrites, WriteBuffering};
use super::file_image::FileImage;
use super::store::{ByteStore, ImageError};
use super::zeros;

/// A whole-file in-memory mirror plus the backing store it mirrors, kept
/// byte-for-byte in sync.
///
/// This is the backing
/// [`File::open_rw`](crate::File::open_rw) falls back to for a file the bounded
/// engine cannot edit, and the one
/// [`MemoryStrategy::Mirrored`](crate::MemoryStrategy) always takes: reads access
/// the in-memory slice without reading from the backing store, at the cost of holding
/// the entire file resident.
///
/// Every mutation reaches the store *before* updating the mirror, so a failed
/// write can leave the mirror behind the store but never ahead of it. That
/// direction is the safe one: the session re-reads its own mirror to plan
/// later edits, and planning against bytes that are not yet stored would
/// commit a structure pointing at content that does not exist.
///
/// "Reaches the store" is [`BufferedWrites`]'s business, not this type's, so
/// under a buffering mode the mirror does run ahead of the *store* between
/// flushes. The ordering above is preserved where it matters: the mirror is
/// updated after the write is accepted, so a rejected write never enters it,
/// and the reads that plan the next edit come from the mirror, which is current
/// by construction.
pub(crate) struct MirrorImage<S: ByteStore> {
    writes: BufferedWrites<S>,
    data: Vec<u8>,
}

impl<S: ByteStore> MirrorImage<S> {
    /// Wraps a backing `store` and the `data` already read from it.
    ///
    /// The caller is responsible for ensuring that `data` matches the store contents.
    pub(crate) fn new(store: S, data: Vec<u8>) -> Self {
        let stored_len = data.len() as u64;
        Self {
            writes: BufferedWrites::new(store, stored_len),
            data,
        }
    }
}

impl<S: ByteStore> Source for MirrorImage<S> {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        BytesSource::new(&self.data[..]).read_at(offset, buf)
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(PhysicalAddress::new(offset), len as u64)?;
        MetadataBytes::borrowed(range, range.slice(&self.data)?)
    }
}

impl<S: ByteStore> FileImage for MirrorImage<S> {
    type Error = S::Error;

    #[cfg(test)]
    fn disk_bytes(&self) -> Result<Vec<u8>, ImageError<S::Error>> {
        self.writes.disk_bytes()
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.writes.read_stored_at(offset, bytes)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, ImageError<S::Error>> {
        let addr = self.data.len() as u64;
        self.writes.write_at(addr, bytes)?;
        self.data.extend_from_slice(bytes);
        Ok(addr)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), ImageError<S::Error>> {
        debug_assert!(
            offset.saturating_add(bytes.len() as u64) <= self.len(),
            "write_at past end-of-file: {offset}+{} > {}",
            bytes.len(),
            self.len()
        );
        // Convert before touching the store so a failure leaves both sides
        // untouched and never leaves the mirror behind the store.
        let offset_usize = ByteLength::new(offset).to_usize()?;
        self.writes.write_at(offset, bytes)?;
        self.data[offset_usize..offset_usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn fill_zeros(&mut self, range: FileRange) -> Result<(), ImageError<S::Error>> {
        let append = zeros::appends(range, self.len())?;
        if range.length() != 0 {
            ByteLength::new(range.end().get()).to_usize()?;
        }
        let bypass = self.writes.begin_zero_range(range.length())?;
        zeros::emit(range, |offset, bytes| {
            self.writes.write_zero_chunk(offset, bytes, bypass)?;
            if append {
                self.data.extend_from_slice(bytes);
            } else {
                let start = ByteLength::new(offset).to_usize()?;
                self.data[start..start + bytes.len()].copy_from_slice(bytes);
            }
            Ok(())
        })
    }

    fn truncate(&mut self, len: u64) -> Result<(), ImageError<S::Error>> {
        debug_assert!(
            len <= self.len(),
            "truncate would grow the image: {len} > {}",
            self.len()
        );
        // `set_len` grows a store where `Vec::truncate` no-ops, and a failed
        // conversion after `set_len` would leave the mirror longer than the
        // store. Convert first so neither side moves unless both can.
        let len_usize = ByteLength::new(len).to_usize()?;
        self.writes.set_len(len)?;
        self.data.truncate(len_usize);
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

    fn as_slice(&self) -> Option<&[u8]> {
        Some(&self.data)
    }
}
