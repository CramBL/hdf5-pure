//! Test wrappers around [`EditImage`] and [`FileImage`] for read counting and fault injection.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, PhysicalAddress, Source};

use crate::error::Error;

use super::{BufferedStorage, EditImage, FileImage, StorageBackend, StorageError, WriteBuffering};

type ReadFault = dyn Fn(FileRange) -> Result<(), FormatError> + Send + Sync;

/// Counts requested read bytes and synchronization calls through a wrapped image.
///
/// The reader uses the default [`Source`] metadata methods, which call [`Source::read_at`].
/// Tests disable the inner image's metadata cache. Direct store reads through
/// [`EditImage::read_disk_at`] are excluded.
///
/// Both synchronization methods increment the same counter before calling the inner image,
/// including requests that return an error. Tests that distinguish synchronization kinds and
/// reported outcomes use [`test_util::disk_log`].
pub(crate) struct CountingImage {
    inner: Box<dyn EditImage + Send>,
    read_bytes: Arc<AtomicU64>,
    /// Optional counter for read attempts, including failures and empty reads.
    read_calls: Option<Arc<AtomicU64>>,
    /// Optional maximum requested read length, including failed requests.
    read_peak: Option<Arc<AtomicU64>>,
    syncs: Arc<AtomicU64>,
    /// Optional requested read ranges, recorded before the inner read.
    reads: Option<Arc<Mutex<Vec<FileRange>>>>,
    read_fault: Option<Box<ReadFault>>,
}

impl CountingImage {
    pub(crate) fn new(
        inner: Box<dyn EditImage + Send>,
        read_bytes: Arc<AtomicU64>,
        syncs: Arc<AtomicU64>,
    ) -> Self {
        Self {
            inner,
            read_bytes,
            read_calls: None,
            read_peak: None,
            syncs,
            reads: None,
            read_fault: None,
        }
    }

    /// Enables counting each call to [`Source::read_at`] before the inner read.
    pub(crate) fn with_read_calls(mut self, read_calls: Arc<AtomicU64>) -> Self {
        self.read_calls = Some(read_calls);
        self
    }

    /// Enables recording the largest [`Source::read_at`] request length in `peak`.
    ///
    /// Updates the maximum before the inner read, including failed requests.
    pub(crate) fn with_read_peak(mut self, peak: Arc<AtomicU64>) -> Self {
        self.read_peak = Some(peak);
        self
    }

    /// Enables recording representable [`Source::read_at`] request ranges in `reads`.
    ///
    /// Records ranges before the inner read, including failed and empty reads.
    pub(crate) fn with_read_ranges(mut self, reads: Arc<Mutex<Vec<FileRange>>>) -> Self {
        self.reads = Some(reads);
        self
    }

    /// Checks a requested range before reading through the wrapped image.
    pub(crate) fn with_read_fault(
        mut self,
        fault: impl Fn(FileRange) -> Result<(), FormatError> + Send + Sync + 'static,
    ) -> Self {
        self.read_fault = Some(Box::new(fault));
        self
    }

    fn count_sync(&self) {
        self.syncs.fetch_add(1, Ordering::Relaxed);
    }
}

impl Source for CountingImage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        if let Some(reads) = &self.reads {
            reads.lock().unwrap().push(FileRange::new(
                PhysicalAddress::new(offset),
                buf.len() as u64,
            )?);
        }
        if let Some(peak) = &self.read_peak {
            peak.fetch_max(buf.len() as u64, Ordering::Relaxed);
        }
        self.read_bytes
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        if let Some(read_calls) = &self.read_calls {
            read_calls.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(fault) = &self.read_fault {
            fault(FileRange::new(
                PhysicalAddress::new(offset),
                buf.len() as u64,
            )?)?;
        }
        self.inner.read_at(offset, buf)
    }
}

impl EditImage for CountingImage {
    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_disk_at(offset, bytes)
    }

    fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        self.inner.disk_bytes()
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.inner.append(bytes)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.inner.write_at(offset, bytes)
    }

    fn fill_zeros(&mut self, range: FileRange) -> Result<(), Error> {
        self.inner.fill_zeros(range)
    }

    fn truncate(&mut self, len: u64) -> Result<(), Error> {
        self.inner.truncate(len)
    }

    fn sync_data(&mut self) -> Result<(), Error> {
        self.count_sync();
        self.inner.sync_data()
    }

    fn sync_all(&mut self) -> Result<(), Error> {
        self.count_sync();
        self.inner.sync_all()
    }

    fn ordering_barrier(&mut self) -> Result<(), Error> {
        self.inner.ordering_barrier()
    }

    fn flush(&mut self) -> Result<(), Error> {
        self.inner.flush()
    }

    fn discard_pending_writes(&mut self) {
        self.inner.discard_pending_writes();
    }

    fn discard_operation_writes(&mut self) {
        self.inner.discard_operation_writes();
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), Error> {
        self.inner.set_write_buffering(mode)
    }
}

/// A [`BufferedStorage`] whose writes into one byte range fail the way a dying
/// device does: the first such write **alters the file and then reports an
/// error**, and every one after it is rejected outright, having changed nothing.
///
/// Both halves are needed to reach the single state that a rejected commit
/// cannot repair (issue #344). The first makes the commit's in-place overwrite
/// land while failing the commit. The second makes the undo that would put the
/// prior bytes back fail in turn, so the file keeps a value from a batch that
/// was rejected. A fake that merely rejected the write would leave the file intact
/// and prove nothing about that state, and one that applied the write without
/// reporting an error would not fail the commit at all.
///
/// Writes outside the range are ordinary writes, so a commit can be given one
/// overwrite that survives its rollback and one that does not.
pub(crate) struct TornWriteImage<S: StorageBackend<Error = io::Error>> {
    inner: BufferedStorage<S>,
    fails: core::ops::Range<u64>,
    struck: bool,
}

impl<S: StorageBackend<Error = io::Error>> TornWriteImage<S> {
    pub(crate) fn new(inner: BufferedStorage<S>, fails: core::ops::Range<u64>) -> Self {
        Self {
            inner,
            fails,
            struck: false,
        }
    }

    /// Whether `[offset, offset + len)` meets the failing range.
    fn hits(&self, offset: u64, len: usize) -> bool {
        offset < self.fails.end && self.fails.start < offset.saturating_add(len as u64)
    }

    fn failure() -> StorageError<io::Error> {
        StorageError::Backend(io::Error::other("simulated device write failure"))
    }
}

impl<S: StorageBackend<Error = io::Error>> Source for TornWriteImage<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }
}

impl<S: StorageBackend<Error = io::Error>> FileImage for TornWriteImage<S> {
    type Error = io::Error;

    fn disk_bytes(&self) -> Result<Vec<u8>, StorageError<io::Error>> {
        FileImage::disk_bytes(&self.inner)
    }

    fn read_disk_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        FileImage::read_disk_at(&self.inner, offset, bytes)
    }

    fn append(&mut self, bytes: &[u8]) -> Result<u64, StorageError<io::Error>> {
        FileImage::append(&mut self.inner, bytes)
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StorageError<io::Error>> {
        if !self.hits(offset, bytes.len()) {
            return FileImage::write_at(&mut self.inner, offset, bytes);
        }
        if self.struck {
            return Err(Self::failure());
        }
        self.struck = true;
        FileImage::write_at(&mut self.inner, offset, bytes)?;
        FileImage::flush(&mut self.inner)?;
        Err(Self::failure())
    }

    fn truncate(&mut self, len: u64) -> Result<(), StorageError<io::Error>> {
        FileImage::truncate(&mut self.inner, len)
    }

    fn sync_data(&mut self) -> Result<(), StorageError<io::Error>> {
        FileImage::sync_data(&mut self.inner)
    }

    fn sync_all(&mut self) -> Result<(), StorageError<io::Error>> {
        FileImage::sync_all(&mut self.inner)
    }

    fn ordering_barrier(&mut self) -> Result<(), StorageError<io::Error>> {
        FileImage::ordering_barrier(&mut self.inner)
    }

    fn flush(&mut self) -> Result<(), StorageError<io::Error>> {
        FileImage::flush(&mut self.inner)
    }

    fn discard_pending_writes(&mut self) {
        FileImage::discard_pending_writes(&mut self.inner);
    }

    fn discard_operation_writes(&mut self) {
        FileImage::discard_operation_writes(&mut self.inner);
    }

    fn set_write_buffering(&mut self, mode: WriteBuffering) -> Result<(), StorageError<io::Error>> {
        FileImage::set_write_buffering(&mut self.inner, mode)
    }
}
