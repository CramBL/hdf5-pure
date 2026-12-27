use alloc::sync::Arc;
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
use core::cell::RefCell;
use core::ops::Deref;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "std")]
use std::sync::{Mutex, PoisonError};

use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _, ReadAt};
use hdf5_pure_core::{FormatError, MetadataBytes, MetadataCacheStats, PhysicalAddress, Source};

use crate::FailRule;
use crate::read_at::ReadRejection;

/// Wraps an in-memory byte buffer as a [`Source`] with owned metadata reads.
#[derive(Clone, Copy, Debug)]
pub struct MemorySource<T> {
    inner: T,
}

impl<T> MemorySource<T> {
    pub fn new(inner: T) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &T {
        &self.inner
    }
}

impl<T: AsRef<[u8]>> Source for MemorySource<T> {
    fn len(&self) -> u64 {
        self.inner.as_ref().len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        ReadAt::read_into(self.inner.as_ref(), PhysicalAddress::new(offset), buf)
    }
}

/// Wraps a [`Source`] in an [`Arc`] so clones share its state and dereference to it.
#[derive(Debug)]
pub struct SharedSource<S: ?Sized>(Arc<S>);

impl<S> SharedSource<S> {
    pub fn new(inner: S) -> Self {
        Self(Arc::new(inner))
    }
}

impl<S: ?Sized> SharedSource<S> {
    pub fn inner(&self) -> &S {
        &self.0
    }
}

impl<S: Source + ?Sized> Source for SharedSource<S> {
    fn len(&self) -> u64 {
        self.inner().len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner().read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner().read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner().read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner().metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner().read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner().metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner().reset_metadata_cache_stats();
    }
}

impl<S: ?Sized> Deref for SharedSource<S> {
    type Target = S;

    fn deref(&self) -> &S {
        self.inner()
    }
}

impl<S: ?Sized> Clone for SharedSource<S> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// Counts reads and requested bytes forwarded to an inner [`Source`].
#[derive(Debug)]
pub struct CountingSource<S> {
    inner: S,
    reads: AtomicUsize,
    bytes: AtomicUsize,
}

impl<S> CountingSource<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            reads: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
        }
    }

    pub fn read_count(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    pub fn bytes_read(&self) -> usize {
        self.bytes.load(Ordering::Relaxed)
    }

    pub fn reset(&self) {
        self.reads.store(0, Ordering::Relaxed);
        self.bytes.store(0, Ordering::Relaxed);
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn record_read(&self, len: usize) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len, Ordering::Relaxed);
    }
}

impl<S: Source> Source for CountingSource<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.record_read(buf.len());
        self.inner.read_at(offset, buf)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.record_read(len);
        self.inner.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.record_read(len);
        self.inner.read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

/// Records `(offset, len)` pairs for reads forwarded to an inner [`Source`], synchronizing the log
/// under `std`.
#[derive(Debug)]
pub struct RecordingSource<S> {
    inner: S,
    #[cfg(feature = "std")]
    reads: Mutex<Vec<(u64, usize)>>,
    #[cfg(not(feature = "std"))]
    reads: RefCell<Vec<(u64, usize)>>,
}

impl<S> RecordingSource<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            #[cfg(feature = "std")]
            reads: Mutex::new(Vec::new()),
            #[cfg(not(feature = "std"))]
            reads: RefCell::new(Vec::new()),
        }
    }

    pub fn into_reads(self) -> Vec<(u64, usize)> {
        #[cfg(feature = "std")]
        return self
            .reads
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(not(feature = "std"))]
        self.reads.into_inner()
    }

    pub fn read_count(&self) -> usize {
        self.with_read_log(|reads| reads.len())
    }

    pub fn reads(&self) -> Vec<(u64, usize)> {
        self.with_read_log(|reads| reads.clone())
    }

    pub fn clear(&self) {
        self.with_read_log(Vec::clear);
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn record_read(&self, offset: u64, len: usize) {
        self.with_read_log(|reads| reads.push((offset, len)));
    }

    fn with_read_log<R>(&self, read_log: impl FnOnce(&mut Vec<(u64, usize)>) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let mut guard = self.reads.lock().unwrap_or_else(PoisonError::into_inner);
            read_log(&mut guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let mut guard = self.reads.borrow_mut();
            read_log(&mut guard)
        }
    }
}

impl<S: Source> Source for RecordingSource<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.record_read(offset, buf.len());
        self.inner.read_at(offset, buf)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.record_read(offset, len);
        self.inner.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.record_read(offset, len);
        self.inner.read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

/// Overrides [`Source::metadata_origin`] and shifts [`Source::read_metadata`] ranges by that
/// origin.
#[derive(Debug)]
pub struct OriginSource<S> {
    inner: S,
    origin: Result<u64, FormatError>,
}

impl<S> OriginSource<S> {
    pub fn new(inner: S, origin: Result<u64, FormatError>) -> Self {
        Self { inner, origin }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: Source> Source for OriginSource<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.origin.clone()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(
            PhysicalAddress::new(self.metadata_origin()?).checked_add(offset)?,
            len as u64,
        )?;
        self.inner.read_metadata(offset, len)?.with_range(range)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

/// Rejects [`Source`] reads matching a [`FailRule`] while armed, starting armed by default.
#[derive(Debug)]
pub struct FailingSource<S> {
    inner: S,
    rule: FailRule,
    rejection: ReadRejection,
    armed: AtomicBool,
    attempts: AtomicUsize,
}

impl<S> FailingSource<S> {
    pub fn new(inner: S, rule: FailRule, error: FormatError) -> Self {
        Self {
            inner,
            rule,
            rejection: ReadRejection::Error(error),
            armed: AtomicBool::new(true),
            attempts: AtomicUsize::new(0),
        }
    }

    pub fn with_source_error(inner: S, rule: FailRule, error_message: &'static str) -> Self {
        Self {
            inner,
            rule,
            rejection: ReadRejection::SourceMessage(error_message),
            armed: AtomicBool::new(true),
            attempts: AtomicUsize::new(0),
        }
    }

    /// Arms or disarms failure injection, leaving [`FailRule::After`] counts unchanged while
    /// disarmed.
    pub fn set_failing(&self, failing: bool) {
        self.armed.store(failing, Ordering::Relaxed);
    }

    pub fn is_failing(&self) -> bool {
        self.armed.load(Ordering::Relaxed)
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn require_read(&self, offset: u64, len: usize) -> Result<(), FormatError> {
        if self.is_failing() {
            let mut attempt = self.attempts.load(Ordering::Relaxed);
            loop {
                match self.attempts.compare_exchange_weak(
                    attempt,
                    attempt.saturating_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(current) => attempt = current,
                }
            }
            if self.rule.matches(attempt, offset, len) {
                return Err(self.rejection.build_error());
            }
        }
        Ok(())
    }
}

impl<S: Source> Source for FailingSource<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.require_read(offset, buf.len())?;
        self.inner.read_at(offset, buf)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.require_read(offset, len)?;
        self.inner.read_metadata_at(offset, len)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.require_read(offset, len)?;
        self.inner.read_metadata(offset, len)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;
