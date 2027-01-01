use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _, ReadAt};
use hdf5_pure_core::{Address, FormatError, MetadataBytes, PhysicalAddress};

use crate::FailRule;

#[derive(Clone, Copy, Debug)]
pub struct NonResidentBytes<T> {
    inner: T,
    owned_metadata: bool,
}

impl<T> NonResidentBytes<T> {
    pub fn new(inner: T) -> Self {
        Self {
            inner,
            owned_metadata: false,
        }
    }

    #[must_use]
    pub fn with_owned_metadata(mut self) -> Self {
        self.owned_metadata = true;
        self
    }

    pub fn inner(&self) -> &T {
        &self.inner
    }
}

impl<A: Address, T: AsRef<[u8]>> ReadAt<A> for NonResidentBytes<T> {
    fn len(&self) -> u64 {
        self.inner.as_ref().len() as u64
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner
            .as_ref()
            .read_into(PhysicalAddress::new(address.get()), buf)
    }

    fn read_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner
            .as_ref()
            .read_bytes(PhysicalAddress::new(address.get()), len)
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        if self.owned_metadata {
            let range = FileRange::new(PhysicalAddress::new(address.get()), len as u64)?;
            return MetadataBytes::owned(range, self.read_metadata_bytes(address, len)?);
        }
        self.inner
            .as_ref()
            .read_metadata(PhysicalAddress::new(address.get()), len)
    }
}

#[derive(Debug)]
pub struct CountingReadAt<R> {
    inner: R,
    read_count: Cell<usize>,
    bytes_read: Cell<usize>,
    max_read_bytes: Cell<usize>,
}

impl<R> CountingReadAt<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            read_count: Cell::new(0),
            bytes_read: Cell::new(0),
            max_read_bytes: Cell::new(0),
        }
    }

    pub fn reset(&self) {
        self.read_count.set(0);
        self.bytes_read.set(0);
        self.max_read_bytes.set(0);
    }

    pub fn read_count(&self) -> usize {
        self.read_count.get()
    }

    pub fn bytes_read(&self) -> usize {
        self.bytes_read.get()
    }

    pub fn max_read_bytes(&self) -> usize {
        self.max_read_bytes.get()
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }

    fn count_read(&self, len: usize) {
        self.read_count.set(self.read_count.get().saturating_add(1));
        self.bytes_read
            .set(self.bytes_read.get().saturating_add(len));
        self.max_read_bytes.set(self.max_read_bytes.get().max(len));
    }
}

impl<A: Address, R: ReadAt<A>> ReadAt<A> for CountingReadAt<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        self.count_read(buf.len());
        self.inner.read_into(address, buf)
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.count_read(len);
        self.inner.read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.count_read(len);
        self.inner.read_metadata(address, len)
    }
}

#[derive(Debug)]
pub struct ObservedReadAt<R> {
    inner: R,
    reads: RefCell<Vec<(u64, usize)>>,
    payload_error_message: Option<&'static str>,
    metadata_bytes_error_message: Option<&'static str>,
}

impl<R> ObservedReadAt<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            reads: RefCell::new(Vec::new()),
            payload_error_message: None,
            metadata_bytes_error_message: None,
        }
    }

    #[must_use]
    pub fn reject_read_into(mut self, error_message: &'static str) -> Self {
        self.payload_error_message = Some(error_message);
        self
    }

    #[must_use]
    pub fn reject_metadata_bytes(mut self, error_message: &'static str) -> Self {
        self.metadata_bytes_error_message = Some(error_message);
        self
    }

    pub fn into_reads(self) -> Vec<(u64, usize)> {
        self.reads.into_inner()
    }

    pub fn read_count(&self) -> usize {
        self.reads.borrow().len()
    }

    pub fn reads(&self) -> Vec<(u64, usize)> {
        self.reads.borrow().clone()
    }

    pub fn reads_at(&self, offset: u64) -> usize {
        self.reads
            .borrow()
            .iter()
            .filter(|&&(start, _)| start == offset)
            .count()
    }

    pub fn clear(&self) {
        self.reads.borrow_mut().clear();
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }
}

impl<A: Address, R: ReadAt<A>> ReadAt<A> for ObservedReadAt<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        self.reads.borrow_mut().push((address.get(), buf.len()));
        if let Some(error_message) = self.payload_error_message {
            return Err(FormatError::Source(error_message.into()));
        }
        self.inner.read_into(address, buf)
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.reads.borrow_mut().push((address.get(), len));
        if let Some(error_message) = self.metadata_bytes_error_message {
            return Err(FormatError::Source(error_message.into()));
        }
        self.inner.read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.reads.borrow_mut().push((address.get(), len));
        self.inner.read_metadata(address, len)
    }
}

#[derive(Debug)]
pub struct OriginReadAt<R> {
    inner: R,
    origin: Result<PhysicalAddress, FormatError>,
}

impl<R> OriginReadAt<R> {
    pub fn new(inner: R, origin: Result<PhysicalAddress, FormatError>) -> Self {
        Self { inner, origin }
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }
}

impl<A: Address, R: ReadAt<A>> ReadAt<A> for OriginReadAt<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)
    }

    fn read_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_bytes(address, len)
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.origin.clone()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(
            self.metadata_origin()?.checked_add(address.get())?,
            len as u64,
        )?;
        self.inner.read_metadata(address, len)?.with_range(range)
    }
}

#[derive(Clone, Debug)]
pub struct UnreachableReadAt {
    len: u64,
    rejection: ReadRejection,
}

impl UnreachableReadAt {
    pub fn new(len: u64, error: FormatError) -> Self {
        Self {
            len,
            rejection: ReadRejection::Error(error),
        }
    }

    pub fn with_internal_error(len: u64, error_message: &'static str) -> Self {
        Self {
            len,
            rejection: ReadRejection::InternalMessage(error_message),
        }
    }
}

impl<A: Address> ReadAt<A> for UnreachableReadAt {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_into(&self, _address: A, _buf: &mut [u8]) -> Result<(), FormatError> {
        Err(self.rejection.build_error())
    }

    fn read_bytes(&self, _address: A, _len: usize) -> Result<Vec<u8>, FormatError> {
        Err(self.rejection.build_error())
    }

    fn read_metadata_bytes(&self, _address: A, _len: usize) -> Result<Vec<u8>, FormatError> {
        Err(self.rejection.build_error())
    }

    fn read_metadata(&self, _address: A, _len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        Err(self.rejection.build_error())
    }
}

#[derive(Debug)]
pub struct FailingReadAt<R> {
    inner: R,
    rule: FailRule,
    rejection: ReadRejection,
    attempts: Cell<usize>,
    metadata_only: bool,
}

impl<R> FailingReadAt<R> {
    pub fn new(inner: R, rule: FailRule, error: FormatError) -> Self {
        Self {
            inner,
            rule,
            rejection: ReadRejection::Error(error),
            attempts: Cell::new(0),
            metadata_only: false,
        }
    }

    pub fn with_source_error(inner: R, rule: FailRule, error_message: &'static str) -> Self {
        Self {
            inner,
            rule,
            rejection: ReadRejection::SourceMessage(error_message),
            attempts: Cell::new(0),
            metadata_only: false,
        }
    }

    #[must_use]
    pub fn metadata_only(mut self) -> Self {
        self.metadata_only = true;
        self
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }

    fn require_read(&self, offset: u64, len: usize) -> Result<(), FormatError> {
        let attempt = self.attempts.get();
        self.attempts.set(attempt.saturating_add(1));
        if self.rule.matches(attempt, offset, len) {
            return Err(self.rejection.build_error());
        }
        Ok(())
    }
}

impl<A: Address, R: ReadAt<A>> ReadAt<A> for FailingReadAt<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        if !self.metadata_only {
            self.require_read(address.get(), buf.len())?;
        }
        self.inner.read_into(address, buf)
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        self.require_read(address.get(), len)?;
        self.inner.read_metadata_bytes(address, len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.require_read(address.get(), len)?;
        self.inner.read_metadata(address, len)
    }
}

#[derive(Debug)]
pub struct CorruptOnceReadAt<R> {
    inner: R,
    flip_offset: u64,
    flipped: Cell<bool>,
}

impl<R> CorruptOnceReadAt<R> {
    pub fn new(inner: R, flip_offset: u64) -> Self {
        Self {
            inner,
            flip_offset,
            flipped: Cell::new(false),
        }
    }

    pub fn flipped(&self) -> bool {
        self.flipped.get()
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }

    fn maybe_flip_index(&self, address: u64, len: usize) -> Option<usize> {
        if self.flipped.get() {
            return None;
        }
        let offset = self.flip_offset.checked_sub(address)?;
        let index = usize::try_from(offset).ok()?;
        if index < len {
            self.flipped.set(true);
            Some(index)
        } else {
            None
        }
    }
}

impl<A: Address, R: ReadAt<A>> ReadAt<A> for CorruptOnceReadAt<R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: A, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)?;
        if let Some(index) = self.maybe_flip_index(address.get(), buf.len())
            && let Some(byte) = buf.get_mut(index)
        {
            *byte ^= 0xff;
        }
        Ok(())
    }

    fn read_metadata_bytes(&self, address: A, len: usize) -> Result<Vec<u8>, FormatError> {
        let mut bytes = self.inner.read_metadata_bytes(address, len)?;
        if let Some(index) = self.maybe_flip_index(address.get(), bytes.len())
            && let Some(byte) = bytes.get_mut(index)
        {
            *byte ^= 0xff;
        }
        Ok(bytes)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, address: A, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = self.inner.read_metadata(address, len)?;
        if let Some(index) = self.maybe_flip_index(address.get(), bytes.len()) {
            let range = bytes.range();
            let mut corrupted = bytes.into_vec()?;
            if let Some(byte) = corrupted.get_mut(index) {
                *byte ^= 0xff;
            }
            return MetadataBytes::owned(range, corrupted);
        }
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ReadRejection {
    Error(FormatError),
    InternalMessage(&'static str),
    SourceMessage(&'static str),
}

impl ReadRejection {
    pub(crate) fn build_error(&self) -> FormatError {
        match self {
            Self::Error(error) => error.clone(),
            Self::InternalMessage(error_message) => FormatError::Internal((*error_message).into()),
            Self::SourceMessage(error_message) => FormatError::Source((*error_message).into()),
        }
    }
}

#[cfg(test)]
#[path = "read_at_tests.rs"]
mod tests;
