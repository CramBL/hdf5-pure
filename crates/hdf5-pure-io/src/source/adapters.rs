//! Adapters over [`Source`] for output validation, base-relative offsets, and [`ReadAt`].

use alloc::format;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{
    BaseAddressExt as _, FileRange, MetadataBytesExt as _, ReadAt, ResidentReadAt,
};
use hdf5_pure_core::{
    AddressRange, BaseAddress, FormatError, MetadataBytes, MetadataCacheStats, PhysicalAddress,
    RelativeAddress, Source,
};

/// Checks the byte count and physical range returned by a caller-supplied [`Source`].
///
/// Metadata parsers index returned bytes using the length passed to the read. A source that
/// returns a different extent or origin is rejected with [`FormatError::Source`] before parsing.
#[derive(Debug)]
pub struct ValidatedSource<S>(S);

impl<S> ValidatedSource<S> {
    /// Wraps a caller-supplied [`Source`] to check returned byte counts and metadata ranges.
    pub fn new(inner: S) -> Self {
        Self(inner)
    }

    /// Rejects a buffer whose length differs from the request.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Source`] if `bytes.len()` differs from `len`.
    fn check(offset: u64, len: usize, bytes: Vec<u8>) -> Result<Vec<u8>, FormatError> {
        require_metadata_length(offset, len, bytes.len())?;
        Ok(bytes)
    }
}

impl<S: Source> Source for ValidatedSource<S> {
    fn len(&self) -> u64 {
        self.0.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.0.read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Self::check(offset, len, self.0.read_exact_at(offset, len)?)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Self::check(offset, len, self.0.read_metadata_at(offset, len)?)
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.0.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        let bytes = self.0.read_metadata(offset, len)?;
        require_metadata_length(offset, len, bytes.len())?;
        let expected = metadata_range(self.metadata_origin()?, offset, len)?;
        if bytes.range() != expected {
            return Err(metadata_offset_mismatch(
                bytes.offset(),
                expected.start().get(),
            ));
        }
        Ok(bytes)
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.0.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.0.reset_metadata_cache_stats();
    }
}

/// A base-relative adapter for readers using the [`Source`] interface.
///
/// Read offsets are relative to `base` in the inner source. Metadata reads use its cache and
/// retain its physical metadata ranges. Payload reads use [`Source::read_exact_at`] on the inner
/// source after checking the base-relative extent.
#[derive(Debug)]
pub struct BaseOffsetSource<'a, S: Source + ?Sized> {
    /// The inner [`Source`] read from after adding [`base`](Self::base).
    pub inner: &'a S,
    /// The offset in [`inner`](Self::inner) added to each read offset.
    pub base: BaseAddress,
}

impl<S: Source + ?Sized> Source for BaseOffsetSource<'_, S> {
    fn len(&self) -> u64 {
        self.inner.len().saturating_sub(self.base.get())
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(
            self.base.resolve(RelativeAddress::new(offset))?.get(),
            buffer,
        )
    }

    fn read_exact_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        let range = AddressRange::new(RelativeAddress::new(offset), length as u64)?;
        if range.end().get() > self.len() {
            return Err(FormatError::UnexpectedSourceEof {
                expected: range.end().get(),
                available: self.len(),
            });
        }
        self.inner
            .read_exact_at(self.base.resolve(range.start())?.get(), length)
    }

    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_at(
            self.base.resolve(RelativeAddress::new(offset))?.get(),
            length,
        )
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(PhysicalAddress::new(self.inner.metadata_origin()?)
            .checked_add(self.base.get())?
            .get())
    }

    fn read_metadata(&self, offset: u64, length: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(
            self.base.resolve(RelativeAddress::new(offset))?.get(),
            length,
        )
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.inner.metadata_cache_stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.inner.reset_metadata_cache_stats();
    }
}

/// Adapts a borrowed [`Source`] to [`ReadAt`] and [`ResidentReadAt`].
///
/// Each method forwards to the matching [`Source`] method without exposing resident bytes.
#[derive(Debug)]
pub struct SourceReader<'a, S: Source + ?Sized> {
    inner: &'a S,
}

impl<'a, S: Source + ?Sized> SourceReader<'a, S> {
    /// Wraps a borrowed [`Source`] as a [`ReadAt`] reader.
    pub const fn new(inner: &'a S) -> Self {
        Self { inner }
    }
}

impl<S: Source + ?Sized> ReadAt<PhysicalAddress> for SourceReader<'_, S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(address.get(), buf)
    }

    fn read_bytes(&self, address: PhysicalAddress, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_exact_at(address.get(), len)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.inner.read_metadata_at(address.get(), len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        self.inner.metadata_origin().map(PhysicalAddress::new)
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address.get(), len)
    }
}

impl<'a, S: Source + ?Sized> ResidentReadAt<'a> for SourceReader<'a, S> {}

impl<S: Source + ?Sized> Clone for SourceReader<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Source + ?Sized> Copy for SourceReader<'_, S> {}

/// Builds a physical [`FileRange`] starting at `origin + offset` with length `len`.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if `origin + offset` or `origin + offset + len` exceeds
/// [`u64::MAX`].
pub(crate) fn metadata_range(
    origin: u64,
    offset: u64,
    len: usize,
) -> Result<FileRange, FormatError> {
    FileRange::new(
        PhysicalAddress::new(origin).checked_add(offset)?,
        len as u64,
    )
}

/// Rejects a metadata read whose byte count differs from `len`.
///
/// # Errors
///
/// Returns [`FormatError::Source`] if `actual` differs from `len`.
#[inline]
pub(crate) fn require_metadata_length(
    offset: u64,
    len: usize,
    actual: usize,
) -> Result<(), FormatError> {
    if actual != len {
        return Err(metadata_length_mismatch(offset, len, actual));
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn metadata_length_mismatch(offset: u64, len: usize, actual: usize) -> FormatError {
    FormatError::Source(format!(
        "the source returned {actual} bytes for a {len}-byte read at offset {offset}"
    ))
}

#[cold]
#[inline(never)]
fn metadata_offset_mismatch(actual: u64, expected: u64) -> FormatError {
    FormatError::Source(format!(
        "the source returned metadata at physical offset {actual} for a read at physical offset {expected}"
    ))
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;

    use hdf5_pure_core::__private::{FileRange, FileRegion, MetadataFrame, ReadAt};
    use hdf5_pure_core::{BaseAddress, FormatError, MetadataBytes, PhysicalAddress, Source};
    use rstest::rstest;

    use super::{BaseOffsetSource, ValidatedSource};
    use crate::source::BytesSource;

    #[test]
    fn framed_metadata_preserves_borrow_and_resolves_nested_origins_once() {
        let data = [1, 2, 3, 4, 5, 6];
        let source = BytesSource::new(data.as_slice());
        let first = BaseOffsetSource {
            inner: &source,
            base: BaseAddress::new(1),
        };
        let second = BaseOffsetSource {
            inner: &first,
            base: BaseAddress::new(2),
        };
        let bytes = second.read_metadata(1, 2).unwrap();
        assert_eq!(second.metadata_origin().unwrap(), 3);
        assert_eq!(bytes.offset(), 4);
        assert_eq!(bytes.as_ref(), &[5, 6]);
        assert_eq!(bytes.as_ptr(), data[4..].as_ptr());
        let legacy =
            FileRegion::new(FileRange::new(PhysicalAddress::new(1), 2).unwrap(), &bytes).unwrap();
        assert_eq!(legacy.range().start().get(), 1);
        assert_eq!(legacy.bytes(), &[5, 6]);

        let frame = MetadataFrame::new(PhysicalAddress::new(3), &data[3..]).unwrap();
        let framed = ReadAt::read_metadata(&frame, PhysicalAddress::new(1), 2).unwrap();
        assert_eq!(framed.offset(), bytes.offset());
        assert_eq!(framed.as_ptr(), bytes.as_ptr());
    }

    #[rstest]
    #[case::short(2, 0)]
    #[case::long(4, 0)]
    #[case::wrong_origin(3, 1)]
    fn validated_metadata_rejects_mismatched_lengths_and_origins(
        #[case] len: usize,
        #[case] origin: u64,
    ) {
        struct MismatchedMetadataSource {
            len: usize,
            origin: u64,
        }
        impl Source for MismatchedMetadataSource {
            fn len(&self) -> u64 {
                16
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), FormatError> {
                Err(FormatError::Source("unexpected payload read".into()))
            }
            fn read_metadata(
                &self,
                _offset: u64,
                _len: usize,
            ) -> Result<MetadataBytes<'_>, FormatError> {
                MetadataBytes::from_vec(self.origin, vec![0; self.len])
            }
        }
        let source = ValidatedSource::new(MismatchedMetadataSource { len, origin });
        let err = source.read_metadata(0, 3).unwrap_err();
        let expected = if len != 3 {
            format!("the source returned {len} bytes for a 3-byte read at offset 0")
        } else {
            "the source returned metadata at physical offset 1 for a read at physical offset 0"
                .into()
        };
        assert_eq!(err, FormatError::Source(expected));
    }
}
