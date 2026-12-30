//! Borrowed original backends paired with their [`ImageFormat`].

use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::FormatError;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_metadata::__private::ImageFormat;

use super::{BytesSource, MetadataCacheStats, OriginalSource, Source};

/// A borrowed original backend paired with the format and address map of its owning image.
///
/// Reader dispatch and the write engine construct this value from the backend they own.
/// Reads preserve the backend's metadata ownership, physical ranges, and cache behavior.
#[derive(Clone, Copy, Debug)]
pub struct OpenedSource<'a> {
    backing: Backing<'a>,
    format: ImageFormat,
}

impl<'a> OpenedSource<'a> {
    /// Pairs a borrowed image slice with `format` and exposes it through
    /// [`OriginalSource::resident_bytes`].
    pub const fn from_bytes(bytes: &'a [u8], format: ImageFormat) -> Self {
        Self {
            backing: Backing::Bytes(BytesSource(bytes)),
            format,
        }
    }

    /// Pairs a borrowed [`Source`] with `format`.
    ///
    /// [`OriginalSource::resident_bytes`] returns [`None`] on the resulting source.
    pub const fn from_source(source: &'a dyn Source, format: ImageFormat) -> Self {
        Self {
            backing: Backing::Source(source),
            format,
        }
    }

    fn source(&self) -> &dyn Source {
        match &self.backing {
            Backing::Bytes(bytes) => bytes,
            Backing::Source(source) => *source,
        }
    }
}

impl OriginalSource for OpenedSource<'_> {
    #[inline]
    fn format(&self) -> ImageFormat {
        self.format
    }

    #[inline]
    fn resident_bytes(&self) -> Option<&[u8]> {
        match self.backing {
            Backing::Bytes(bytes) => Some(bytes.0),
            Backing::Source(_) => None,
        }
    }
}

impl Source for OpenedSource<'_> {
    fn len(&self) -> u64 {
        self.source().len()
    }
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.source().read_at(offset, buffer)
    }
    fn read_exact_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.source().read_exact_at(offset, length)
    }
    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.source().read_metadata_at(offset, length)
    }
    fn read_metadata(&self, offset: u64, length: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.source().read_metadata(offset, length)
    }
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.source().metadata_origin()
    }
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.source().metadata_cache_stats()
    }
    fn reset_metadata_cache_stats(&self) {
        self.source().reset_metadata_cache_stats();
    }
}

#[derive(Clone, Copy)]
enum Backing<'a> {
    Bytes(BytesSource<&'a [u8]>),
    Source(&'a dyn Source),
}

impl fmt::Debug for Backing<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bytes(_) => "Bytes(..)",
            Self::Source(_) => "Source(..)",
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::cell::Cell;

    use hdf5_pure_core::__private::ReadAt as _;
    use hdf5_pure_core::{AddressRange, BaseAddress, MetadataCacheStats, RelativeAddress};
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_metadata::__private::ImageBounds;
    use rstest::rstest;

    use super::*;
    use crate::source::RangeReader as _;

    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn opened_source_from_bytes_borrows_resident_bytes_across_address_maps(
        #[case] encoded_base: u64,
        #[case] effective_base: u64,
    ) {
        let payload = [9u8, 8, 7, 6, 5, 4, 3, 2];
        let base_usize = usize::try_from(effective_base).unwrap();
        let mut image = vec![0u8; base_usize + payload.len()];
        image[base_usize..].copy_from_slice(&payload);
        let bounds = ImageBounds::reconcile(
            BaseAddress::new(encoded_base),
            encoded_base + payload.len() as u64,
            effective_base,
        )
        .unwrap();
        let format = ImageFormat::new(FormatWidths::EIGHT, bounds.address_map());
        let opened = OpenedSource::from_bytes(&image, format);

        assert_eq!(opened.format(), format);
        assert_eq!(opened.address_map(), bounds.address_map());
        assert_eq!(opened.resident_bytes(), Some(image.as_slice()));
        assert_eq!(opened.len(), image.len() as u64);

        let physical = opened.physical_view();
        let resident = physical.resident().unwrap().stored().unwrap();
        let range = AddressRange::new(RelativeAddress::new(0), payload.len() as u64).unwrap();
        let borrowed = resident.borrow_range(range).unwrap();
        assert_eq!(borrowed, &payload);
        assert_eq!(borrowed.as_ptr(), image[base_usize..].as_ptr());

        let stored = physical.stored();
        let metadata = stored.read_range(range).unwrap();
        assert_eq!(metadata.as_ref(), &payload);
        assert_eq!(metadata.as_ptr(), image[base_usize..].as_ptr());
        assert_eq!(metadata.offset(), effective_base);
    }

    #[test]
    fn opened_source_from_source_forwards_source_operations_without_resident_bytes() {
        struct CountingSource<'a> {
            bytes: &'a [u8],
            origin: u64,
            resets: Cell<usize>,
        }

        impl Source for CountingSource<'_> {
            fn len(&self) -> u64 {
                self.bytes.len() as u64
            }

            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
                BytesSource(self.bytes).read_at(offset, buf)
            }

            fn metadata_origin(&self) -> Result<u64, FormatError> {
                Ok(self.origin)
            }

            fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
                Some(MetadataCacheStats::default())
            }

            fn reset_metadata_cache_stats(&self) {
                self.resets.set(self.resets.get() + 1);
            }
        }

        let image = [10u8, 20, 30, 40, 50, 60];
        let backing = CountingSource {
            bytes: &image,
            origin: 128,
            resets: Cell::new(0),
        };
        let bounds = ImageBounds::reconcile(BaseAddress::new(0), 6, 2).unwrap();
        let format = ImageFormat::new(FormatWidths::EIGHT, bounds.address_map());
        let opened = OpenedSource::from_source(&backing, format);

        assert_eq!(opened.format(), format);
        assert_eq!(opened.resident_bytes(), None);
        assert!(opened.physical_view().resident().is_none());
        assert_eq!(opened.len(), 6);
        let mut buf = [0u8; 2];
        opened.read_at(1, &mut buf).unwrap();
        assert_eq!(buf, [20, 30]);
        assert_eq!(opened.read_exact_at(2, 3).unwrap(), vec![30, 40, 50]);
        assert_eq!(opened.read_metadata_at(3, 2).unwrap(), vec![40, 50]);
        let metadata = opened.read_metadata(2, 2).unwrap();
        assert_eq!(metadata.as_ref(), &[30, 40]);
        assert_eq!(metadata.offset(), 130);
        assert_eq!(opened.metadata_origin().unwrap(), 128);
        assert_eq!(
            opened.metadata_cache_stats(),
            Some(MetadataCacheStats::default())
        );
        opened.reset_metadata_cache_stats();
        assert_eq!(backing.resets.get(), 1);

        let range = AddressRange::new(RelativeAddress::new(0), 4).unwrap();
        let stored = opened.physical_view().stored();
        assert_eq!(stored.len(), 4);
        assert_eq!(
            stored.read_range(range).unwrap().as_ref(),
            &[30, 40, 50, 60]
        );
    }
}
