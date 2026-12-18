//! [`FileInner`] methods that borrow the opened backend as an [`OpenedSource`].

use hdf5_pure_core::Superblock;
use hdf5_pure_metadata::__private::ImageFormat;

use super::{Backend, FileInner};
use crate::source::OpenedSource;

impl FileInner {
    /// Calls `f` with the original backend and the opened image's format and address map.
    ///
    /// Holds the write-engine lock for editable backends during the callback. The callback uses
    /// the supplied source for accesses to this backend.
    pub(super) fn with_opened_source<R>(&self, f: impl FnOnce(&OpenedSource<'_>) -> R) -> R {
        self.with_opened_source_and_superblock(|source, _| f(source))
    }

    /// Calls `f` with the file's original backend, image format, and current superblock.
    ///
    /// For an editable backend, locks the write engine during the callback and passes the
    /// engine's current superblock. The callback uses the supplied source for accesses to this
    /// backend.
    pub(super) fn with_opened_source_and_superblock<R>(
        &self,
        f: impl FnOnce(&OpenedSource<'_>, &Superblock) -> R,
    ) -> R {
        match &self.backend {
            Backend::InMemory(bytes) => f(
                &OpenedSource::from_bytes(
                    bytes.as_slice(),
                    ImageFormat::new(self.widths, self.address_map()),
                ),
                &self.superblock,
            ),
            #[cfg(feature = "std")]
            Backend::Streaming(source) => f(
                &OpenedSource::from_source(
                    source.as_ref(),
                    ImageFormat::new(self.widths, self.address_map()),
                ),
                &self.superblock,
            ),
            #[cfg(not(feature = "std"))]
            Backend::Streaming(source) => f(
                &OpenedSource::from_source(
                    source.as_source(),
                    ImageFormat::new(self.widths, self.address_map()),
                ),
                &self.superblock,
            ),
            #[cfg(feature = "fs")]
            Backend::Swmr(source) => f(
                &OpenedSource::from_source(
                    source.as_ref(),
                    ImageFormat::new(self.widths, self.address_map()),
                ),
                &self.superblock,
            ),
            Backend::Edit(engine) => {
                engine.with(|engine| f(&engine.opened_source(), engine.superblock()))
            }
        }
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::__private::ReadAt;
    use hdf5_pure_core::AddressRange;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_core::UserblockSize;
    use hdf5_pure_format::__private::HDF5_SIGNATURE;
    use rstest::rstest;
    use test_util_hdf5::reader::ReadBackend;

    use super::*;
    use crate::FileBuilder;
    use crate::reader::File;
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    use crate::reader::FileAccessProperties;
    use crate::reader::test_util as reader_test_util;
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    use crate::source::{BytesSource, MetadataCacheConfig};
    use crate::source::{OriginalSource, RangeReader, Source};

    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn opened_readers_establish_original_sources_and_their_effective_context(
        #[case] encoded_base: usize,
        #[case] signature: usize,
        #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("original-source.h5");
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(encoded_base as u64).unwrap());
        builder
            .create_dataset("values")
            .with_data::<i32>(&[9, 8, 7]);
        let original = builder.finish().unwrap();
        let expected = &original[encoded_base..encoded_base + HDF5_SIGNATURE.len()];
        let mut relocated = vec![0; signature];
        relocated.extend_from_slice(&original[encoded_base..]);
        std::fs::write(&path, &relocated).unwrap();
        let file = reader_test_util::open(&path, backend).unwrap();
        file.with_opened_source(|source| {
            assert_opened_views(
                source,
                signature,
                expected,
                matches!(backend, ReadBackend::Bytes),
            );
        });
        file.close().unwrap();
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::userblock(512)]
    fn writable_images_establish_original_sources_from_their_opened_engine(#[case] base: u64) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("opened-image.h5");
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(base).unwrap());
        builder
            .create_dataset("values")
            .with_data::<i32>(&[9, 8, 7]);
        builder.write(&path).unwrap();
        let image = std::fs::read(&path).unwrap();
        let base = usize::try_from(base).unwrap();
        let expected = &image[base..base + HDF5_SIGNATURE.len()];
        let file = File::open_rw(&path).unwrap();
        file.with_opened_source(|source| assert_opened_views(source, base, expected, false));
        file.close().unwrap();
    }

    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn opened_views_borrow_original_bytes_without_allocating(
        #[case] encoded_base: usize,
        #[case] effective_base: usize,
        #[values(false, true)] source_backed: bool,
    ) {
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(encoded_base as u64).unwrap());
        builder
            .create_dataset("values")
            .with_data::<u8>(&vec![17; 1_048_576]);
        let original = builder.finish().unwrap();
        let mut relocated = vec![0; effective_base];
        relocated.extend_from_slice(&original[encoded_base..]);
        let expected = relocated[effective_base..].to_vec();
        let pointer = relocated[effective_base..].as_ptr();
        let file = if source_backed {
            File::from_source_with_options(
                BytesSource::new(relocated),
                FileAccessProperties::new().with_metadata_cache(
                    MetadataCacheConfig::new(expected.len()).with_max_entry_bytes(expected.len()),
                ),
            )
        } else {
            File::from_bytes(relocated)
        }
        .unwrap();
        if source_backed {
            let stats = file.metadata_cache_stats().unwrap();
            assert!(stats.misses() > 0);
            assert_eq!((stats.hits(), stats.entries(), stats.bytes()), (0, 0, 0));
        } else {
            assert_eq!(file.metadata_cache_stats(), None);
        }
        let region = format!("opened_view_{encoded_base}_{effective_base}_{source_backed}");
        let copy_region = format!("{region}_copy");
        let construction_region = format!("{region}_construction");
        let reads_region = format!("{region}_reads");
        let (copy, control) =
            test_util::allocation::measure(&copy_region, || std::hint::black_box(expected.clone()));
        assert_eq!(copy, expected);
        assert!(control.blocks > 0, "{control}");
        assert!(control.bytes >= expected.len() as u64, "{control}");
        drop(copy);
        let range = AddressRange::new(RelativeAddress::new(0), expected.len() as u64).unwrap();
        file.with_opened_source(|source| {
            let ((stored, resident), construction) =
                test_util::allocation::measure(&construction_region, || {
                    let physical = source.physical_view();
                    let resident = physical.resident().map(|resident| resident.stored());
                    (physical.stored(), resident)
                });
            assert_eq!(resident.is_none(), source_backed);
            let resident = resident.transpose().unwrap();
            let ((metadata, resident_reads), reads) =
                test_util::allocation::measure(&reads_region, || {
                    (
                        stored.read_range(range),
                        resident.as_ref().map(|resident| {
                            (resident.borrow_range(range), resident.read_range(range))
                        }),
                    )
                });
            let metadata = metadata.unwrap();
            assert_eq!(metadata.as_ref(), expected);
            assert_eq!(metadata.as_ptr(), pointer);
            assert_eq!(metadata.offset(), effective_base as u64);
            assert!(metadata.shared().is_none());
            if let Some((bytes, metadata)) = resident_reads {
                let bytes = bytes.unwrap();
                assert_eq!(bytes, expected);
                assert_eq!(bytes.as_ptr(), pointer);
                let metadata = metadata.unwrap();
                assert_eq!(metadata.as_ref(), expected);
                assert_eq!(metadata.as_ptr(), pointer);
                assert_eq!(metadata.offset(), effective_base as u64);
                assert!(metadata.shared().is_none());
            }
            assert_eq!(
                (
                    construction.blocks,
                    construction.bytes,
                    construction.peak_bytes,
                    construction.live_bytes,
                ),
                (0, 0, 0, 0),
                "{construction}",
            );
            assert_eq!(
                (
                    reads.blocks,
                    reads.bytes,
                    reads.peak_bytes,
                    reads.live_bytes
                ),
                (0, 0, 0, 0),
                "{reads}",
            );
        });
        file.close().unwrap();
    }

    fn assert_opened_views(
        source: &OpenedSource<'_>,
        signature: usize,
        expected: &[u8],
        resident: bool,
    ) {
        assert_eq!(
            source.address_map().effective_base().get(),
            signature as u64
        );
        let physical = source.physical_view();
        let bytes = physical.resident();
        assert_eq!(bytes.is_some(), resident);
        let stored = physical.stored();
        assert_eq!(stored.len(), source.len() - signature as u64);
        let range = AddressRange::new(RelativeAddress::new(0), expected.len() as u64).unwrap();
        let metadata = stored.read_range(range).unwrap();
        assert_eq!(metadata.as_ref(), expected);
        assert_eq!(metadata.offset(), signature as u64);
        if let Some(bytes) = bytes {
            let stored = bytes.stored().unwrap();
            let actual = stored.borrow_range(range).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                actual.as_ptr(),
                source.resident_bytes().unwrap()[signature..].as_ptr()
            );
            let metadata = stored.read_range(range).unwrap();
            assert_eq!(metadata.as_ptr(), actual.as_ptr());
            assert!(metadata.shared().is_none());
        }
    }
}
