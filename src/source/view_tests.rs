use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use hdf5_pure_core::__private::{MetadataFrame, ReadAt};
use hdf5_pure_core::{AddressRange, PhysicalAddress, StoredAddress};
use rstest::rstest;

use super::{
    BaseOffsetSource, BytesSource, OriginalSource, PhysicalBytes, PhysicalView, RangeReader,
    Source, SourceReader, StoredBytes, StoredView,
};
#[cfg(feature = "std")]
use super::{MetadataCacheConfig, MetadataCacheStats, MetadataCachingSource, ReadSeekSource};
use crate::address::{AddressMap, BaseAddress, BaseAddressExt, ImageBounds, StoredAddressExt};
use crate::convert::Narrow;
use crate::error::FormatError;

#[cfg(feature = "std")]
#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn streaming_metadata_keeps_its_owner_and_cache(#[case] base: u64) {
    let data: Vec<u8> = (0..1024).map(|index| (index % 251) as u8).collect();
    let source = MetadataCachingSource::new(
        ReadSeekSource::new(std::io::Cursor::new(&data)).unwrap(),
        MetadataCacheConfig::new(128),
    );
    let context = ImageBounds::reconcile(BaseAddress::new(base), 1024, base).unwrap();
    let stored = super::stored_view(&source, context.address_map());
    let first = stored.read_metadata(StoredAddress::new(4), 3).unwrap();
    let second = stored.read_metadata(StoredAddress::new(4), 3).unwrap();
    assert_eq!(first.offset(), base + 4);
    assert_eq!(first.as_ref(), &data[base as usize + 4..base as usize + 7]);
    assert_eq!(first.as_ptr(), second.as_ptr());
    assert!(first.shared().is_some());
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
        (1, 1, 1, 3)
    );
    assert_eq!(
        stored.read_bytes(StoredAddress::new(4), 3).unwrap(),
        first.as_ref()
    );
    let mut buffer = [0; 3];
    stored
        .read_into(StoredAddress::new(4), &mut buffer)
        .unwrap();
    assert_eq!(buffer, first.as_ref());
    assert_eq!(source.metadata_cache_stats().unwrap(), stats);
    source.reset_metadata_cache_stats();
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
        (0, 0, 1, 3)
    );
}

struct OriginSource {
    origin: u64,
    length: u64,
    last_read: Cell<Option<(u64, usize)>>,
}

impl Source for OriginSource {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.last_read.set(Some((offset, bytes.len())));
        bytes.fill(42);
        Ok(())
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }
}

#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn stored_metadata_borrows_without_copying_or_cache_admission() {
    let data = vec![17; 1_048_576 + 512];
    let source = MetadataCachingSource::new(
        BytesSource::new(&data),
        MetadataCacheConfig::new(data.len()).with_max_entry_bytes(data.len()),
    );
    let addresses = AddressMap::from_effective_base(BaseAddress::new(512));
    let stored = super::stored_view(&source, addresses);
    assert_eq!(
        source.metadata_cache_stats().unwrap(),
        MetadataCacheStats::default()
    );
    let range = AddressRange::new(StoredAddress::new(0), 1_048_576).unwrap();
    let expected = &data[512..];
    let (copy, control) = test_util::allocation::measure("stored_source_metadata_copy", || {
        std::hint::black_box(expected.to_vec())
    });
    assert_eq!(copy, expected);
    assert!(control.blocks > 0, "{control}");
    assert!(control.bytes >= range.length(), "{control}");
    drop(copy);
    let ((first, second), measured) =
        test_util::allocation::measure("stored_source_metadata", || {
            (
                stored.read_range(range).unwrap(),
                stored.read_range(range).unwrap(),
            )
        });
    assert_eq!(first.as_ref(), expected);
    assert_eq!(second.as_ref(), expected);
    assert_eq!(first.as_ptr(), expected.as_ptr());
    assert_eq!(second.as_ptr(), expected.as_ptr());
    assert_eq!(first.offset(), 512);
    assert_eq!(second.offset(), 512);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(measured.peak_bytes, 0, "{measured}");
    assert_eq!(measured.live_bytes, 0, "{measured}");
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
        (0, 2, 0, 0)
    );
}

#[test]
fn typed_views_do_not_implement_the_unframed_source_interface() {
    trait AmbiguousIfSource<A> {
        fn marker() {}
    }
    struct ImplementsSource;
    impl<T: ?Sized> AmbiguousIfSource<()> for T {}
    impl<T: Source + ?Sized> AmbiguousIfSource<ImplementsSource> for T {}

    let _ = <StoredView<SourceReader<'_, BytesSource<[u8; 0]>>> as AmbiguousIfSource<_>>::marker;
    let _ = <PhysicalView<SourceReader<'_, BytesSource<[u8; 0]>>> as AmbiguousIfSource<_>>::marker;
    let _ = <StoredView<&[u8]> as AmbiguousIfSource<_>>::marker;
    let _ = <PhysicalView<&[u8]> as AmbiguousIfSource<_>>::marker;
}

enum MetadataOverflowSource {
    Default,
    Frame,
}

#[rstest]
#[case::start_conversion(
    MetadataOverflowSource::Default,
    u64::MAX,
    1,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 512 },
)]
#[case::physical_endpoint(
    MetadataOverflowSource::Default,
    u64::MAX - 512,
    513,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 513 },
)]
#[case::metadata_origin(
    MetadataOverflowSource::Frame,
    u64::MAX - 512,
    1,
    FormatError::OffsetOverflow { offset: 1, length: u64::MAX },
)]
fn metadata_reads_preserve_backend_overflow_errors(
    #[case] backend: MetadataOverflowSource,
    #[case] offset: u64,
    #[case] length: usize,
    #[case] expected: FormatError,
) {
    let default = OriginSource {
        origin: 0,
        length: u64::MAX,
        last_read: Cell::new(None),
    };
    let frame = MetadataFrame::new(PhysicalAddress::new(1), &[0]).unwrap();
    let source: &dyn Source = match backend {
        MetadataOverflowSource::Default => &default,
        MetadataOverflowSource::Frame => &frame,
    };
    let base = BaseAddress::new(512);
    let stored = super::stored_view(source, AddressMap::from_effective_base(base));
    assert_eq!(
        stored
            .read_metadata(StoredAddress::new(offset), length)
            .unwrap_err(),
        expected,
    );
    let legacy = BaseOffsetSource {
        inner: source,
        base,
    };
    assert_eq!(legacy.read_metadata(offset, length).unwrap_err(), expected);
    if let Ok(range) = AddressRange::new(StoredAddress::new(offset), length.to_u64()) {
        assert_eq!(stored.read_range(range).unwrap_err(), expected);
    }
    assert_eq!(default.last_read.get(), None);
}

#[test]
fn unframed_sources_do_not_implement_stored_range_reads() {
    trait AmbiguousIfStoredReader<A> {
        fn marker() {}
    }
    struct ImplementsStoredReader;
    impl<T: ?Sized> AmbiguousIfStoredReader<()> for T {}
    impl<T: RangeReader<AddressRange<StoredAddress>> + ?Sized>
        AmbiguousIfStoredReader<ImplementsStoredReader> for T
    {
    }

    let _ = <BytesSource<[u8; 0]> as AmbiguousIfStoredReader<_>>::marker;
    let _ =
        <PhysicalView<SourceReader<'_, BytesSource<[u8; 0]>>> as AmbiguousIfStoredReader<
            _,
        >>::marker;
    let _ = <PhysicalView<&[u8]> as AmbiguousIfStoredReader<_>>::marker;
}

#[test]
fn only_stored_views_implement_typed_payload_reads() {
    trait AmbiguousIfStoredRead<A> {
        fn marker() {}
    }
    struct ImplementsStoredRead;
    impl<T: ?Sized> AmbiguousIfStoredRead<()> for T {}
    impl<T: ReadAt<StoredAddress> + ?Sized> AmbiguousIfStoredRead<ImplementsStoredRead> for T {}
    let _ = <BytesSource<[u8; 0]> as AmbiguousIfStoredRead<_>>::marker;
    let _ =
        <PhysicalView<SourceReader<'_, BytesSource<[u8; 0]>>> as AmbiguousIfStoredRead<_>>::marker;
    let _ = <PhysicalView<&[u8]> as AmbiguousIfStoredRead<_>>::marker;
}

#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn resident_range_reads_borrow_without_allocating() {
    let data = vec![17; 1_048_576 + 512];
    let view = PhysicalBytes::new(
        &data,
        AddressMap::from_effective_base(BaseAddress::new(512)),
    )
    .stored()
    .unwrap();
    let range = AddressRange::new(StoredAddress::new(0), 1_048_576).unwrap();
    let expected = &data[512..];
    let (copy, control) = test_util::allocation::measure("resident_range_copy", || {
        std::hint::black_box(expected.to_vec())
    });
    assert_eq!(copy, expected);
    assert!(control.blocks > 0, "{control}");
    assert!(control.bytes >= range.length(), "{control}");
    drop(copy);
    let ((borrowed, metadata), measured) = test_util::allocation::measure("resident_range", || {
        (
            view.borrow_range(range).unwrap(),
            view.read_range(range).unwrap(),
        )
    });
    assert_eq!(borrowed, expected);
    assert_eq!(metadata.as_ref(), expected);
    assert_eq!(borrowed.as_ptr(), expected.as_ptr());
    assert_eq!(metadata.as_ptr(), expected.as_ptr());
    assert_eq!(metadata.offset(), 512);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(measured.peak_bytes, 0, "{measured}");
    assert_eq!(measured.live_bytes, 0, "{measured}");
}

#[test]
fn raw_and_framed_readers_do_not_provide_original_backend_coordinates() {
    trait AmbiguousIfOriginalSource<A> {
        fn marker() {}
    }
    struct ImplementsOriginalSource;
    impl<T: ?Sized> AmbiguousIfOriginalSource<()> for T {}
    impl<T: OriginalSource + ?Sized> AmbiguousIfOriginalSource<ImplementsOriginalSource> for T {}
    let _ = <BytesSource<&[u8]> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <BaseOffsetSource<'_, BytesSource<&[u8]>> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <MetadataFrame<'_> as AmbiguousIfOriginalSource<_>>::marker;
    let _ =
        <StoredView<SourceReader<'_, BytesSource<&[u8]>>> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <StoredView<&[u8]> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <StoredBytes<'_> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <PhysicalBytes<'_> as AmbiguousIfOriginalSource<_>>::marker;
    let _ =
        <PhysicalView<SourceReader<'_, BytesSource<&[u8]>>> as AmbiguousIfOriginalSource<
            _,
        >>::marker;
    let _ = <PhysicalView<&[u8]> as AmbiguousIfOriginalSource<_>>::marker;
    let _ = <&[u8] as AmbiguousIfOriginalSource<_>>::marker;
}

struct PortableAcquisition {
    bytes: Vec<u8>,
    origin: PhysicalAddress,
    expose_resident: bool,
    short_metadata_by: usize,
}

impl ReadAt<PhysicalAddress> for PortableAcquisition {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_into(&self, address: PhysicalAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        ReadAt::read_into(self.bytes.as_slice(), address, buffer)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        let mut bytes = self.read_bytes(address, length)?;
        bytes.truncate(length.saturating_sub(self.short_metadata_by));
        Ok(bytes)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        Ok(self.origin)
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        self.expose_resident.then_some(self.bytes.as_slice())
    }
}

#[cfg(feature = "std")]
#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
fn metadata_readers_match_across_slice_custom_and_session_acquisitions(#[case] base: u64) {
    use hdf5_pure_metadata::__private::ObjectHeaderChunk;

    use crate::access_mode::AccessMode;
    use crate::address::ImageFormat;
    use crate::attribute;
    use crate::extension::{ExtensionSummary, OpeningMetadata};
    use crate::file_space_info::FileSpaceStrategy;
    use crate::free_sections::PersistedFreeSections;
    use crate::free_sections::PersistedFreeSectionsExt;
    use crate::free_space_manager;
    use crate::group::v2 as group_v2;
    use crate::object_path::ObjectPath;
    use crate::reader::File;
    use crate::superblock;
    use crate::{AttrValue, FileBuilder, FileSpaceSettings, UserblockSize};

    let settings = FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true);
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder.with_userblock(UserblockSize::try_from(base).unwrap());
    builder.set_attr("root_attr", AttrValue::I64(42));
    let mut nested = builder.create_group("nested");
    nested.create_dataset("values").with_i32_data(&[1, 2, 3]);
    builder.add_group(nested.finish());
    let image = builder.finish().unwrap();

    let custom = PortableAcquisition {
        bytes: image.clone(),
        origin: PhysicalAddress::new(0),
        expose_resident: false,
        short_metadata_by: 0,
    };
    let bytes_source = BytesSource::new(image.as_slice());
    let session_source = SourceReader::new(&bytes_source);

    let (slice_sb, slice_sb_range) = superblock::read_with_range(image.as_slice()).unwrap();
    let (custom_sb, custom_sb_range) = superblock::read_with_range(&custom).unwrap();
    let (session_sb, session_sb_range) = superblock::read_with_range(&session_source).unwrap();
    assert_eq!((&slice_sb, slice_sb_range), (&custom_sb, custom_sb_range));
    assert_eq!((&slice_sb, slice_sb_range), (&session_sb, session_sb_range));

    let addresses = AddressMap::from_effective_base(slice_sb.superblock.base_address);
    let context = ImageFormat::new(slice_sb.widths, addresses);
    let widths = slice_sb.widths;

    let slice_physical = PhysicalView::with_format(image.as_slice(), context);
    let custom_physical = PhysicalView::with_format(&custom, context);

    let file = File::from_bytes(image.clone()).unwrap();
    file.with_opened_source(|opened| {
        let session_physical = opened.physical_view();

        let ext_rel = slice_sb
            .superblock
            .superblock_extension_address
            .filter(|addr| !addr.is_undefined(widths.offsets))
            .expect("persistent file-space settings require a superblock extension");
        let ext_phys = context.to_physical(ext_rel).unwrap();
        let mut slice_chunks = Vec::new();
        let slice_ext = ExtensionSummary::read(
            slice_physical,
            AccessMode::ReadOnly,
            ext_phys,
            Some(&mut |chunk: ObjectHeaderChunk<'_>| slice_chunks.push(chunk.allocation())),
        )
        .unwrap()
        .into_file_space_info()
        .unwrap();
        let mut custom_chunks = Vec::new();
        let custom_ext = ExtensionSummary::read(
            custom_physical,
            AccessMode::ReadOnly,
            ext_phys,
            Some(&mut |chunk: ObjectHeaderChunk<'_>| custom_chunks.push(chunk.allocation())),
        )
        .unwrap()
        .into_file_space_info()
        .unwrap();
        let mut session_chunks = Vec::new();
        let session_ext = ExtensionSummary::read(
            session_physical,
            AccessMode::ReadOnly,
            ext_phys,
            Some(&mut |chunk: ObjectHeaderChunk<'_>| session_chunks.push(chunk.allocation())),
        )
        .unwrap()
        .into_file_space_info()
        .unwrap();
        assert_eq!(slice_ext, custom_ext);
        assert_eq!(slice_ext, session_ext);
        assert_eq!(slice_chunks, custom_chunks);
        assert_eq!(slice_chunks, session_chunks);

        let (_, info) = slice_ext.expect("persistent file-space settings require File Space Info");
        let stored_eof = slice_sb.superblock.eof_address - base;
        let slice_free = PersistedFreeSections::read(slice_physical, stored_eof, &info).unwrap();
        let custom_free = PersistedFreeSections::read(custom_physical, stored_eof, &info).unwrap();
        let session_free =
            PersistedFreeSections::read(session_physical, stored_eof, &info).unwrap();
        assert_eq!(slice_free, custom_free);
        assert_eq!(slice_free, session_free);

        let slice_mgr =
            free_space_manager::read_persisted_sections(slice_physical, &info.manager_addrs)
                .unwrap();
        let custom_mgr =
            free_space_manager::read_persisted_sections(custom_physical, &info.manager_addrs)
                .unwrap();
        let session_mgr =
            free_space_manager::read_persisted_sections(session_physical, &info.manager_addrs)
                .unwrap();
        assert_eq!(slice_mgr, custom_mgr);
        assert_eq!(slice_mgr, session_mgr);

        let slice_table =
            OpeningMetadata::read(slice_physical, AccessMode::ReadOnly, &slice_sb.superblock)
                .into_table();
        let custom_table =
            OpeningMetadata::read(custom_physical, AccessMode::ReadOnly, &slice_sb.superblock)
                .into_table();
        let session_table =
            OpeningMetadata::read(session_physical, AccessMode::ReadOnly, &slice_sb.superblock)
                .into_table();
        assert_eq!(slice_table.is_some(), custom_table.is_some());
        assert_eq!(slice_table.is_some(), session_table.is_some());

        let path = ObjectPath::parse("nested/values");
        let slice_target = group_v2::resolve_read_path_any(
            slice_physical,
            AccessMode::ReadOnly,
            &slice_sb.superblock,
            &path,
        )
        .unwrap();
        let custom_target = group_v2::resolve_read_path_any(
            custom_physical,
            AccessMode::ReadOnly,
            &slice_sb.superblock,
            &path,
        )
        .unwrap();
        let session_target = group_v2::resolve_read_path_any(
            session_physical,
            AccessMode::ReadOnly,
            &slice_sb.superblock,
            &path,
        )
        .unwrap();
        assert_eq!(slice_target, custom_target);
        assert_eq!(slice_target, session_target);

        let root_phys = context
            .to_physical(slice_sb.superblock.root_group_address)
            .unwrap();
        let root_header = crate::object_header::parse_from_source(
            &custom,
            AccessMode::ReadOnly,
            root_phys.get(),
            widths,
            addresses.effective_base(),
        )
        .unwrap();
        let slice_entries: Vec<_> = group_v2::resolve_group_entries(
            slice_physical,
            AccessMode::ReadOnly,
            &root_header,
            None,
            group_v2::GroupEntryProjection::Text,
        )
        .unwrap()
        .into_iter()
        .map(|entry| (entry.name, entry.object_header_address))
        .collect();
        let custom_entries: Vec<_> = group_v2::resolve_group_entries(
            custom_physical,
            AccessMode::ReadOnly,
            &root_header,
            None,
            group_v2::GroupEntryProjection::Text,
        )
        .unwrap()
        .into_iter()
        .map(|entry| (entry.name, entry.object_header_address))
        .collect();
        let session_entries: Vec<_> = group_v2::resolve_group_entries(
            session_physical,
            AccessMode::ReadOnly,
            &root_header,
            None,
            group_v2::GroupEntryProjection::Text,
        )
        .unwrap()
        .into_iter()
        .map(|entry| (entry.name, entry.object_header_address))
        .collect();
        assert_eq!(slice_entries, custom_entries);
        assert_eq!(slice_entries, session_entries);

        let slice_attrs = attribute::extract_attributes_full(
            slice_physical,
            AccessMode::ReadOnly,
            &root_header,
            slice_table.as_deref(),
        )
        .unwrap();
        let custom_attrs = attribute::extract_attributes_full(
            custom_physical,
            AccessMode::ReadOnly,
            &root_header,
            custom_table.as_deref(),
        )
        .unwrap();
        let session_attrs = attribute::extract_attributes_full(
            session_physical,
            AccessMode::ReadOnly,
            &root_header,
            session_table.as_deref(),
        )
        .unwrap();
        assert_eq!(slice_attrs, custom_attrs);
        assert_eq!(slice_attrs, session_attrs);
    });
    file.close().unwrap();
}

#[test]
fn global_heap_walk_matches_across_slice_custom_and_session_acquisitions() {
    use test_util::global_heap as test_global_heap;
    use test_util::widths::Widths;

    use crate::global_heap;
    use crate::width::LengthWidth;

    let collection = test_global_heap::collection(
        &[test_global_heap::Object::new(1, b"portable")],
        Widths::EIGHT,
    );
    let heap_custom = PortableAcquisition {
        bytes: collection.clone(),
        origin: PhysicalAddress::new(0),
        expose_resident: false,
        short_metadata_by: 0,
    };
    let heap_source = BytesSource::new(collection.as_slice());
    let heap_session = SourceReader::new(&heap_source);
    let slice_range = global_heap::walk_collection(
        collection.as_slice(),
        LengthWidth::Eight,
        PhysicalAddress::new(0),
        |_| {},
    )
    .unwrap();
    let custom_range = global_heap::walk_collection(
        &heap_custom,
        LengthWidth::Eight,
        PhysicalAddress::new(0),
        |_| {},
    )
    .unwrap();
    let session_range = global_heap::walk_collection(
        &heap_session,
        LengthWidth::Eight,
        PhysicalAddress::new(0),
        |_| {},
    )
    .unwrap();
    assert_eq!(slice_range, custom_range);
    assert_eq!(slice_range, session_range);
}
