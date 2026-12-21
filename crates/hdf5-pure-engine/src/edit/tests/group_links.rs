use core::cell::Cell;
use core::ops::Range;
use std::path::Path;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::__private::{ObjectHeaderPrefix, ParsedObjectHeaderPrefix};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::widths::Widths;

use crate::File;
use crate::edit::WriteEngine;
use crate::edit::group;
use crate::edit::group_links;
use crate::edit::object_header::OhRegion;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_lock::FileLocking;
use crate::object_path::ObjectPathBuf;
use crate::source::BytesSource;
use crate::source::MetadataCacheConfig;
use crate::source::MetadataCachingSource;
use crate::source::OpenedSource;
use crate::source::OriginalSource;
use crate::source::Source;
use crate::writer::FileBuilder;

#[rstest]
#[case::user_65_empty(b"\x01\x08\x41\x01u\x00\x00", LinkEditFailure::Unsupported)]
#[case::user_255_empty(b"\x01\x08\xff\x01u\x00\x00", LinkEditFailure::Unsupported)]
#[case::user_65_binary(
    b"\x01\x08\x41\x01u\x04\x00\x00\xff\x80\x00",
    LinkEditFailure::Unsupported
)]
#[case::user_255_binary(
    b"\x01\x08\xff\x01u\x04\x00\x00\xff\x80\x00",
    LinkEditFailure::Unsupported
)]
#[case::missing_length(b"\x01\x08\x41\x01u", LinkEditFailure::Format(FormatError::UnexpectedEof { expected: 7, available: 5 }))]
#[case::partial_length(b"\x01\x08\xff\x01u\x00", LinkEditFailure::Format(FormatError::UnexpectedEof { expected: 7, available: 6 }))]
#[case::truncated_value(b"\x01\x08\xff\x01u\x04\x00\x00\xff", LinkEditFailure::Format(FormatError::UnexpectedEof { expected: 11, available: 9 }))]
#[case::reserved_2(
    b"\x01\x08\x02\x01u",
    LinkEditFailure::Format(FormatError::InvalidLinkType(2))
)]
#[case::reserved_63(
    b"\x01\x08\x3f\x01u",
    LinkEditFailure::Format(FormatError::InvalidLinkType(63))
)]
#[case::charset(
    b"\x01\x18\xff\x02\x01u\x00\x00",
    LinkEditFailure::Format(FormatError::InvalidCharacterSet(2))
)]
#[case::empty_name(b"\x01\x08\xff\x00\x00\x00", LinkEditFailure::Storage)]
#[case::dot_name(b"\x01\x08\xff\x01.\x00\x00", LinkEditFailure::Storage)]
#[case::slash_name(b"\x01\x08\xff\x01/\x00\x00", LinkEditFailure::Storage)]
#[case::nul_name(b"\x01\x08\xff\x01\x00\x00\x00", LinkEditFailure::Storage)]
#[case::trailing(b"\x01\x08\xff\x01u\x00\x00\x00", LinkEditFailure::Storage)]
fn link_inspection_classifies_user_links_and_malformed_records(
    #[case] body: &[u8],
    #[case] expected: LinkEditFailure,
    #[values(false, true)] dense: bool,
) {
    let mut region = OhRegion::empty(
        widths(),
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    let bytes = if dense {
        let (bytes, info) = test_util::link_message::dense_storage(b"u", body);
        region.push_fixture_message(MessageType::LINK_INFO, &info);
        bytes
    } else {
        region.push_fixture_message(
            MessageType::LINK_INFO,
            &crate::file_writer::compact_link_info(widths().offsets)
                .to_bytes()
                .unwrap(),
        );
        region.push_fixture_message(MessageType::LINK, body);
        Vec::new()
    };
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(bytes),
            ImageFormat::new(
                widths(),
                AddressMap::from_effective_base(BaseAddress::new(0)),
            ),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    match expected {
        LinkEditFailure::Format(expected) => {
            let Error::Format(actual) = error else {
                panic!("expected a format error, got {error:?}");
            };
            assert_eq!(actual, expected);
        }
        LinkEditFailure::Storage => assert!(
            matches!(
                error,
                Error::EditUnsupported(
                    "a group's links or link-info metadata cannot be reproduced"
                )
            ),
            "{error:?}"
        ),
        LinkEditFailure::Unsupported => assert!(
            matches!(
                error,
                Error::EditUnsupported("a group's user-defined links cannot be reproduced")
            ),
            "{error:?}"
        ),
    }
}

#[derive(Debug)]
enum LinkEditFailure {
    Format(FormatError),
    Storage,
    Unsupported,
}

#[rstest]
#[case::untracked_zero(false, false, 0)]
#[case::untracked_userblock(false, false, 512)]
#[case::untracked_relocated(false, false, 1024)]
#[case::tracked_zero(true, false, 0)]
#[case::tracked_userblock(true, false, 512)]
#[case::tracked_relocated(true, false, 1024)]
#[case::indexed_zero(true, true, 0)]
#[case::indexed_userblock(true, true, 512)]
#[case::indexed_relocated(true, true, 1024)]
fn inspection_preserves_encoded_names_and_targets(
    #[case] tracked: bool,
    #[case] indexed: bool,
    #[values(false, true)] dense: bool,
    #[values(OffsetWidth::Four, OffsetWidth::Eight)] offset_width: OffsetWidth,
    #[case] effective_base: u64,
) {
    let widths = FormatWidths {
        offsets: offset_width,
        lengths: LengthWidth::Eight,
    };
    let info = LinkInfoMessage::compact(widths.offsets, tracked.then_some(99), indexed);
    let links = vec![
        OwnedLink::new(
            vec![0xFE],
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(42),
            },
            tracked.then_some(2),
        )
        .unwrap(),
        OwnedLink::new(
            vec![0xFF],
            CharacterSet::Utf8,
            OwnedLinkTarget::soft(vec![b'/', 0xFF]),
            tracked.then_some(7),
        )
        .unwrap(),
        OwnedLink::new(
            b"external".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::external(vec![0xFE], vec![b'/', 0xFF]),
            tracked.then_some(31),
        )
        .unwrap(),
    ];
    let storage = GroupLinkStorage::new(&info, links.clone()).unwrap();
    let (bytes, region) = fixture(storage, dense);
    assert_eq!(region.widths(), widths);
    let mut source = vec![0xAC; usize::try_from(effective_base).unwrap()];
    source.extend_from_slice(&bytes[512..]);
    let inspected = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(&source),
            ImageFormat::new(
                widths,
                AddressMap::from_effective_base(BaseAddress::new(effective_base)),
            ),
        ),
        widths,
        &region,
    )
    .unwrap();
    let mut actual = inspected.links().to_vec();
    let mut expected = links;
    actual.sort_by(|a, b| a.name().cmp(b.name()));
    expected.sort_by(|a, b| a.name().cmp(b.name()));
    assert_eq!(actual, expected);
    assert_eq!(
        inspected.creation_order().next_index(),
        tracked.then_some(99)
    );
    assert_eq!(inspected.creation_order().is_indexed(), indexed);
    if !dense {
        let error = group::GroupInfo {
            region,
            links: inspected,
        }
        .into_compact()
        .err()
        .unwrap();
        assert!(
            matches!(
                error,
                Error::EditUnsupported(
                    "a group's link name cannot be represented by the editor's UTF-8 paths"
                )
            ),
            "{error:?}"
        );
    }
}

#[rstest]
#[case::borrowed_zero(false, 0)]
#[case::borrowed_userblock(false, 512)]
#[case::owned_zero(true, 0)]
#[case::owned_userblock(true, 512)]
fn dense_inspection_preserves_metadata_ownership_and_cache_admission(
    #[case] owned: bool,
    #[case] base: u64,
) {
    let expected = one_link_storage().links().to_vec();
    let (image, region) = fixture(one_link_storage(), true);
    let mut physical = vec![0xAC; usize::try_from(base).unwrap()];
    physical.extend_from_slice(&image[512..]);
    let borrowed = BytesSource::new(&physical);
    let allocating = CountingSource {
        inner: BytesSource::new(physical.clone()),
        reads: Cell::new(0),
        origin: 37,
    };
    let source: &dyn Source = if owned { &allocating } else { &borrowed };
    let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(8192));
    let opened = OpenedSource::from_source(
        &cached,
        ImageFormat::new(
            widths(),
            AddressMap::from_effective_base(BaseAddress::new(base)),
        ),
    );
    let first = group_links::inspect(&opened, widths(), &region).unwrap();
    let before = cached.metadata_cache_stats().unwrap();
    let reads = allocating.reads.get();
    let second = group_links::inspect(&opened, widths(), &region).unwrap();
    assert_eq!(first.links(), expected);
    assert_eq!(second.links(), expected);
    assert_eq!(first.creation_order().next_index(), Some(5));
    assert!(first.creation_order().is_indexed());
    assert_eq!(first.info(), second.info());
    let after = cached.metadata_cache_stats().unwrap();
    if owned {
        assert!(before.entries() > 0);
        assert!(after.hits() > before.hits());
        assert_eq!(after.misses(), before.misses());
        assert_eq!(allocating.reads.get(), reads);
    } else {
        assert_eq!((after.hits(), after.entries(), after.bytes()), (0, 0, 0));
        assert_eq!(after.misses(), 2 * before.misses());
    }
    let stored = opened.physical_view().stored();
    let address = first.info().btree_name_index_address().unwrap();
    let metadata = stored
        .read_metadata(address, btree_v2::SIGNATURE.len())
        .unwrap();
    assert_eq!(metadata.as_ref(), btree_v2::SIGNATURE);
    assert_eq!(
        metadata.offset(),
        base + address.get() + if owned { 37 } else { 0 }
    );
    assert_eq!(metadata.shared().is_some(), owned);
    if !owned {
        assert_eq!(
            metadata.as_ptr(),
            physical[usize::try_from(base + address.get()).unwrap()..].as_ptr()
        );
    }
    let retained = metadata.shared();
    drop(metadata);
    drop(cached);
    if let Some(retained) = retained {
        assert_eq!(retained.as_ref(), btree_v2::SIGNATURE);
        assert_eq!(retained.offset(), base + address.get() + 37);
    }
}

struct CountingSource {
    inner: BytesSource<Vec<u8>>,
    reads: Cell<u64>,
    origin: u64,
}

impl Source for CountingSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.reads.set(self.reads.get() + 1);
        self.inner.read_at(offset, buffer)
    }
}

#[rstest]
#[case::eof_zero(false, 0)]
#[case::eof_userblock(false, 512)]
#[case::overflow_zero(true, 0)]
#[case::overflow_userblock(true, 512)]
fn dense_inspection_preserves_node_range_errors(#[case] overflow: bool, #[case] base: u64) {
    let (image, region) = fixture(one_link_storage(), true);
    let mut physical = vec![0xAC; usize::try_from(base).unwrap()];
    physical.extend_from_slice(&image[512..]);
    let (_, start, end) = find_message(&region, MessageType::LINK_INFO);
    let info = LinkInfoMessage::decode_prefix(&region[start..end], widths().offsets)
        .unwrap()
        .into_value();
    let at = usize::try_from(base + info.btree_name_index_address().unwrap().get()).unwrap();
    let header = BTreeV2Header::parse_at(&physical, at, widths()).unwrap();
    assert_eq!(header.depth, 0);
    assert_eq!(header.num_records_in_root, 1);
    let physical_start = if overflow {
        u64::MAX - 1
    } else {
        u64::try_from(physical.len()).unwrap()
    };
    let encoded = btree_v2::Header::new(
        header.tree_type,
        header.record_size,
        physical_start - base,
        header.num_records_in_root,
    )
    .node_size(header.node_size)
    .build(Widths::EIGHT);
    physical[at..at + encoded.len()].copy_from_slice(&encoded);
    let length = u64::try_from(
        btree_v2::NODE_PREFIX + usize::from(header.record_size) + test_util::checksum::CHECKSUM,
    )
    .unwrap();
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(&physical),
            ImageFormat::new(
                widths(),
                AddressMap::from_effective_base(BaseAddress::new(base)),
            ),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    let expected = if overflow {
        FormatError::OffsetOverflow {
            offset: physical_start,
            length,
        }
    } else {
        FormatError::UnexpectedSourceEof {
            expected: physical_start + length,
            available: u64::try_from(physical.len()).unwrap(),
        }
    };
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::huge(|header: &mut FractalHeapHeader| header.huge_objects_count = 1, "a group's fractal heap uses filters, huge objects, or tiny objects")]
#[case::tiny(|header: &mut FractalHeapHeader| header.tiny_objects_count = 1, "a group's fractal heap uses filters, huge objects, or tiny objects")]
#[case::reserved_flags(|header: &mut FractalHeapHeader| header.flags |= 0x80, "a group's fractal heap uses unsupported flags")]
#[case::heap_id_width(|header: &mut FractalHeapHeader| header.heap_id_length = 6, "a group's name index uses an unsupported record encoding")]
#[case::huge_index(|header: &mut FractalHeapHeader| header.btree_huge_objects_address = RelativeAddress::new(42), "a group's fractal heap uses filters, huge objects, or tiny objects")]
fn dense_inspection_rejects_unsupported_heap_configurations(
    #[case] change: fn(&mut FractalHeapHeader),
    #[case] reason: &str,
) {
    let (mut bytes, region) = fixture(one_link_storage(), true);
    let mut header = FractalHeapHeader::parse_at(&bytes, 512, widths()).unwrap();
    change(&mut header);
    let encoded = header
        .serialize(OffsetWidth::Eight, LengthWidth::Eight)
        .unwrap();
    bytes[512..512 + encoded.len()].copy_from_slice(&encoded);
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(bytes),
            ImageFormat::new(widths(), addresses()),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    assert!(
        matches!(error, Error::EditUnsupported(message) if message == reason),
        "{error:?}"
    );
}

#[rstest]
#[case::heap_count(1, |bytes: &mut Vec<u8>, _info: &LinkInfoMessage| {
    let mut header = FractalHeapHeader::parse_at(bytes, 512, widths()).unwrap();
    header.managed_objects_count += 1;
    let encoded = header.serialize(OffsetWidth::Eight, LengthWidth::Eight).unwrap();
    bytes[512..512 + encoded.len()].copy_from_slice(&encoded);
}, Some("a group's heap and name index have different link counts"))]
#[case::name_hash(1, |bytes: &mut Vec<u8>, info: &LinkInfoMessage| {
    let at = name_leaf(bytes, info) + 6;
    bytes[at] ^= 1;
    update_checksum(bytes, at - 6, 11);
}, Some("a group's name index has inconsistent keys"))]
#[case::tiny_heap_id(1, |bytes: &mut Vec<u8>, info: &LinkInfoMessage| {
    let at = name_leaf(bytes, info);
    bytes[at + btree_v2::NODE_PREFIX + size_of::<u32>()] = TINY_HEAP_ID_PREFIX;
    update_checksum(bytes, at, usize::from(btree_v2::LINK_NAME_RECORD_SIZE));
}, Some("a group's link uses a non-managed heap ID"))]
#[case::creation_id(1, |bytes: &mut Vec<u8>, info: &LinkInfoMessage| {
    let address = info.creation_order_index().defined_address().unwrap();
    let header = BTreeV2Header::parse_at(bytes, 512 + usize::try_from(address.get()).unwrap(), widths()).unwrap();
    let at = 512 + usize::try_from(header.root_node_address.get()).unwrap();
    bytes[at + 14] ^= 1;
    update_checksum(bytes, at, 15);
}, Some("a group's creation-order index disagrees with its links"))]
#[case::child_subtree_total(2000, |bytes: &mut Vec<u8>, info: &LinkInfoMessage| {
    let fields = RootChildFields::parse(bytes, info);
    let at = fields.children + 8 + fields.record_count_size;
    let width = fields.pointer_size - 8 - fields.record_count_size;
    let total = test_util::bytes::uint_at(bytes, at, width);
    test_util::bytes::set_uint_at(bytes, at, width, total - 1);
    fields.restamp(bytes);
}, None)]
#[case::repeated_child(2000, |bytes: &mut Vec<u8>, info: &LinkInfoMessage| {
    let fields = RootChildFields::parse(bytes, info);
    let first = test_util::bytes::uint_at(bytes, fields.children, 8);
    test_util::bytes::set_uint_at(bytes, fields.children + fields.pointer_size, 8, first);
    fields.restamp(bytes);
}, None)]
fn dense_inspection_rejects_inconsistent_index_metadata(
    #[case] count: usize,
    #[case] change: fn(&mut Vec<u8>, &LinkInfoMessage),
    #[case] reason: Option<&str>,
) {
    let (mut bytes, region) = fixture(
        if count == 1 {
            one_link_storage()
        } else {
            multilevel_storage(count)
        },
        true,
    );
    let (_, start, end) = find_message(&region, MessageType::LINK_INFO);
    let info = LinkInfoMessage::decode_prefix(&region[start..end], OffsetWidth::Eight)
        .unwrap()
        .into_value();
    change(&mut bytes, &info);
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(bytes),
            ImageFormat::new(widths(), addresses()),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    match reason {
        Some(reason) => assert!(
            matches!(error, Error::EditUnsupported(message) if message == reason),
            "{error:?}"
        ),
        None => assert!(
            matches!(error, Error::Format(FormatError::InvalidBTreeV2Signature)),
            "{error:?}"
        ),
    }
}

#[test]
fn dense_group_inspector_reports_reserved_bits_in_managed_heap_ids() {
    let (mut bytes, region) = fixture(one_link_storage(), true);
    let (_, start, end) = find_message(&region, MessageType::LINK_INFO);
    let info = LinkInfoMessage::decode_prefix(&region[start..end], OffsetWidth::Eight)
        .unwrap()
        .into_value();
    let at = name_leaf(&bytes, &info);
    bytes[at + btree_v2::NODE_PREFIX + size_of::<u32>()] |= RESERVED_HEAP_ID_BIT;
    update_checksum(&mut bytes, at, usize::from(btree_v2::LINK_NAME_RECORD_SIZE));
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(bytes),
            ImageFormat::new(widths(), addresses()),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::InvalidFractalHeapIdFlags(RESERVED_HEAP_ID_BIT)
    );
}

// "Fractal Heap" in the format specification, version 4.0, defines the version 0 tiny ID
// prefix and reserves bits 0 through 3 of a managed ID prefix.
const TINY_HEAP_ID_PREFIX: u8 = 0x20;
const RESERVED_HEAP_ID_BIT: u8 = 0x01;

#[rstest]
#[case::duplicate_info(|region: &mut OhRegion| region.push_fixture_message(MessageType::LINK_INFO, &crate::file_writer::compact_link_info(OffsetWidth::Eight).to_bytes().unwrap()), "a group has repeated link-info messages")]
#[case::duplicate_group_info(|region: &mut OhRegion| region.push_fixture_message(MessageType::GROUP_INFO, &[0, 0]), "a group has repeated group-info messages")]
#[case::symbol_table(|region: &mut OhRegion| region.push_fixture_message(MessageType::SYMBOL_TABLE, &[0; 16]), "a group mixes symbol-table storage with modern link storage")]
#[case::group_info_flags(|region: &mut OhRegion| {
    let (_, body, _) = find_message(region, MessageType::GROUP_INFO);
    region.bytes_mut()[body + 1] = 0x80;
}, "a group's group-info message uses an unsupported encoding")]
#[case::link_info_flags(|region: &mut OhRegion| {
    let (_, body, _) = find_message(region, MessageType::LINK_INFO);
    region.bytes_mut()[body + 1] |= 0x80;
}, "a group's links or link-info metadata cannot be reproduced")]
#[case::duplicate_name(|region: &mut OhRegion| {
    let (_, body, end) = find_message(region, MessageType::LINK);
    let bytes = region[body..end].to_vec();
    region.push_fixture_message(MessageType::LINK, &bytes);
}, "a group's links or link-info metadata cannot be reproduced")]
#[case::creation_counter(|region: &mut OhRegion| {
    let (_, body, _) = find_message(region, MessageType::LINK_INFO);
    region.bytes_mut()[body + 2..body + 10].copy_from_slice(&0u64.to_le_bytes());
}, "a group's links or link-info metadata cannot be reproduced")]
fn compact_inspection_rejects_inconsistent_metadata(
    #[case] change: fn(&mut OhRegion),
    #[case] reason: &str,
) {
    let (bytes, mut region) = fixture(one_link_storage(), false);
    change(&mut region);
    let error = group_links::inspect(
        &OpenedSource::from_source(
            &BytesSource::new(bytes),
            ImageFormat::new(widths(), addresses()),
        ),
        widths(),
        &region,
    )
    .unwrap_err();
    assert!(
        matches!(error, Error::EditUnsupported(message) if message == reason),
        "{error:?}"
    );
}

#[test]
fn bounded_dense_mutation_preserves_existing_children() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense.h5");
    let mut builder = FileBuilder::new();
    for index in 0..12 {
        builder
            .create_group_with(&format!("group_{index}"), |_| Ok(()))
            .unwrap();
    }
    builder.write(&path).unwrap();
    let mut engine = super::common::open_bounded_session(&path);
    let address = engine
        .address_map()
        .to_physical(engine.superblock().root_group_address())
        .unwrap();
    let chunks = crate::edit::object_header::read_header_chunks(
        &engine.image(),
        address,
        engine.address_map(),
        engine.widths(),
    )
    .unwrap();
    let region = chunks.to_region(engine.widths()).unwrap();
    let links =
        crate::edit::group_links::inspect(&engine.opened_source(), engine.widths(), &region)
            .unwrap();
    assert_eq!(links.links().len(), 12);
    engine.create_group(&ObjectPathBuf::parse("added")).unwrap();
    engine.commit().unwrap();
    let address = engine
        .address_map()
        .to_physical(engine.superblock().root_group_address())
        .unwrap();
    let chunks = crate::edit::object_header::read_header_chunks(
        &engine.image(),
        address,
        engine.address_map(),
        engine.widths(),
    )
    .unwrap();
    let region = chunks.to_region(engine.widths()).unwrap();
    let links =
        crate::edit::group_links::inspect(&engine.opened_source(), engine.widths(), &region)
            .unwrap();
    assert!(links.info().fractal_heap_address().is_some());
    let mut names = links
        .links()
        .iter()
        .map(|link| link.name().to_vec())
        .collect::<Vec<_>>();
    names.sort();
    let mut expected = (0..12)
        .map(|index| format!("group_{index}").into_bytes())
        .collect::<Vec<_>>();
    expected.push(b"added".to_vec());
    expected.sort();
    assert_eq!(names, expected);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().groups().unwrap().len(), 13);
}

#[test]
fn deleting_a_replacement_character_name_rejects_invalid_utf8_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("names.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data::<i32>(&[1]);
    builder.create_dataset("�").with_data::<i32>(&[2]);
    builder.write(&path).unwrap();
    let file = File::open(&path).unwrap();
    let root = usize::try_from(file.superblock().root_group_address().get()).unwrap();
    drop(file);
    let mut original = std::fs::read(&path).unwrap();
    let prefix = ParsedObjectHeaderPrefix::parse_prefix(&original[root..]).unwrap();
    let end = root + prefix.consumed() + usize::try_from(prefix.chunk0_size()).unwrap();
    let mut pos = root + prefix.consumed();
    let mut replaced = false;
    while let Some(record) = prefix
        .prefix()
        .layout
        .next_message(&original[..end], pos)
        .unwrap()
    {
        if record.msg_type() == MessageType::LINK
            && OwnedLink::parse(record.body(), OffsetWidth::Eight)
                .unwrap()
                .name()
                == b"a"
        {
            let target = LinkMessage::hard_link_address_range(record.body(), OffsetWidth::Eight)
                .unwrap()
                .unwrap();
            let at = record.body_range().start + target.start - 1;
            assert_eq!(original[at], b'a');
            original[at] = 0xFF;
            replaced = true;
            break;
        }
        pos = record.body_range().end;
    }
    assert!(replaced);
    let checksum = hdf5_pure_format::__private::jenkins_lookup3(&original[root..end]);
    original[end..end + 4].copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(&path, &original).unwrap();
    let file = File::open_rw(&path).unwrap();
    file.root().delete("�").unwrap();
    let error = file.commit().unwrap_err();
    assert!(
        matches!(
            error,
            Error::EditUnsupported(
                "a group's link name cannot be represented by the editor's UTF-8 paths"
            )
        ),
        "{error:?}"
    );
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

struct RootChildFields {
    root: Range<usize>,
    children: usize,
    pointer_size: usize,
    record_count_size: usize,
}

impl RootChildFields {
    fn parse(bytes: &[u8], info: &LinkInfoMessage) -> Self {
        let header = BTreeV2Header::parse_at(
            bytes,
            512 + usize::try_from(info.btree_name_index_address().unwrap().get()).unwrap(),
            widths(),
        )
        .unwrap();
        assert_eq!(header.depth, 2);
        let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
        let node = layout.root().unwrap();
        let start = 512 + usize::try_from(node.address().get()).unwrap();
        let length = node.encoded_len().unwrap();
        let view = node.parse(&bytes[start..]).unwrap();
        let records = view.record_count();
        let prefix = test_util::btree::v2::NODE_PREFIX;
        let records_length = records * usize::from(header.record_size);
        let children_length = length - prefix - records_length - test_util::checksum::CHECKSUM;
        let leaf_capacity = (header.node_size
            - u32::try_from(prefix + test_util::checksum::CHECKSUM).unwrap())
            / u32::from(header.record_size);
        Self {
            root: start..start + length,
            children: start + prefix + records_length,
            pointer_size: children_length / (records + 1),
            record_count_size: usize::try_from(
                (u32::BITS - leaf_capacity.leading_zeros()).div_ceil(8),
            )
            .unwrap(),
        }
    }

    fn restamp(&self, bytes: &mut [u8]) {
        test_util::checksum::restamp(bytes, self.root.start, self.root.len());
    }
}

fn multilevel_storage(count: usize) -> GroupLinkStorage {
    let info = LinkInfoMessage::compact(
        OffsetWidth::Eight,
        Some(u64::try_from(count).unwrap() + 5),
        true,
    );
    let links = (0..count)
        .map(|index| {
            OwnedLink::new(
                format!("link_{index:04}").into_bytes(),
                CharacterSet::Ascii,
                OwnedLinkTarget::soft(b"/target".to_vec()),
                Some(u64::try_from(index).unwrap() + 3),
            )
            .unwrap()
        })
        .collect();
    GroupLinkStorage::new(&info, links).unwrap()
}

fn one_link_storage() -> GroupLinkStorage {
    let info = LinkInfoMessage::compact(OffsetWidth::Eight, Some(5), true);
    GroupLinkStorage::new(
        &info,
        vec![
            OwnedLink::new(
                b"link".to_vec(),
                CharacterSet::Ascii,
                OwnedLinkTarget::soft(b"/target".to_vec()),
                Some(3),
            )
            .unwrap(),
        ],
    )
    .unwrap()
}

fn addresses() -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::new(512))
}

fn widths() -> FormatWidths {
    FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    }
}

fn name_leaf(bytes: &[u8], info: &LinkInfoMessage) -> usize {
    let header = BTreeV2Header::parse_at(
        bytes,
        512 + usize::try_from(info.btree_name_index_address().unwrap().get()).unwrap(),
        widths(),
    )
    .unwrap();
    assert_eq!(header.depth, 0);
    512 + usize::try_from(header.root_node_address.get()).unwrap()
}

fn update_checksum(bytes: &mut [u8], at: usize, record_size: usize) {
    let checksum_at = at + 6 + record_size;
    let checksum = hdf5_pure_format::__private::jenkins_lookup3(&bytes[at..checksum_at]);
    bytes[checksum_at..checksum_at + 4].copy_from_slice(&checksum.to_le_bytes());
}

fn fixture(storage: GroupLinkStorage, dense: bool) -> (Vec<u8>, OhRegion) {
    let offset_width = storage.offset_width();
    let mut region = OhRegion::empty(
        FormatWidths {
            offsets: offset_width,
            lengths: LengthWidth::Eight,
        },
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    let mut source = vec![0xAC; 512];
    if dense {
        let image = DenseLinkPlan::new(storage, LengthWidth::Eight)
            .unwrap()
            .serialize(RelativeAddress::new(0))
            .unwrap();
        source.extend_from_slice(&image.bytes);
        region.push_fixture_message(MessageType::LINK_INFO, &image.info.to_bytes().unwrap());
    } else {
        region.push_fixture_message(MessageType::LINK_INFO, &storage.info().to_bytes().unwrap());
        for link in storage.links() {
            region.push_fixture_message(
                MessageType::LINK,
                &link.serialize(storage.offset_width()).unwrap(),
            );
        }
    }
    region.push_fixture_message(MessageType::GROUP_INFO, &[0, 3, 12, 0, 4, 0, 7, 0, 20, 0]);
    (source, region)
}

fn find_message(region: &OhRegion, wanted: MessageType) -> (usize, usize, usize) {
    let mut pos = 0;
    while let Some((kind, body, end)) = region.next_message(pos).unwrap() {
        if kind == wanted {
            return (pos, body, end);
        }
        pos = end;
    }
    panic!("missing message: {wanted:?}");
}

#[rstest]
fn replaced_dense_metadata_is_reclaimed_after_publication(
    #[values(false, true)] bounded: bool,
    #[values(None, Some(false), Some(true))] indexing: Option<bool>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reclaim.h5");
    let mut builder = FileBuilder::new();
    for index in 0..12 {
        builder
            .create_group_with(&format!("group_{index}"), |_| Ok(()))
            .unwrap();
    }
    builder
        .create_dataset("payload")
        .with_data::<i32>(&[7; 4096]);
    builder.with_file_space_settings(
        hdf5_pure_core::FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    builder.write(&path).unwrap();
    if let Some(indexed) = indexing {
        track_dense_root(&path, indexed);
    }
    let mut engine = if bounded {
        super::common::open_bounded_session(&path)
    } else {
        crate::edit::WriteEngine::open_with_locking(&path, crate::file_lock::FileLocking::Enabled)
            .unwrap()
    };
    let old_root = engine
        .address_map()
        .to_physical(engine.superblock().root_group_address())
        .unwrap();
    let chunks = crate::edit::object_header::read_header_chunks(
        &engine.image(),
        old_root,
        engine.address_map(),
        engine.widths(),
    )
    .unwrap();
    let region = chunks.to_region(engine.widths()).unwrap();
    let old_links =
        crate::edit::group_links::inspect(&engine.opened_source(), engine.widths(), &region)
            .unwrap();
    let header = engine.oh_chunk_spans(old_root).unwrap();
    let storage = engine
        .dense_group_storage_spans(&header, None, &old_links.info())
        .unwrap();
    assert!(!storage.is_empty());
    engine.create_group(&ObjectPathBuf::parse("added")).unwrap();
    engine.commit().unwrap();
    for &(range, _) in &storage {
        let stored = engine.address_map().to_stored(range.start()).unwrap();
        let required = AddressRange::new(stored, range.length()).unwrap();
        assert!(
            engine
                .space
                .reusable_sections()
                .any(|extent| extent.range().contains(required)),
            "missing span {range:?}"
        );
    }
    let first_len = engine.image().len();
    for _ in 0..6 {
        engine.delete(&ObjectPathBuf::parse("added")).unwrap();
        engine.commit().unwrap();
        engine.create_group(&ObjectPathBuf::parse("added")).unwrap();
        engine.commit().unwrap();
    }
    assert!(engine.image().len() < first_len + 32 * 1024);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().groups().unwrap().len(), 13);
    assert_eq!(
        file.dataset("payload").unwrap().read::<i32>().unwrap(),
        [7; 4096]
    );
    drop(file);
    dir.close().unwrap();
}

#[rstest]
fn dense_metadata_write_failure_preserves_the_published_tree(
    #[values(false, true)] bounded: bool,
    #[values(0, 17)] prefix: usize,
    #[values(None, Some(false), Some(true))] indexing: Option<bool>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rollback.h5");
    let mut builder = FileBuilder::new();
    for index in 0..12 {
        builder
            .create_group_with(&format!("group_{index}"), |_| Ok(()))
            .unwrap();
    }
    builder.write(&path).unwrap();
    if let Some(indexed) = indexing {
        track_dense_root(&path, indexed);
    }
    let original = std::fs::read(&path).unwrap();
    let mut engine = if bounded {
        super::common::open_bounded_session(&path)
    } else {
        crate::edit::WriteEngine::open_with_locking(&path, crate::file_lock::FileLocking::Enabled)
            .unwrap()
    };
    engine
        .set_write_buffering(crate::image::WriteBuffering::Unbuffered)
        .unwrap();
    let root = engine.superblock().root_group_address();
    let free = engine.reusable_free_sections().unwrap();
    engine.create_group(&ObjectPathBuf::parse("added")).unwrap();
    test_util::disk_log::fail_write_after(1, prefix);
    let error = engine.commit().unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected an injected I/O error, got {error:?}")
    };
    assert_eq!(error.to_string(), "injected disk write failure");
    assert_eq!(engine.superblock().root_group_address(), root);
    assert_eq!(engine.reusable_free_sections().unwrap(), free);
    drop(engine);
    let bytes = std::fs::read(&path).unwrap();
    let start = usize::try_from(root.get()).unwrap();
    assert_eq!(&bytes[start..original.len()], &original[start..]);
    let file = File::open(&path).unwrap();
    let mut names = file.root().groups().unwrap();
    names.sort();
    let mut expected = (0..12)
        .map(|index| format!("group_{index}"))
        .collect::<Vec<_>>();
    expected.sort();
    assert_eq!(names, expected);
    drop(file);
    dir.close().unwrap();
}

fn track_dense_root(path: &Path, indexed: bool) {
    let engine = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    let mut superblock = engine.superblock().clone();
    let root = engine
        .address_map()
        .to_physical(superblock.root_group_address())
        .unwrap();
    let chunks = crate::edit::object_header::read_header_chunks(
        &engine.image(),
        root,
        engine.address_map(),
        engine.widths(),
    )
    .unwrap();
    let region = chunks.to_region(engine.widths()).unwrap();
    let inspected_links =
        crate::edit::group_links::inspect(&engine.opened_source(), engine.widths(), &region)
            .unwrap();
    drop(engine);
    let links = inspected_links
        .links()
        .iter()
        .enumerate()
        .map(|(index, link)| {
            OwnedLink::new(
                link.name().to_vec(),
                link.charset(),
                link.target().clone(),
                Some(u64::try_from(index).unwrap()),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let info = LinkInfoMessage::compact(
        OffsetWidth::Eight,
        Some(u64::try_from(links.len()).unwrap()),
        indexed,
    );
    let storage = GroupLinkStorage::new(&info, links).unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    let plan = DenseLinkPlan::new(storage, LengthWidth::Eight).unwrap();
    let image = plan
        .serialize(RelativeAddress::new(u64::try_from(bytes.len()).unwrap()))
        .unwrap();
    bytes.extend_from_slice(&image.bytes);
    let splice = region
        .splice_first(MessageType::LINK_INFO)
        .unwrap()
        .unwrap();
    let region = region.with_bytes(splice.replace_typed_body(image.info).unwrap());
    let header = crate::edit::object_header::build_v2_object_header(&region).unwrap();
    superblock.set_root_group_address(RelativeAddress::new(u64::try_from(bytes.len()).unwrap()));
    bytes.extend_from_slice(&header);
    superblock.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let header = hdf5_pure_format::__private::write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[..header.len()].copy_from_slice(&header);
    std::fs::write(path, bytes).unwrap();
}
