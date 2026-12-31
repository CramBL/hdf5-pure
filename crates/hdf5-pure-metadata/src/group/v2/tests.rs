use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::{
    BaseAddress, CharacterSet, FormatError, LengthWidth, MessageType, OffsetWidth, PhysicalAddress,
    RelativeAddress, Superblock,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTREE_V2_LINK_NAME;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2LinkNameIndex;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeaderLocator;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkCreationOrderIndex;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::widths::Widths;

use super::resolve;
use super::*;
use crate::address::{AddressMap, ImageFormat};
use crate::fractal_heap::{self, HeapSource};
use crate::object_header;
use crate::object_path::{ObjectPath, ObjectPathBuf, PathComponent, SoftLinkPath};
use crate::superblock;
use crate::view::{PhysicalBytes, PhysicalView};

#[test]
fn group_reading_rejects_reserved_link_info_flags() {
    let widths = FormatWidths::from_sizes(2, 8).unwrap();
    let body = [0, 0x80, 0xff, 0xff, 0xff, 0xff];
    let bytes = test_util::object_header::v2::Header::new()
        .message(test_util::object_header::Message::new(
            test_util::object_header::MessageType::LINK_INFO,
            &body,
        ))
        .build();
    let header = object_header::parse(&bytes, AccessMode::ReadOnly, 0, widths).unwrap();
    assert_eq!(
        resolve::find_link_info(&header, widths.offsets).unwrap_err(),
        FormatError::InvalidLinkInfoFlags(0x80),
    );
}

#[rstest]
#[case::present(true)]
#[case::absent(false)]
fn indexed_hash_collisions_compare_names_before_link_targets(#[case] present: bool) {
    let names = ["k155448", "k69209"];
    let hash = format::jenkins_lookup3(names[0].as_bytes());
    assert_eq!(hash, format::jenkins_lookup3(names[1].as_bytes()));
    let hard = LinkMessage {
        name: names[0].into(),
        link_target: LinkTarget::Hard {
            object_header_address: RelativeAddress::new(42),
        },
        creation_order: None,
        charset: CharacterSet::Ascii,
    }
    .serialize(OffsetWidth::Eight)
    .unwrap();
    let mut soft = LinkMessage {
        name: names[1].into(),
        link_target: LinkTarget::soft("x".into()),
        creation_order: None,
        charset: CharacterSet::Ascii,
    }
    .serialize(OffsetWidth::Eight)
    .unwrap();
    *soft.last_mut().unwrap() = 0xff;
    let records: Vec<_> = (usize::from(!present)..2)
        .map(|index| {
            let mut record = hash.to_le_bytes().to_vec();
            record.push(u8::try_from(index).unwrap());
            record
        })
        .collect();
    let node = btree_v2::leaf(BTREE_V2_LINK_NAME, &records);
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let header = BTreeV2Header::decode_frame(
        &btree_v2::Header::new(
            BTREE_V2_LINK_NAME,
            5,
            64,
            u16::try_from(records.len()).unwrap(),
        )
        .build(Widths::EIGHT),
        widths,
    )
    .unwrap();
    let index = BTreeV2LinkNameIndex::new(&header, OffsetWidth::Eight, 1).unwrap();
    let mut bytes = vec![0; 64];
    bytes.extend_from_slice(&node);
    let stored = PhysicalView::with_format(
        bytes.as_slice(),
        ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
    )
    .stored();
    let messages = [hard, soft];
    let mut reads = Vec::new();
    let target = resolve::find_indexed_dense_link(
        &stored,
        &index,
        OffsetWidth::Eight,
        PathComponent::new(names[0]).unwrap(),
        |id| {
            reads.push(id[0]);
            Ok(messages[usize::from(id[0])].clone())
        },
    )
    .unwrap();
    assert_eq!(
        target,
        present.then_some(resolve::NamedLinkTarget::Hard(RelativeAddress::new(42)))
    );
    assert_eq!(reads, if present { vec![1, 0] } else { vec![1] });
}

#[rstest]
#[case::relative("alias/value", 3)]
#[case::absolute("absolute/value", 4)]
#[case::chain("chain/value", 3)]
#[case::group("alias", 2)]
#[case::current_group_target("alias/again/value", 3)]
fn soft_link_targets_use_relative_or_absolute_starting_groups(
    #[case] path: &str,
    #[case] expected: u64,
) {
    let result = resolve_link_path(
        0,
        1,
        &ObjectPathBuf::parse("g").unwrap(),
        &ObjectPath::parse(path).unwrap(),
        |address, name| {
            Ok(match (address, name.as_str()) {
                (1, "alias") => {
                    ChildLookup::Found(ChildTarget::Soft(SoftLinkPath::parse("target").unwrap()))
                }
                (1, "absolute") => {
                    ChildLookup::Found(ChildTarget::Soft(SoftLinkPath::parse("/target").unwrap()))
                }
                (1, "chain") => {
                    ChildLookup::Found(ChildTarget::Soft(SoftLinkPath::parse("alias").unwrap()))
                }
                (1, "target") => ChildLookup::Found(ChildTarget::Hard(PhysicalAddress::new(2))),
                (0, "target") => ChildLookup::Found(ChildTarget::Hard(PhysicalAddress::new(5))),
                (2, "value") => ChildLookup::Found(ChildTarget::Hard(PhysicalAddress::new(3))),
                (5, "value") => ChildLookup::Found(ChildTarget::Hard(PhysicalAddress::new(4))),
                (2, "again") => {
                    ChildLookup::Found(ChildTarget::Soft(SoftLinkPath::parse(".").unwrap()))
                }
                _ => ChildLookup::Absent,
            })
        },
    )
    .unwrap();
    assert_eq!(result, expected);
}

#[rstest]
#[case::self_link("loop")]
#[case::expanding_target("loop/suffix")]
fn soft_link_cycles_stop_after_a_bounded_number_of_lookups(#[case] target: &str) {
    let mut reads = 0;
    let err = resolve_link_path(
        0,
        0,
        &ObjectPathBuf::root(),
        &ObjectPath::parse("loop").unwrap(),
        |_, _| {
            reads += 1;
            Ok(ChildLookup::Found(ChildTarget::Soft(
                SoftLinkPath::parse(target).unwrap(),
            )))
        },
    )
    .unwrap_err();
    let ResolveError::Format(error) = err else {
        panic!("expected a format error, got {err:?}");
    };
    assert_eq!(
        error,
        FormatError::SoftLinkTraversalLimit {
            path: String::from("loop"),
            limit: 64
        }
    );
    assert_eq!(reads, 65);
}

#[test]
fn structure_errors_preserve_their_format_variant() {
    let expected = FormatError::MissingDenseLinkNameIndex;
    let error = resolve_link_path(
        0,
        0,
        &ObjectPathBuf::root(),
        &ObjectPath::parse("alias").unwrap(),
        |_, name| {
            if name.as_str() == "alias" {
                Ok(ChildLookup::Found(ChildTarget::Soft(
                    SoftLinkPath::parse("target").unwrap(),
                )))
            } else {
                Err(expected.clone())
            }
        },
    )
    .unwrap_err();
    let ResolveError::Format(error) = error else {
        panic!("expected format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

fn test_widths(superblock: &Superblock) -> FormatWidths {
    FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    }
}

const WIDTHS: Widths = Widths::EIGHT;
const NODE_SIZE: u64 = 512;
const RECORD_SIZE: u16 = 16;

fn place_link_name_index(
    file: &mut [u8],
    header_at: usize,
    root_at: usize,
) -> Vec<NonEmptyRange<RelativeAddress>> {
    let record = vec![0; usize::from(RECORD_SIZE)];
    let leaf = btree_v2::leaf(BTREE_V2_LINK_NAME, &[record]);
    let header = btree_v2::Header::new(
        BTREE_V2_LINK_NAME,
        RECORD_SIZE,
        u64::try_from(root_at).unwrap(),
        1,
    )
    .build(WIDTHS);
    file[header_at..header_at + header.len()].copy_from_slice(&header);
    file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);
    vec![
        NonEmptyRange::new(
            RelativeAddress::new(u64::try_from(header_at).unwrap()),
            NonZeroU64::new(u64::try_from(header.len()).unwrap()).unwrap(),
        )
        .unwrap(),
        NonEmptyRange::new(
            RelativeAddress::new(u64::try_from(root_at).unwrap()),
            NonZeroU64::new(NODE_SIZE).unwrap(),
        )
        .unwrap(),
    ]
}

#[test]
fn dense_group_storage_walk_does_not_infer_an_index_from_tracking() {
    let mut file = vec![0; 0x800];
    let expected = place_link_name_index(&mut file, 0x100, 0x200);
    let info = LinkInfoMessage::new(
        OffsetWidth::Eight,
        Some(2),
        Some(RelativeAddress::new(0x80)),
        Some(RelativeAddress::new(0x100)),
        LinkCreationOrderIndex::Absent,
    )
    .unwrap();
    let stored = PhysicalView::with_format(
        file.as_slice(),
        ImageFormat::new(
            FormatWidths::EIGHT,
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
    )
    .stored();

    let extents =
        collect_dense_group_index_storage_extents(&stored, &info, FormatWidths::EIGHT).unwrap();

    assert_eq!(extents, expected);
}

#[test]
fn dense_group_storage_walk_omits_an_undefined_indexed_creation_order_tree() {
    let mut file = vec![0; 0x800];
    let expected = place_link_name_index(&mut file, 0x100, 0x200);
    let info = LinkInfoMessage::new(
        OffsetWidth::Eight,
        Some(2),
        Some(RelativeAddress::new(0x80)),
        Some(RelativeAddress::new(0x100)),
        LinkCreationOrderIndex::Undefined,
    )
    .unwrap();
    let stored = PhysicalView::with_format(
        file.as_slice(),
        ImageFormat::new(
            FormatWidths::EIGHT,
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
    )
    .stored();

    let extents =
        collect_dense_group_index_storage_extents(&stored, &info, FormatWidths::EIGHT).unwrap();

    assert_eq!(extents, expected);
}

#[test]
fn compact_storage_link_messages() {
    let link_data = {
        let mut d = Vec::new();
        d.push(1);
        d.push(0x00);
        d.push(4);
        d.extend_from_slice(b"test");
        d.extend_from_slice(&0x1000u64.to_le_bytes());
        d
    };

    let oh = ObjectHeader {
        version: ObjectHeaderVersion::Two,
        prefix: Some(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS),
        messages: vec![
            HeaderMessage {
                msg_type: MessageType::LINK_INFO,
                size: 18,
                flags: MessageFlags::NONE,
                creation_order: None,
                data: {
                    let mut d = Vec::new();
                    d.push(0);
                    d.push(0);
                    d.extend_from_slice(&0xFFFF_FFFF_FFFF_FFFFu64.to_le_bytes());
                    d.extend_from_slice(&0xFFFF_FFFF_FFFF_FFFFu64.to_le_bytes());
                    d
                },
            },
            HeaderMessage {
                msg_type: MessageType::LINK,
                size: link_data.len(),
                flags: MessageFlags::NONE,
                creation_order: None,
                data: link_data,
            },
        ],
        reference_count: None,
        flags: 0,
        access_time: None,
        modification_time: None,
        change_time: None,
        birth_time: None,
    };

    let entries = resolve::resolve_v2_group_entries_from_bytes(
        PhysicalBytes::new(&[], AddressMap::from_effective_base(BaseAddress::new(0))),
        AccessMode::ReadOnly,
        &oh,
        FormatWidths::from_sizes(8, 8).unwrap(),
        GroupEntryProjection::Text,
    )
    .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "test");
    assert_eq!(
        entries[0].object_header_address,
        RelativeAddress::new(0x1000)
    );
}

fn header_of(messages: Vec<(MessageType, Vec<u8>)>) -> ObjectHeader {
    ObjectHeader {
        version: ObjectHeaderVersion::Two,
        prefix: Some(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS),
        messages: messages
            .into_iter()
            .map(|(msg_type, data)| HeaderMessage {
                msg_type,
                size: data.len(),
                flags: MessageFlags::NONE,
                creation_order: None,
                data,
            })
            .collect(),
        reference_count: None,
        flags: 0,
        access_time: None,
        modification_time: None,
        change_time: None,
        birth_time: None,
    }
}

fn compact_link_info() -> (MessageType, Vec<u8>) {
    let mut d = vec![0, 0];
    d.extend_from_slice(&u64::MAX.to_le_bytes());
    d.extend_from_slice(&u64::MAX.to_le_bytes());
    (MessageType::LINK_INFO, d)
}

fn dense_link_info_message() -> (MessageType, Vec<u8>) {
    let mut d = vec![0, 0];
    d.extend_from_slice(&0x1000u64.to_le_bytes());
    d.extend_from_slice(&0x2000u64.to_le_bytes());
    (MessageType::LINK_INFO, d)
}

#[test]
fn a_filtered_out_link_still_makes_the_header_a_compact_group() {
    let no_link_info = header_of(vec![]);
    assert!(
        resolve::filtered_is_group(&no_link_info, true),
        "a header whose links the filter dropped is still a group"
    );
    assert!(
        resolve::holds_compact_links(&no_link_info, OffsetWidth::Eight).unwrap(),
        "and one holding its links compactly, so the scan answers it"
    );
    assert!(
        !resolve::filtered_is_group(&no_link_info, false),
        "a header that held no link and no link info is no group of ours"
    );
}

#[test]
fn a_dense_group_is_never_scanned_for_compact_links() {
    let dense = header_of(vec![dense_link_info_message()]);
    assert!(
        resolve::filtered_is_group(&dense, true),
        "a dense group is a group, so a lookup goes on to ask the question below"
    );
    assert!(
        !resolve::holds_compact_links(&dense, OffsetWidth::Eight).unwrap(),
        "a fractal heap decides, not the presence of a link message"
    );
}

#[test]
fn scanning_compact_links_distinguishes_hard_soft_and_absent_names() {
    let mut hard = vec![1u8, 0x00, 4];
    hard.extend_from_slice(b"data");
    hard.extend_from_slice(&0x4000u64.to_le_bytes());

    let mut soft = vec![1u8, 0x08, 1, 4];
    soft.extend_from_slice(b"soft");
    soft.extend_from_slice(&4u16.to_le_bytes());
    soft.extend_from_slice(b"/abc");

    let header = header_of(vec![
        compact_link_info(),
        (MessageType::LINK, soft),
        (MessageType::LINK, hard),
    ]);

    assert_eq!(
        resolve::scan_compact_links(
            &header,
            OffsetWidth::Eight,
            PathComponent::new("data").unwrap()
        )
        .unwrap(),
        Some(resolve::NamedLinkTarget::Hard(RelativeAddress::new(0x4000)))
    );
    assert_eq!(
        resolve::scan_compact_links(
            &header,
            OffsetWidth::Eight,
            PathComponent::new("soft").unwrap()
        )
        .unwrap(),
        Some(resolve::NamedLinkTarget::Soft(String::from("/abc")))
    );
    assert_eq!(
        resolve::scan_compact_links(
            &header,
            OffsetWidth::Eight,
            PathComponent::new("absent").unwrap()
        )
        .unwrap(),
        None
    );
}

#[test]
fn path_not_found_v2() {
    let bytes = test_util::modern::v2_groups();
    let file_data = bytes.as_slice();
    let sb = superblock::read(file_data).unwrap().superblock;

    let err = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("nonexistent").unwrap(),
    )
    .unwrap_err();
    let ResolveError::Format(FormatError::PathNotFound(path)) = err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(path, "nonexistent");
}

#[rstest]
#[case::indexed("dataset_015", false)]
#[case::lossy_name("\u{fffd}ataset_015", true)]
fn dense_group_lookup_and_listing_use_the_captured_frame(
    #[case] name: &str,
    #[case] lossy_name: bool,
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let (mut image, header, info, widths) = dense_image();
    if lossy_name {
        let name_at = image
            .windows(b"dataset_015".len())
            .position(|bytes| bytes == b"dataset_015")
            .unwrap();
        image[name_at] = 0xff;
    }
    let heap_address = info.fractal_heap_address().unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let view = PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses));
    let entries = if resident {
        resolve_group_entries_from_bytes(
            PhysicalBytes::new(&physical, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            GroupEntryProjection::Text,
        )
    } else {
        resolve_group_entries(
            view,
            AccessMode::ReadOnly,
            &header,
            None,
            GroupEntryProjection::Text,
        )
    }
    .unwrap();
    let mut names: Vec<_> = entries.iter().map(|entry| entry.name.clone()).collect();
    names.sort_unstable();
    let mut expected: Vec<_> = (0..20)
        .map(|index| {
            if index == 15 && lossy_name {
                String::from(name)
            } else {
                format!("dataset_{index:03}")
            }
        })
        .collect();
    expected.sort_unstable();
    assert_eq!(names, expected);
    let target = if resident {
        resolve::find_noncompact_link_from_bytes(
            PhysicalBytes::new(&physical, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            PathComponent::new(name).unwrap(),
        )
    } else {
        resolve::find_noncompact_link(
            view,
            AccessMode::ReadOnly,
            &header,
            None,
            PathComponent::new(name).unwrap(),
        )
    }
    .unwrap();
    assert_eq!(
        target,
        Some(resolve::NamedLinkTarget::Hard(
            entries
                .iter()
                .find(|entry| entry.name == name)
                .unwrap()
                .object_header_address,
        ))
    );
    let stored = view.stored();
    let heap = HeapSource::new(&stored);
    let (_, range) =
        fractal_heap::read_header_and_range_from_source(&heap, heap_address, widths).unwrap();
    assert_eq!(range.start(), addresses.to_physical(heap_address).unwrap());
}

#[rstest]
#[case::invalid_heap(true, false, FormatError::InvalidFractalHeapSignature)]
#[case::heap_before_missing_index(true, true, FormatError::InvalidFractalHeapSignature)]
#[case::missing_index(false, true, FormatError::MissingDenseLinkNameIndex)]
#[case::invalid_index(false, false, FormatError::InvalidBTreeV2Signature)]
fn dense_group_walks_preserve_storage_error_precedence(
    #[case] invalid_heap: bool,
    #[case] missing_index: bool,
    #[case] expected: FormatError,
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let (mut image, _, mut info, widths) = dense_image();
    let heap_address = info.fractal_heap_address().unwrap();
    image[if invalid_heap {
        heap_address.get().to_usize().unwrap()
    } else {
        info.btree_name_index_address()
            .unwrap()
            .get()
            .to_usize()
            .unwrap()
    }] = 0;
    if missing_index {
        info = LinkInfoMessage::new(
            widths.offsets,
            info.max_creation_order(),
            info.fractal_heap_address(),
            None,
            info.creation_order_index(),
        )
        .unwrap();
    }
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let stored =
        PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses))
            .stored();
    let error = if resident {
        resolve::resolve_dense_entries(
            PhysicalBytes::new(&physical, addresses).stored().unwrap(),
            AccessMode::ReadOnly,
            &info,
            heap_address,
            widths,
            GroupEntryProjection::Text,
        )
    } else {
        resolve_dense_entries_from_source(
            &stored,
            AccessMode::ReadOnly,
            &info,
            heap_address,
            widths,
            GroupEntryProjection::Text,
        )
    }
    .unwrap_err();
    assert_eq!(error, expected);
}

#[rstest]
#[case::at_eof(0)]
#[case::past_eof(1)]
fn dense_group_heap_bounds_preserve_reader_errors(
    #[case] after_eof: u64,
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let (image, _, info, widths) = dense_image();
    let image_len = image.len().to_u64();
    let heap_address = RelativeAddress::new(image_len + after_eof);
    let info = LinkInfoMessage::new(
        widths.offsets,
        info.max_creation_order(),
        Some(heap_address),
        info.btree_name_index_address(),
        info.creation_order_index(),
    )
    .unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let stored =
        PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses))
            .stored();
    let prefix = FractalHeapHeaderLocator::new(
        addresses.to_physical(heap_address).unwrap(),
        widths.offsets,
        widths.lengths,
    )
    .parse_range()
    .unwrap();
    let (error, expected) = if resident {
        (
            resolve::resolve_dense_entries(
                PhysicalBytes::new(&physical, addresses).stored().unwrap(),
                AccessMode::ReadOnly,
                &info,
                heap_address,
                widths,
                GroupEntryProjection::Text,
            ),
            FormatError::InsufficientRegion {
                required_start: prefix.start().get(),
                required_length: prefix.length(),
                provided_start: base,
                provided_length: image_len,
            },
        )
    } else {
        (
            resolve_dense_entries_from_source(
                &stored,
                AccessMode::ReadOnly,
                &info,
                heap_address,
                widths,
                GroupEntryProjection::Text,
            ),
            FormatError::UnexpectedSourceEof {
                expected: prefix.end().get(),
                available: physical.len().to_u64(),
            },
        )
    };
    assert_eq!(error.unwrap_err(), expected);
}

#[rstest]
fn dense_link_lookup_rejects_a_missing_name_index(
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let (image, mut header, info, widths) = dense_image();
    let without_index = LinkInfoMessage::new(
        widths.offsets,
        info.max_creation_order(),
        info.fractal_heap_address(),
        None,
        info.creation_order_index(),
    )
    .unwrap();
    let link_info_msg = header
        .messages
        .iter_mut()
        .find(|message| message.msg_type == MessageType::LINK_INFO)
        .unwrap();
    link_info_msg.data = without_index.to_bytes().unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let view = PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses));
    let name = PathComponent::new("dataset_000").unwrap();
    let error = if resident {
        resolve::find_noncompact_link_from_bytes(
            PhysicalBytes::new(&physical, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            name,
        )
    } else {
        resolve::find_noncompact_link(view, AccessMode::ReadOnly, &header, None, name)
    }
    .unwrap_err();
    assert_eq!(error, FormatError::MissingDenseLinkNameIndex);
}

#[rstest]
fn group_entry_resolution_rejects_a_non_group_object_header(#[values(false, true)] resident: bool) {
    let (image, mut header, _, widths) = dense_image();
    header.messages.clear();
    assert!(!header.is_group());
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let view = PhysicalView::with_format(image.as_slice(), ImageFormat::new(widths, addresses));
    let error = if resident {
        resolve_group_entries_from_bytes(
            PhysicalBytes::new(&image, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            GroupEntryProjection::Text,
        )
    } else {
        resolve_group_entries(
            view,
            AccessMode::ReadOnly,
            &header,
            None,
            GroupEntryProjection::Text,
        )
    }
    .unwrap_err();
    assert_eq!(error, FormatError::ObjectHeaderNotAGroup);
}

fn dense_image() -> (Vec<u8>, ObjectHeader, LinkInfoMessage, FormatWidths) {
    let image = test_util::modern::v2_many_links();
    let sb = superblock::read(image.as_slice()).unwrap().superblock;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let header = object_header::parse(
        &image,
        AccessMode::ReadOnly,
        sb.root_group_address().get().to_usize().unwrap(),
        widths,
    )
    .unwrap();
    let info = resolve::find_link_info(&header, widths.offsets).unwrap();
    assert!(info.fractal_heap_address().is_some());
    assert!(info.btree_name_index_address().is_some());
    (image, header, info, widths)
}
