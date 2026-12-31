use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::{
    BaseAddress, CharacterSet, FormatError, LengthWidth, LinkTarget as CoreLinkTarget, MessageType,
    OffsetWidth, PhysicalAddress, RelativeAddress, Superblock, UserLinkKind,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTREE_V2_LINK_NAME;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2LinkNameIndex;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeaderLocator;
use hdf5_pure_format::__private::GroupLinkStorage;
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
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::btree::v2 as btree_v2;
use test_util::link_message;
use test_util::local_heap;
use test_util::object_header as test_object_header;
use test_util::symbol_table;
use test_util::widths::Widths;
use test_util_io::{NonResidentBytes, ObservedReadAt};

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

#[rstest]
fn find_group_link_delegates_v1_symbol_table_links_with_exact_bytes(
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let target_address = 0x9000_u64;
    let mut image = test_util::image::Image::starting_with(&[0u8; 64]);
    let heap_header_addr = image.as_bytes().len().to_u64();
    let heap_data_addr = heap_header_addr + local_heap::header_len(Widths::EIGHT).to_u64();
    let mut heap = local_heap::Segment::of_names(
        heap_data_addr,
        &["", "hard", "raw_a", "raw_\u{FFFD}", "soft_a", "/target/a"],
    );
    let hard_offset = heap.offset_of(1);
    let raw_offset = heap.offset_of(2);
    let replacement_offset = heap.offset_of(3);
    let soft_name_offset = heap.offset_of(4);
    let soft_target_offset = heap.offset_of(5);
    heap.bytes[raw_offset.to_usize().unwrap() + 4] = 0xff;
    heap.bytes[soft_name_offset.to_usize().unwrap() + 5] = 0xfe;
    heap.bytes[soft_target_offset.to_usize().unwrap() + 8] = 0x80;
    image.append(&heap.header(Widths::EIGHT));
    image.append(&heap.bytes);

    let mut soft_scratch = [0u8; symbol_table::SCRATCH_PAD];
    soft_scratch[..4].copy_from_slice(&u32::try_from(soft_target_offset).unwrap().to_le_bytes());
    let mut entries = [
        (
            b"hard".as_slice(),
            symbol_table::Entry::new(hard_offset, target_address),
        ),
        (
            b"raw_\xff".as_slice(),
            symbol_table::Entry::new(raw_offset, target_address + 0x100),
        ),
        (
            "raw_\u{FFFD}".as_bytes(),
            symbol_table::Entry::new(replacement_offset, target_address + 0x200),
        ),
        (
            b"soft_\xfe".as_slice(),
            symbol_table::Entry {
                link_name_offset: soft_name_offset,
                header_address: u64::MAX,
                cache_type: symbol_table::SYMBOLIC_LINK,
                scratch_pad: soft_scratch,
            },
        ),
    ];
    entries.sort_by_key(|(left, _)| *left);
    let snod_entries: Vec<_> = entries.iter().map(|(_, entry)| *entry).collect();
    let snod = symbol_table::node(&snod_entries, Widths::EIGHT);

    let snod_addr = image.append(&snod).to_u64();
    let btree_bytes = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[0, snod_entries.last().unwrap().link_name_offset],
        &[snod_addr],
        Widths::EIGHT,
    );
    let btree_addr = image.append(&btree_bytes).to_u64();
    let mut symtab_body = Vec::with_capacity(16);
    symtab_body.extend_from_slice(&btree_addr.to_le_bytes());
    symtab_body.extend_from_slice(&heap_header_addr.to_le_bytes());
    let header_bytes = test_object_header::v2::Header::new()
        .message(test_object_header::Message::new(
            test_object_header::MessageType::SYMBOL_TABLE,
            &symtab_body,
        ))
        .build();
    let header_addr = image.append(&header_bytes);
    let stored_image = image.build();

    let mut physical_bytes = vec![0u8; base.to_usize().unwrap()];
    physical_bytes.extend_from_slice(&stored_image);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let header = object_header::parse(
        &physical_bytes,
        AccessMode::ReadOnly,
        base.to_usize().unwrap() + header_addr,
        FormatWidths::EIGHT,
    )
    .unwrap();
    let k = NonZeroU16::new(4);
    let observed =
        ObservedReadAt::new(NonResidentBytes::new(&physical_bytes).with_owned_metadata());
    let lookup = |name: &[u8]| {
        if resident {
            find_group_link_from_bytes(
                PhysicalBytes::new(&physical_bytes, addresses),
                AccessMode::ReadOnly,
                &header,
                FormatWidths::EIGHT,
                k,
                name,
            )
        } else {
            let view = PhysicalView::with_format(
                &observed,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            );
            find_group_link(view, AccessMode::ReadOnly, &header, k, name)
        }
    };

    let hard = lookup(b"hard").unwrap().unwrap();
    assert_eq!(hard.name().as_bytes(), b"hard");
    assert_eq!(hard.target(), &CoreLinkTarget::Hard);
    assert_eq!(hard.creation_order(), None);
    assert_eq!(hard.charset(), CharacterSet::Ascii);

    let raw = lookup(b"raw_\xff").unwrap().unwrap();
    assert_eq!(raw.name().as_bytes(), b"raw_\xff");
    assert_eq!(raw.target(), &CoreLinkTarget::Hard);

    let replacement = lookup("raw_\u{FFFD}".as_bytes()).unwrap().unwrap();
    assert_eq!(replacement.name().as_bytes(), "raw_\u{FFFD}".as_bytes());
    assert_eq!(replacement.target(), &CoreLinkTarget::Hard);

    let soft = lookup(b"soft_\xfe").unwrap().unwrap();
    assert_eq!(soft.name().as_bytes(), b"soft_\xfe");
    let CoreLinkTarget::Soft(soft_target) = soft.target() else {
        panic!("expected soft link, got {:?}", soft.target());
    };
    assert_eq!(soft_target.as_bytes(), b"/target/\x80");

    assert_eq!(lookup(b"missing").unwrap(), None);
    assert_eq!(lookup(b"raw_\xfe").unwrap(), None);
    assert!(observed.reads().iter().all(|&(offset, len)| {
        let end = offset + len.to_u64();
        end <= base + stored_image.len().to_u64()
    }));
}

#[rstest]
fn find_group_link_compact_v2_matches_exact_bytes_across_all_link_kinds(
    #[values(false, true)] resident: bool,
) {
    let target_address = 0x9000_u64;
    let hard_body = link_message::HardLink::new("hard", target_address)
        .creation_order(1)
        .build(Widths::EIGHT);
    let raw_body = link_message::HardLink::from_bytes(b"raw_\xff", target_address + 0x100)
        .creation_order(2)
        .build(Widths::EIGHT);
    let soft_body = OwnedLink::new(
        b"soft_\xfe".to_vec(),
        CharacterSet::Utf8,
        OwnedLinkTarget::soft(b"/dir/\xff/leaf".to_vec()),
        Some(3),
    )
    .unwrap()
    .serialize(OffsetWidth::Eight)
    .unwrap();
    let external_body =
        link_message::SymbolicLink::external_bytes("ext", b"file_\xff.h5", b"/obj/\xfe")
            .creation_order(4)
            .build();
    let user_defined_body = link_message::UserDefinedLink::new(b"ud_\xc0", 65, b"\x00\x01\xff")
        .unwrap()
        .build();
    let mut bad_target_body = vec![1, 0x08, 2, 10];
    bad_target_body.extend_from_slice(b"bad_target");

    let header_bytes = test_object_header::v2::Header::new()
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &bad_target_body,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &hard_body,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &raw_body,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &soft_body,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &external_body,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            &user_defined_body,
        ))
        .build();
    let header =
        object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, FormatWidths::EIGHT).unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let observed = ObservedReadAt::new(NonResidentBytes::new(&header_bytes).with_owned_metadata());
    let lookup = |name: &[u8]| {
        if resident {
            find_group_link_from_bytes(
                PhysicalBytes::new(&header_bytes, addresses),
                AccessMode::ReadOnly,
                &header,
                FormatWidths::EIGHT,
                None,
                name,
            )
        } else {
            let view = PhysicalView::with_format(
                &observed,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            );
            find_group_link(view, AccessMode::ReadOnly, &header, None, name)
        }
    };

    let hard = lookup(b"hard").unwrap().unwrap();
    assert_eq!(hard.name().as_bytes(), b"hard");
    assert_eq!(hard.target(), &CoreLinkTarget::Hard);
    assert_eq!(hard.creation_order(), Some(1));
    assert_eq!(hard.charset(), CharacterSet::Ascii);

    let raw = lookup(b"raw_\xff").unwrap().unwrap();
    assert_eq!(raw.name().as_bytes(), b"raw_\xff");
    assert_eq!(raw.creation_order(), Some(2));
    assert_eq!(lookup("raw_\u{FFFD}".as_bytes()).unwrap(), None);

    let soft = lookup(b"soft_\xfe").unwrap().unwrap();
    assert_eq!(soft.name().as_bytes(), b"soft_\xfe");
    let CoreLinkTarget::Soft(soft_target) = soft.target() else {
        panic!("expected soft link, got {:?}", soft.target());
    };
    assert_eq!(soft_target.as_bytes(), b"/dir/\xff/leaf");
    assert_eq!(soft.creation_order(), Some(3));
    assert_eq!(soft.charset(), CharacterSet::Utf8);

    let external = lookup(b"ext").unwrap().unwrap();
    let CoreLinkTarget::External(external_target) = external.target() else {
        panic!("expected external link, got {:?}", external.target());
    };
    assert_eq!(external_target.filename_bytes(), b"file_\xff.h5");
    assert_eq!(external_target.object_path_bytes(), b"/obj/\xfe");
    assert_eq!(external.creation_order(), Some(4));

    let user_defined = lookup(b"ud_\xc0").unwrap().unwrap();
    let CoreLinkTarget::UserDefined(ud_target) = user_defined.target() else {
        panic!(
            "expected user-defined link, got {:?}",
            user_defined.target()
        );
    };
    assert_eq!(ud_target.kind(), UserLinkKind::new(65).unwrap());
    assert_eq!(ud_target.as_bytes(), b"\x00\x01\xff");
    assert_eq!(user_defined.creation_order(), None);

    assert_eq!(lookup(b"missing").unwrap(), None);
    assert_eq!(
        lookup(b"bad_target").unwrap_err(),
        FormatError::InvalidLinkType(2)
    );
    assert!(observed.reads().is_empty());
}

#[rstest]
fn find_group_link_compact_v2_rejects_malformed_prefix_in_any_position(
    #[values(false, true)] before_match: bool,
    #[values(false, true)] resident: bool,
) {
    let valid_body = link_message::HardLink::new("target", 0x1000).build(Widths::EIGHT);
    let malformed_body = [2u8, 0];
    let (first, second) = if before_match {
        (malformed_body.as_slice(), valid_body.as_slice())
    } else {
        (valid_body.as_slice(), malformed_body.as_slice())
    };
    let header_bytes = test_object_header::v2::Header::new()
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            first,
        ))
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK,
            second,
        ))
        .build();
    let header =
        object_header::parse(&header_bytes, AccessMode::ReadOnly, 0, FormatWidths::EIGHT).unwrap();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let error = if resident {
        find_group_link_from_bytes(
            PhysicalBytes::new(&header_bytes, addresses),
            AccessMode::ReadOnly,
            &header,
            FormatWidths::EIGHT,
            None,
            b"target",
        )
    } else {
        let view = PhysicalView::with_format(
            header_bytes.as_slice(),
            ImageFormat::new(FormatWidths::EIGHT, addresses),
        );
        find_group_link(view, AccessMode::ReadOnly, &header, None, b"target")
    }
    .unwrap_err();
    assert_eq!(error, FormatError::InvalidLinkVersion(2));
}

#[rstest]
fn find_group_link_dense_v2_matches_exact_bytes_in_logarithmic_reads(
    #[values(0, 512)] base: u64,
    #[values(false, true)] resident: bool,
) {
    let mut links = Vec::with_capacity(64);
    for index in 0..56_u64 {
        links.push(
            OwnedLink::new(
                format!("item_{index:03}").into_bytes(),
                CharacterSet::Ascii,
                OwnedLinkTarget::Hard {
                    object_header_address: RelativeAddress::new(0x100_000 + index * 64),
                },
                Some(index),
            )
            .unwrap(),
        );
    }
    links.push(
        OwnedLink::new(
            b"raw_\xff".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x200_000),
            },
            Some(56),
        )
        .unwrap(),
    );
    links.push(
        OwnedLink::new(
            "raw_\u{FFFD}".as_bytes().to_vec(),
            CharacterSet::Utf8,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x200_100),
            },
            Some(57),
        )
        .unwrap(),
    );
    links.push(
        OwnedLink::new(
            b"soft_\xfe".to_vec(),
            CharacterSet::Utf8,
            OwnedLinkTarget::soft(b"/dir/\xff/leaf".to_vec()),
            Some(58),
        )
        .unwrap(),
    );
    links.push(
        OwnedLink::new(
            b"ext_\xc0".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::external(b"other_\xff.h5".to_vec(), b"/obj/\xfe".to_vec()),
            Some(59),
        )
        .unwrap(),
    );
    links.push(
        OwnedLink::new(
            b"only_raw_\xff".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x200_200),
            },
            Some(60),
        )
        .unwrap(),
    );
    let count = links.len().to_u64();
    let info = LinkInfoMessage::compact(OffsetWidth::Eight, Some(count), true);
    let storage = GroupLinkStorage::new(&info, links).unwrap();
    let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
    let heap_address = RelativeAddress::new(0x100);
    let dense = plan.serialize(heap_address).unwrap();
    let header_bytes = test_object_header::v2::Header::new()
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK_INFO,
            &dense.info.to_bytes().unwrap(),
        ))
        .build();
    let mut stored_bytes = vec![0u8; 0x100];
    stored_bytes.extend_from_slice(&dense.bytes);
    let header_offset = stored_bytes.len();
    stored_bytes.extend_from_slice(&header_bytes);

    let btree_addr = dense.info.btree_name_index_address().unwrap();
    let btree_header = BTreeV2Header::parse_at(
        &stored_bytes,
        btree_addr.get().to_usize().unwrap(),
        FormatWidths::EIGHT,
    )
    .unwrap();
    assert!(btree_header.depth >= 1);

    let mut physical_bytes = vec![0u8; base.to_usize().unwrap()];
    physical_bytes.extend_from_slice(&stored_bytes);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let header = object_header::parse(
        &physical_bytes,
        AccessMode::ReadOnly,
        base.to_usize().unwrap() + header_offset,
        FormatWidths::EIGHT,
    )
    .unwrap();

    let lookup = |name: &[u8]| -> (Option<hdf5_pure_core::Link>, usize) {
        if resident {
            let link = find_group_link_from_bytes(
                PhysicalBytes::new(&physical_bytes, addresses),
                AccessMode::ReadOnly,
                &header,
                FormatWidths::EIGHT,
                None,
                name,
            )
            .unwrap();
            (link, 0)
        } else {
            let observed =
                ObservedReadAt::new(NonResidentBytes::new(&physical_bytes).with_owned_metadata());
            let view = PhysicalView::with_format(
                &observed,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            );
            let link = find_group_link(view, AccessMode::ReadOnly, &header, None, name).unwrap();
            let reads = observed.reads();
            assert!(reads.iter().all(|&(offset, len)| {
                let end = offset + len.to_u64();
                end <= base + stored_bytes.len().to_u64()
            }));
            (link, reads.len())
        }
    };

    let (raw, raw_reads) = lookup(b"raw_\xff");
    let raw = raw.unwrap();
    assert_eq!(raw.name().as_bytes(), b"raw_\xff");
    assert_eq!(raw.target(), &CoreLinkTarget::Hard);
    assert_eq!(raw.creation_order(), Some(56));
    assert_eq!(raw.charset(), CharacterSet::Ascii);

    let (replacement, replacement_reads) = lookup("raw_\u{FFFD}".as_bytes());
    let replacement = replacement.unwrap();
    assert_eq!(replacement.name().as_bytes(), "raw_\u{FFFD}".as_bytes());
    assert_eq!(replacement.target(), &CoreLinkTarget::Hard);
    assert_eq!(replacement.creation_order(), Some(57));
    assert_eq!(replacement.charset(), CharacterSet::Utf8);

    let (soft, _) = lookup(b"soft_\xfe");
    let soft = soft.unwrap();
    let CoreLinkTarget::Soft(soft_target) = soft.target() else {
        panic!("expected soft link, got {:?}", soft.target());
    };
    assert_eq!(soft_target.as_bytes(), b"/dir/\xff/leaf");
    assert_eq!(soft.creation_order(), Some(58));
    assert_eq!(soft.charset(), CharacterSet::Utf8);

    let (external, _) = lookup(b"ext_\xc0");
    let external = external.unwrap();
    let CoreLinkTarget::External(external_target) = external.target() else {
        panic!("expected external link, got {:?}", external.target());
    };
    assert_eq!(external_target.filename_bytes(), b"other_\xff.h5");
    assert_eq!(external_target.object_path_bytes(), b"/obj/\xfe");
    assert_eq!(external.creation_order(), Some(59));

    let (only_raw, _) = lookup(b"only_raw_\xff");
    assert_eq!(only_raw.unwrap().name().as_bytes(), b"only_raw_\xff");
    let (missing_replacement, absent_replacement_reads) = lookup("only_raw_\u{FFFD}".as_bytes());
    assert_eq!(missing_replacement, None);
    let (missing_raw, _) = lookup(b"raw_\xfe");
    assert_eq!(missing_raw, None);

    if !resident {
        let max_logarithmic_reads = usize::from(btree_header.depth) + 8;
        assert!(
            raw_reads <= max_logarithmic_reads,
            "expected O(log N) reads for raw lookup, got {raw_reads}"
        );
        assert!(
            replacement_reads <= max_logarithmic_reads,
            "expected O(log N) reads for U+FFFD lookup, got {replacement_reads}"
        );
        assert!(
            absent_replacement_reads <= max_logarithmic_reads,
            "expected O(log N) reads for absent U+FFFD lookup, got {absent_replacement_reads}"
        );
    }
}

#[rstest]
fn find_group_link_dense_v2_preserves_user_defined_link(#[values(false, true)] resident: bool) {
    let name = b"ud_\xfe";
    let payload = b"\x01\x02\x00\xff";
    let body = link_message::UserDefinedLink::new(name, 65, payload)
        .unwrap()
        .build();
    let (mut bytes, info_bytes) = link_message::dense_storage(name, &body);
    let header_bytes = test_object_header::v2::Header::new()
        .message(test_object_header::Message::new(
            test_object_header::MessageType::LINK_INFO,
            &info_bytes,
        ))
        .build();
    let header_offset = bytes.len();
    bytes.extend_from_slice(&header_bytes);
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let header = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        header_offset,
        FormatWidths::EIGHT,
    )
    .unwrap();
    let lookup = |target: &[u8]| {
        if resident {
            find_group_link_from_bytes(
                PhysicalBytes::new(&bytes, addresses),
                AccessMode::ReadOnly,
                &header,
                FormatWidths::EIGHT,
                None,
                target,
            )
            .unwrap()
        } else {
            let view = PhysicalView::with_format(
                bytes.as_slice(),
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            );
            find_group_link(view, AccessMode::ReadOnly, &header, None, target).unwrap()
        }
    };

    let link = lookup(name).unwrap();
    assert_eq!(link.name().as_bytes(), name);
    let CoreLinkTarget::UserDefined(ud) = link.target() else {
        panic!("expected user-defined link, got {:?}", link.target());
    };
    assert_eq!(ud.kind(), UserLinkKind::new(65).unwrap());
    assert_eq!(ud.as_bytes(), payload);
    assert_eq!(lookup(b"absent"), None);
}

#[rstest]
fn find_group_link_rejects_non_group_header_and_missing_dense_name_index(
    #[values(false, true)] resident: bool,
) {
    let (image, mut header, info, widths) = dense_image();
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);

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

    let missing_index_error = if resident {
        find_group_link_from_bytes(
            PhysicalBytes::new(&image, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            b"dataset_000",
        )
    } else {
        let view = PhysicalView::with_format(image.as_slice(), ImageFormat::new(widths, addresses));
        find_group_link(view, AccessMode::ReadOnly, &header, None, b"dataset_000")
    }
    .unwrap_err();
    assert_eq!(missing_index_error, FormatError::MissingDenseLinkNameIndex);

    header.messages.clear();
    let not_a_group_error = if resident {
        find_group_link_from_bytes(
            PhysicalBytes::new(&image, addresses),
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            b"dataset_000",
        )
    } else {
        let view = PhysicalView::with_format(image.as_slice(), ImageFormat::new(widths, addresses));
        find_group_link(view, AccessMode::ReadOnly, &header, None, b"dataset_000")
    }
    .unwrap_err();
    assert_eq!(not_a_group_error, FormatError::ObjectHeaderNotAGroup);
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
