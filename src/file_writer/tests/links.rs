use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{
    CharacterSet, FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy, LengthWidth,
    MessageType, OffsetWidth, StoredAddress, UserblockSize,
};
use hdf5_pure_format::__private::{
    BTreeV2Header, FormatWidths, FractalHeapHeader, GroupInfo, LinkMessage, LinkTarget, Narrow,
};
use rstest::rstest;
use test_util::object_header::Message as FixtureMessage;
use test_util::object_header::MessageType as FixtureType;
use test_util::object_header::v2::Header;
use test_util::widths::Widths;

use super::super::*;
use super::support::{self, SparseWriter};
use crate::File;
use crate::access_mode::AccessMode;
use crate::address::AddressMap;
use crate::group::v2 as group_v2;
use crate::link_info::LinkInfoMessage;
use crate::object_path::ObjectPath;
use crate::source::PhysicalBytes;

#[test]
fn compact_group_writer_emits_prepared_links_in_record_order() {
    use test_util::link_message::{HardLink, SymbolicLink};

    let widths = FormatWidths {
        offsets: OffsetWidth::Two,
        lengths: LengthWidth::Eight,
    };
    let hard = make_link("child", StoredAddress::new(0x1234));
    let soft = LinkMessage {
        name: "ref".into(),
        link_target: LinkTarget::soft("/child".into()),
        creation_order: None,
        charset: CharacterSet::Ascii,
    };
    let bytes = build_group_oh(widths, &[hard, soft], &[], None, None, GroupInfo::DEFAULT).unwrap();
    let expected = Header::new()
        .message(FixtureMessage::new(
            FixtureType::LINK_INFO,
            &[0, 0, 0xff, 0xff, 0xff, 0xff],
        ))
        .message(FixtureMessage::new(FixtureType::GROUP_INFO, &[0, 0]))
        .message(FixtureMessage::new(
            FixtureType::LINK,
            &HardLink::new("child", 0x1234).build(Widths::new(2, 8)),
        ))
        .message(FixtureMessage::new(
            FixtureType::LINK,
            &SymbolicLink::soft("ref", "/child").build(),
        ))
        .build();
    assert_eq!(bytes, expected);
}

#[rstest]
#[case::empty(0)]
#[case::below_threshold(MAX_COMPACT_LINKS - 1)]
#[case::at_threshold(MAX_COMPACT_LINKS)]
#[case::above_threshold(MAX_COMPACT_LINKS + 1)]
#[case::multiple_blocks(100)]
#[case::multiple_levels(2_000)]
fn group_link_representation_matches_child_count(
    #[case] count: usize,
    #[values(false, true)] nested: bool,
    #[values(
        None,
        Some(FileSpaceStrategy::None),
        Some(FileSpaceStrategy::Aggr),
        Some(FileSpaceStrategy::FsmAggr),
        Some(FileSpaceStrategy::Page)
    )]
    strategy: Option<FileSpaceStrategy>,
    #[values(0, 4_096)] userblock: u64,
) {
    let bytes = link_writer(count, nested, strategy, userblock)
        .finish()
        .unwrap();
    let sb = crate::superblock::read(bytes.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(sb.eof_address, bytes.len().to_u64());
    let path = if nested { "parent/group" } else { "/" };
    let address = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address)),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path),
    )
    .unwrap();
    let header = crate::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        address.to_usize().unwrap(),
        WIDTHS,
    )
    .unwrap();
    let info = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::LINK_INFO)
        .unwrap()
        .1
        .decode::<LinkInfoMessage>(OFFSET_WIDTH)
        .unwrap()
        .into_value();
    let dense = count > MAX_COMPACT_LINKS;
    assert_eq!(info.fractal_heap_address().is_some(), dense);
    assert_eq!(info.btree_name_index_address().is_some(), dense);
    assert_eq!(info.max_creation_order(), None);
    assert!(!info.indexes_creation_order());
    assert_eq!(
        header
            .messages
            .iter()
            .filter(|message| message.msg_type == MessageType::LINK)
            .count(),
        if dense { 0 } else { count }
    );
    assert_eq!(
        header
            .messages
            .iter()
            .find(|message| message.msg_type == MessageType::GROUP_INFO)
            .unwrap()
            .data,
        DEFAULT_GROUP_INFO
    );
    if count >= 100 {
        let heap = FractalHeapHeader::parse_at(
            &bytes,
            (info.fractal_heap_address().unwrap().get() + userblock)
                .to_usize()
                .unwrap(),
            WIDTHS,
        )
        .unwrap();
        assert!(heap.current_rows_in_root_indirect_block > 0);
        assert_eq!(heap.managed_objects_count, count.to_u64());
    }
    if count == 2_000 {
        let index = BTreeV2Header::parse_at(
            &bytes,
            (info.btree_name_index_address().unwrap().get() + userblock)
                .to_usize()
                .unwrap(),
            WIDTHS,
        )
        .unwrap();
        assert!(index.depth >= 2, "{index:?}");
    }
    let file = File::from_bytes(bytes).unwrap();
    for index in 0..count {
        let child = format!("{path}/data_{index:04}_λ");
        assert_eq!(
            file.dataset(&child).unwrap().read_i32().unwrap(),
            [i32::try_from(index).unwrap(), 17]
        );
    }
}

#[rstest]
#[case::root(false)]
#[case::nested(true)]
fn dense_link_addresses_exceed_four_gibibytes(#[case] nested: bool) {
    let mut writer = link_writer(9, nested, Some(FileSpaceStrategy::Page), 0);
    writer.with_file_space_settings(
        FileSpaceSettings::new(FileSpaceStrategy::Page).with_page_size(FileSpacePageSize::MAX),
    );
    for name in ["first", "second", "third"] {
        writer.set_root_attr(name, support::unshared_string(name));
    }
    let mut output = SparseWriter {
        position: 0,
        chunks: Vec::new(),
    };
    writer.finish_to_writer(&mut output).unwrap();
    let superblock = crate::superblock::read(output.chunks[0].1.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(superblock.root_group_address.get(), 1u64 << 32);
    assert_eq!(superblock.eof_address, output.position);
    let (_, bytes) = output
        .chunks
        .iter()
        .find(|(_, bytes)| bytes.starts_with(FRACTAL_HEAP_SIGNATURE))
        .unwrap();
    let heap = FractalHeapHeader::parse_at(bytes, 0, WIDTHS).unwrap();
    assert!(heap.root_block_address.get() > u64::from(u32::MAX));
    assert_eq!(heap.managed_objects_count, 9);
    assert!(
        output
            .chunks
            .iter()
            .filter(|(position, _)| *position >= 1u64 << 32)
            .all(|(position, bytes)| position + bytes.len().to_u64() <= output.position)
    );
}

fn link_writer(
    count: usize,
    nested: bool,
    strategy: Option<FileSpaceStrategy>,
    userblock: u64,
) -> FileWriter {
    let mut writer = FileWriter::new();
    if let Some(strategy) = strategy {
        writer.with_file_space_settings(FileSpaceSettings::new(strategy).with_persistence(
            matches!(
                strategy,
                FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page
            ),
        ));
    }
    if userblock != 0 {
        writer.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    let mut group = writer.create_group("group");
    for index in 0..count {
        let link_name = format!("data_{index:04}_λ");
        let data = [i32::try_from(index).unwrap(), 17];
        if nested {
            group.create_dataset(&link_name).with_i32_data(&data);
        } else {
            writer.create_dataset(&link_name).with_i32_data(&data);
        }
    }
    if nested {
        let mut parent = writer.create_group("parent");
        parent.add_group(group.finish());
        writer.add_group(parent.finish());
    }
    writer
}

// `H5G_CRT_GINFO_MAX_COMPACT` in `H5Gprivate.h`, HDF5 2.2.0, is the default compact link limit.
const MAX_COMPACT_LINKS: usize = 8;
// "Fractal Heap" in format specification, version 4.0, defines the heap header signature.
const FRACTAL_HEAP_SIGNATURE: &[u8] = b"FRHP";
// "The Group Info Message" in format specification, version 4.0, defines version zero
// and flags zero for Group Info messages with default phase-change and entry settings.
const DEFAULT_GROUP_INFO: [u8; 2] = [0, 0];
