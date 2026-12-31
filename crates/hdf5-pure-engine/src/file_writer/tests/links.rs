use hdf5_pure_core::{
    CharacterSet, FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy, LengthWidth,
    MessageType, OffsetWidth, RelativeAddress, UserblockSize,
};
use hdf5_pure_format::__private::{
    AccessMode, BTREE_V2_LINK_CREATION_ORDER, BTreeV2Header, FormatWidths, FractalHeapHeader,
    GroupInfo, LinkCreationOrderIndex, LinkInfoMessage, LinkMessage, LinkMessageView, LinkTarget,
};
use hdf5_pure_metadata::__private::{AddressMap, PhysicalBytes, group, object_header, superblock};
use rstest::rstest;
use test_util::object_header::Message as FixtureMessage;
use test_util::object_header::MessageType as FixtureType;
use test_util::object_header::v2::Header;
use test_util::widths::Widths;
use test_util_hdf5::file_space;

use super::super::*;
use super::support::{self, SparseWriter};
use crate::File;
use crate::object_path::ObjectPath;

#[test]
fn compact_group_writer_emits_prepared_links_in_record_order() {
    use test_util::link_message::{HardLink, SymbolicLink};

    let widths = FormatWidths {
        offsets: OffsetWidth::Two,
        lengths: LengthWidth::Eight,
    };
    let hard = make_link("child", RelativeAddress::new(0x1234));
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
#[case::empty_root_default(0, false, None, 0)]
#[case::multiple_levels_nested_default(2_000, true, None, 0)]
#[case::above_threshold_root_default_userblock(MAX_COMPACT_LINKS + 1, false, None, 4_096)]
#[case::below_threshold_nested_default_userblock(MAX_COMPACT_LINKS - 1, true, None, 4_096)]
#[case::below_threshold_root_none(MAX_COMPACT_LINKS - 1, false, Some(FileSpaceStrategy::None), 0)]
#[case::multiple_blocks_nested_none(100, true, Some(FileSpaceStrategy::None), 0)]
#[case::multiple_blocks_root_none_userblock(100, false, Some(FileSpaceStrategy::None), 4_096)]
#[case::empty_nested_none_userblock(0, true, Some(FileSpaceStrategy::None), 4_096)]
#[case::at_threshold_root_aggr(MAX_COMPACT_LINKS, false, Some(FileSpaceStrategy::Aggr), 0)]
#[case::above_threshold_nested_aggr(MAX_COMPACT_LINKS + 1, true, Some(FileSpaceStrategy::Aggr), 0)]
#[case::empty_root_aggr_userblock(0, false, Some(FileSpaceStrategy::Aggr), 4_096)]
#[case::at_threshold_nested_aggr_userblock(
    MAX_COMPACT_LINKS,
    true,
    Some(FileSpaceStrategy::Aggr),
    4_096
)]
#[case::above_threshold_root_fsm(MAX_COMPACT_LINKS + 1, false, Some(FileSpaceStrategy::FsmAggr), 0)]
#[case::at_threshold_nested_fsm(MAX_COMPACT_LINKS, true, Some(FileSpaceStrategy::FsmAggr), 0)]
#[case::below_threshold_root_fsm_userblock(MAX_COMPACT_LINKS - 1, false, Some(FileSpaceStrategy::FsmAggr), 4_096)]
#[case::multiple_blocks_nested_fsm_userblock(100, true, Some(FileSpaceStrategy::FsmAggr), 4_096)]
#[case::multiple_blocks_root_page(100, false, Some(FileSpaceStrategy::Page), 0)]
#[case::empty_nested_page(0, true, Some(FileSpaceStrategy::Page), 0)]
#[case::multiple_levels_root_page_userblock(2_000, false, Some(FileSpaceStrategy::Page), 4_096)]
#[case::above_threshold_nested_page_userblock(MAX_COMPACT_LINKS + 1, true, Some(FileSpaceStrategy::Page), 4_096)]
fn group_link_representation_matches_child_count(
    #[case] count: usize,
    #[case] nested: bool,
    #[case] strategy: Option<FileSpaceStrategy>,
    #[case] userblock: u64,
) {
    let bytes = link_writer(count, nested, strategy, userblock)
        .finish()
        .unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    assert_eq!(sb.eof_address().get(), bytes.len().to_u64());
    let path = if nested { "parent/group" } else { "/" };
    let address = group::v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let header = object_header::parse(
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
            file.dataset(&child).unwrap().read::<i32>().unwrap(),
            [i32::try_from(index).unwrap(), 17]
        );
    }
}

#[rstest]
#[case::root(false)]
#[case::nested(true)]
fn dense_link_addresses_exceed_four_gibibytes(#[case] nested: bool) {
    let mut writer = link_writer(9, nested, Some(FileSpaceStrategy::Page), 0);
    writer
        .with_file_space_settings(FileSpaceSettings::page().with_page_size(FileSpacePageSize::MAX));
    for name in ["first", "second", "third"] {
        writer
            .root_mut()
            .set_attr(name, support::unshared_string(name));
    }
    let mut output = SparseWriter {
        position: 0,
        chunks: Vec::new(),
    };
    writer.finish_to_writer(&mut output).unwrap();
    let superblock = superblock::read(output.chunks[0].1.as_slice())
        .unwrap()
        .superblock;
    assert_eq!(superblock.root_group_address().get(), 1u64 << 32);
    assert_eq!(superblock.eof_address().get(), output.position);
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

#[rstest]
#[case::empty(0)]
#[case::compact(3)]
#[case::dense(MAX_COMPACT_LINKS + 1)]
#[case::multi_block_dense(100)]
fn link_creation_order_writes_link_info_and_indexes_for_compact_and_dense_groups(
    #[case] count: usize,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    order: CreationOrder,
    #[values(false, true)] nested: bool,
) {
    let mut writer = FileWriter::new();
    if !nested {
        writer.apply_create_properties(
            &FileCreateProperties::new().with_root_group_link_creation_order(order),
        );
    }
    let mut group = GroupBuilder::new("group");
    if nested {
        group.with_link_creation_order(order);
    }
    for index in 0..count {
        let link_name = format!("entry_{:04}", count - index);
        let data = [i32::try_from(index).unwrap()];
        if nested {
            group.create_dataset(&link_name).with_data::<i32>(&data);
        } else {
            writer
                .root_mut()
                .create_dataset(&link_name)
                .with_data::<i32>(&data);
        }
    }
    if nested {
        writer.root_mut().add_group(group.finish());
    }
    let bytes = writer.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    assert_eq!(sb.eof_address().get(), bytes.len().to_u64());
    let path = if nested { "group" } else { "/" };
    let address = group::v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let header = object_header::parse(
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
    let expected_max = match order {
        CreationOrder::Untracked => None,
        CreationOrder::Tracked | CreationOrder::Indexed => Some(count.to_u64()),
    };
    assert_eq!(info.max_creation_order(), expected_max);
    assert_eq!(
        info.indexes_creation_order(),
        order == CreationOrder::Indexed
    );
    match (order, dense) {
        (CreationOrder::Untracked | CreationOrder::Tracked, _) => {
            assert_eq!(info.creation_order_index(), LinkCreationOrderIndex::Absent);
        }
        (CreationOrder::Indexed, false) => {
            assert_eq!(
                info.creation_order_index(),
                LinkCreationOrderIndex::Undefined
            );
        }
        (CreationOrder::Indexed, true) => {
            let index_address = info.creation_order_index().defined_address().unwrap();
            let btree =
                BTreeV2Header::parse_at(&bytes, index_address.get().to_usize().unwrap(), WIDTHS)
                    .unwrap();
            assert_eq!(btree.tree_type, BTREE_V2_LINK_CREATION_ORDER);
            assert_eq!(btree.total_records, count.to_u64());
        }
    }
    let inline_links: Vec<LinkMessageView<'_>> = header
        .message_bodies()
        .filter(|(message, _)| message.msg_type == MessageType::LINK)
        .map(|(_, body)| {
            body.decode::<LinkMessageView<'_>>(OFFSET_WIDTH)
                .unwrap()
                .into_value()
        })
        .collect();
    if dense {
        assert!(inline_links.is_empty());
    } else {
        assert_eq!(inline_links.len(), count);
        for (index, link) in inline_links.iter().enumerate() {
            assert_eq!(
                link.name_bytes(),
                format!("entry_{:04}", count - index).as_bytes()
            );
            let expected_order = match order {
                CreationOrder::Untracked => None,
                CreationOrder::Tracked | CreationOrder::Indexed => Some(index.to_u64()),
            };
            assert_eq!(link.creation_order(), expected_order);
        }
    }
}

#[rstest]
#[case::compact(3)]
#[case::dense(MAX_COMPACT_LINKS + 2)]
fn default_untracked_policy_matches_explicit_untracked_bytes(#[case] count: usize) {
    let build = |explicit: bool| {
        let mut writer = FileWriter::new();
        if explicit {
            writer.apply_create_properties(
                &FileCreateProperties::new()
                    .with_root_group_link_creation_order(CreationOrder::Untracked),
            );
        }
        writer.root_mut().commit_datatype("z_type", Datatype::i32());
        let mut nested = GroupBuilder::new("a_group");
        if explicit {
            nested.with_link_creation_order(CreationOrder::Untracked);
        }
        nested.commit_datatype("nested_type", Datatype::f64());
        for index in 0..count {
            nested
                .create_dataset(&format!("child_{index}"))
                .with_data::<i32>(&[i32::try_from(index).unwrap()]);
        }
        writer.root_mut().add_group(nested.finish());
        for index in 0..count {
            writer
                .root_mut()
                .create_dataset(&format!("root_{index}"))
                .with_data::<i32>(&[i32::try_from(index).unwrap()]);
        }
        writer.finish().unwrap()
    };
    assert_eq!(build(false), build(true));
}

fn link_writer(
    count: usize,
    nested: bool,
    strategy: Option<FileSpaceStrategy>,
    userblock: u64,
) -> FileWriter {
    let mut writer = FileWriter::new();
    if let Some(strategy) = strategy {
        writer.with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true)
        }));
    }
    if userblock != 0 {
        writer.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    let mut group = GroupBuilder::new("group");
    for index in 0..count {
        let link_name = format!("data_{index:04}_λ");
        let data = [i32::try_from(index).unwrap(), 17];
        if nested {
            group.create_dataset(&link_name).with_data::<i32>(&data);
        } else {
            writer
                .root_mut()
                .create_dataset(&link_name)
                .with_data::<i32>(&data);
        }
    }
    if nested {
        let mut parent = GroupBuilder::new("parent");
        parent.add_group(group.finish());
        writer.root_mut().add_group(parent.finish());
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
