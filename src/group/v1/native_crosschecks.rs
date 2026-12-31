//! Version 1 group and chunk trees in files written by libhdf5.

#![cfg(test)]
use alloc::collections::BTreeMap;

use hdf5_pure_format::__private::{
    BTreeV1ChunkNode, BTreeV1ChunkNodeContext, BTreeV1Node, DecodePrefix as _, OwnedLink,
    OwnedLinkTarget, OwnedSymbolicLinkTarget,
};
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::temp;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::native::file;
use test_util_hdf5::native::soft_link;
use test_util_hdf5::native::soft_link::GroupFormat;
use test_util_hdf5::native::soft_link::NativeLink;
use test_util_hdf5::reader::ReadBackend;

use super::*;
use crate::PhysicalAddress;
use crate::access_mode::AccessMode;
use crate::address::{AddressMap, ImageBounds, ImageFormat, RelativeAddress};
use crate::data_layout::{ChunkIndexLayout, DataLayout};
use crate::link_message::LinkTarget;
use crate::message_type::MessageType;
use crate::object_path::PathComponent;
use crate::placed_source::PlacedSource;
use crate::source::{self, PhysicalBytes, ReadSeekSource};
use crate::superblock::{self, LocatedSuperblock};
use crate::symbol_table::SymbolTableMessage;

#[test]
fn both_readers_read_the_links_libhdf5_writes_in_a_symbol_table_group() {
    let path = temp::temp_path("symbol_table_links.h5");
    GroupFormat::SymbolTable.generate(&path);
    let (native, group_address, value_address) = {
        let file = file::libhdf5_open(&path);
        (
            soft_link::native_links(&file, "links"),
            c_object::header_address(&file, "links"),
            c_object::header_address(&file, "links/value"),
        )
    };
    let soft = |name: &str, target: &str| {
        (
            String::from(name),
            NativeLink::Soft {
                target: String::from(target),
            },
        )
    };
    assert_eq!(
        native,
        [
            soft("absolute", "/g/value"),
            soft("chain", "relative"),
            soft("dangling", "missing"),
            soft("group", "/g"),
            soft("relative", "value"),
            soft("self", "self"),
            (
                String::from("value"),
                NativeLink::Hard {
                    address: value_address,
                },
            ),
        ]
    );

    let bytes = std::fs::read(&path).unwrap();
    let LocatedSuperblock {
        address,
        superblock,
        widths,
    } = superblock::read(bytes.as_slice()).unwrap();
    let addresses = ImageBounds::reconcile(
        superblock.base_address(),
        superblock.eof_address().get(),
        address.get(),
    )
    .unwrap()
    .address_map();
    let header = crate::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(group_address).unwrap(),
        widths,
    )
    .unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::SYMBOL_TABLE)
        .unwrap();
    let table = body
        .decode::<SymbolTableMessage>(widths.offsets)
        .unwrap()
        .into_value();
    let k = group_leaf_node_k(&superblock);
    let source = ReadSeekSource::new(std::fs::File::open(&path).unwrap()).unwrap();
    let physical = PhysicalBytes::new(&bytes, addresses);
    let source = source::physical_view(&source, ImageFormat::new(widths, addresses));

    let buffered: Vec<_> = resolve_v1_group_links_from_bytes(physical, &table, widths, k)
        .unwrap()
        .into_iter()
        .map(|link| native_link(addresses, &link))
        .collect();
    let streaming: Vec<_> = resolve_v1_group_links(source, &table, k)
        .unwrap()
        .into_iter()
        .map(|link| native_link(addresses, &link))
        .collect();
    assert_eq!(buffered, native);
    assert_eq!(streaming, native);

    let value = addresses
        .to_stored(PhysicalAddress::new(value_address))
        .unwrap();
    let listed = |entries: Vec<GroupEntry>| -> Vec<(String, RelativeAddress)> {
        entries
            .into_iter()
            .map(|entry| (entry.name, entry.object_header_address))
            .collect()
    };
    let expected = vec![(String::from("value"), value)];
    assert_eq!(
        listed(resolve_v1_group_entries_from_bytes(physical, &table, widths, k).unwrap()),
        expected
    );
    assert_eq!(
        listed(group_v1::resolve_v1_group_entries(source, &table, k).unwrap()),
        expected
    );
    for (name, link) in &native {
        let expected = Some(match link {
            NativeLink::Hard { .. } => LinkTarget::Hard {
                object_header_address: value,
            },
            NativeLink::Soft { target } => LinkTarget::soft(target.clone()),
            NativeLink::External {
                filename,
                object_path,
            } => LinkTarget::external(filename.clone(), object_path.clone()),
        });
        let name = PathComponent::new(name).unwrap();
        let buffered = group_v1::find_link_from_bytes(physical, &table, widths, k, name);
        let streaming = group_v1::find_link(source, &table, k, name);
        assert_eq!([buffered, streaming], [Ok(expected.clone()), Ok(expected)]);
    }
}

#[rstest]
#[case::buffered(ReadBackend::Buffered)]
#[case::streaming(ReadBackend::Streaming)]
fn native_multilevel_group_and_chunk_trees_preserve_values(#[case] backend: ReadBackend) {
    let path = temp::temp_path("multilevel-v1-trees.h5");
    let expected: Vec<u32> = (0..512).map(|index| index * 3).collect();
    let names: Vec<_> = (0..512).map(|index| format!("item{index:04}")).collect();
    let (group_address, dataset_address) = {
        let native = file::libhdf5_create_earliest(&path);
        let dataset = native
            .new_dataset::<u32>()
            .shape([512])
            .chunk([1])
            .create("data")
            .unwrap();
        dataset.write_raw(&expected).unwrap();
        assert_eq!(dataset.read_raw::<u32>().unwrap(), expected);
        let group = native.create_group("links").unwrap();
        for name in &names {
            group.link_hard("/data", name).unwrap();
        }
        let mut listed = group.member_names().unwrap();
        listed.sort();
        assert_eq!(listed, names);
        let addresses = (
            c_object::header_address(&native, "links"),
            c_object::header_address(&native, "data"),
        );
        drop(group);
        drop(dataset);
        native.close().unwrap();
        addresses
    };
    let bytes = std::fs::read(&path).unwrap();
    let LocatedSuperblock {
        address,
        superblock,
        widths,
    } = superblock::read(bytes.as_slice()).unwrap();
    let addresses = ImageBounds::reconcile(
        superblock.base_address(),
        superblock.eof_address().get(),
        address.get(),
    )
    .unwrap()
    .address_map();
    let group_header = crate::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(group_address).unwrap(),
        widths,
    )
    .unwrap();
    let (_, body) = group_header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::SYMBOL_TABLE)
        .unwrap();
    let table = body
        .decode::<SymbolTableMessage>(widths.offsets)
        .unwrap()
        .into_value();
    let group_node = BTreeV1Node::decode_prefix(
        &bytes
            [usize::try_from(addresses.to_physical(table.btree_address).unwrap().get()).unwrap()..],
        widths,
    )
    .unwrap()
    .into_value();
    assert!(group_node.node_level > 0);
    let dataset_header = crate::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(dataset_address).unwrap(),
        widths,
    )
    .unwrap();
    let message = dataset_header
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    let layout = DataLayout::decode_prefix(&message.data, widths)
        .unwrap()
        .into_value()
        .into_layout();
    let DataLayout::Chunked {
        index: ChunkIndexLayout::BTreeV1 {
            address: Some(index),
        },
        ref chunk_dimensions,
        ..
    } = layout
    else {
        panic!("expected a version 1 chunk B-tree, got {layout:?}");
    };
    let chunk_node = BTreeV1ChunkNode::decode_prefix(
        &bytes[usize::try_from(addresses.to_physical(index).unwrap().get()).unwrap()..],
        BTreeV1ChunkNodeContext::new(widths.offsets, chunk_dimensions.len()).unwrap(),
    )
    .unwrap()
    .into_value();
    assert!(chunk_node.node_level() > 0);

    let source = PlacedSource::new(0, bytes.clone());
    let entries = group_v1::resolve_v1_group_entries(
        source.physical(widths),
        &table,
        group_leaf_node_k(&superblock),
    )
    .unwrap();
    let target = addresses
        .to_stored(PhysicalAddress::new(dataset_address))
        .unwrap();
    assert_eq!(
        entries
            .into_iter()
            .map(|entry| (entry.name, entry.object_header_address))
            .collect::<Vec<_>>(),
        names
            .iter()
            .map(|name| (name.clone(), target))
            .collect::<Vec<_>>(),
    );
    let reads = source.reads.take();
    let mut visits = BTreeMap::<u64, usize>::new();
    for &(offset, _) in &reads {
        let start = usize::try_from(offset).unwrap();
        if bytes.get(start..start + btree_v1::SIGNATURE.len()) == Some(btree_v1::SIGNATURE) {
            *visits.entry(offset).or_default() += 1;
        }
    }
    assert!(visits.len() > 1);
    for count in visits.values() {
        assert_eq!(*count, 2);
    }
    assert!(reads.len() >= 2 * visits.len() + 2);
    assert!(reads.len() <= 2 * visits.len() + 2 * names.len() + 2);

    let pure = backend.open(&path).unwrap();
    assert_eq!(pure.root().groups().unwrap(), ["links"]);
    assert_eq!(pure.root().datasets().unwrap(), ["data"]);
    let group = pure.group("links").unwrap();
    assert_eq!(group.datasets().unwrap(), names);
    assert_eq!(
        pure.dataset("data").unwrap().read::<u32>().unwrap(),
        expected
    );
    assert_eq!(
        group.dataset("item0256").unwrap().read::<u32>().unwrap(),
        expected
    );
    drop(group);
    pure.close().unwrap();
}

fn native_link(addresses: AddressMap, link: &OwnedLink) -> (String, NativeLink) {
    (
        String::from(core::str::from_utf8(link.name()).unwrap()),
        match link.target() {
            OwnedLinkTarget::Hard {
                object_header_address,
            } => NativeLink::Hard {
                address: addresses.to_physical(*object_header_address).unwrap().get(),
            },
            OwnedLinkTarget::Indirect(target) => match &**target {
                OwnedSymbolicLinkTarget::Soft { target_path } => NativeLink::Soft {
                    target: String::from(core::str::from_utf8(target_path).unwrap()),
                },
                OwnedSymbolicLinkTarget::External { .. } => {
                    panic!("symbol table groups do not store external links")
                }
            },
        },
    )
}
