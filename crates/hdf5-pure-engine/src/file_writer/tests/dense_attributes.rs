use hdf5_pure_data::__private as data_read;
use hdf5_pure_format::__private as dense_attribute_write;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeCreationOrderIndex;
use hdf5_pure_format::__private::write;
use hdf5_pure_format::__private::{DecodeFrame, Encode};
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;

use super::super::*;
use super::support;
use crate::attribute_policy;
use crate::object_path::ObjectPath;
use crate::type_builders;

#[test]
fn dense_attrs_self_roundtrip() {
    let mut fw = FileWriter::new();
    let ds = fw.create_dataset("data");
    ds.with_data::<f64>(&[1.0, 2.0, 3.0]);
    for i in 0..20 {
        ds.set_attr(&format!("attr_{i:03}"), AttrValue::F64(i as f64 * 1.5));
    }
    let bytes = fw.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("data"),
    )
    .unwrap();
    let hdr = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let attrs = attribute::extract_attributes_full_from_bytes(
        support::zero_base_bytes(&bytes),
        AccessMode::ReadOnly,
        &hdr,
        WIDTHS,
        None,
    )
    .unwrap();
    assert_eq!(attrs.len(), 20);
    for i in 0..20 {
        let attr = attrs
            .iter()
            .find(|a| a.name == format!("attr_{i:03}"))
            .unwrap();
        let v = data_read::read_as_f64(&attr.raw_data, &attr.datatype).unwrap();
        assert!((v[0] - i as f64 * 1.5).abs() < 1e-10);
    }
    assert_eq!(
        support::read_dataset_f64(&bytes, "data"),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn dense_attrs_root_group_self_roundtrip() {
    let mut fw = FileWriter::new();
    fw.create_dataset("dummy").with_data::<f64>(&[0.0]);
    for i in 0..15 {
        fw.set_root_attr(&format!("root_{i:02}"), AttrValue::F64(i as f64 * 2.0));
    }
    let bytes = fw.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let oh = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        AddressMap::from_effective_base(sb.base_address())
            .to_physical(sb.root_group_address())
            .unwrap()
            .get()
            .to_usize()
            .unwrap(),
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let attrs = attribute::extract_attributes_full_from_bytes(
        support::zero_base_bytes(&bytes),
        AccessMode::ReadOnly,
        &oh,
        WIDTHS,
        None,
    )
    .unwrap();
    assert_eq!(attrs.len(), 15);
}

#[test]
fn dense_attribute_preparation_accepts_managed_and_huge_messages() {
    let many: Vec<AttributeMessage> = (0..40)
        .map(|i| dense_attr_of_size(&format!("a{i}"), 60_000))
        .collect();
    let total: usize = many
        .iter()
        .map(|a| {
            write::AttributeBody::v3(a, crate::file_writer::WIDTHS)
                .unwrap()
                .encoded_size()
        })
        .sum();
    assert!(total > 2_000_000, "expected a multi-megabyte set");
    write::DenseAttrs::new(&many, DenseAttrCreationOrder::Untracked, []).unwrap();

    let at_limit = vec![dense_attr_of_size("edge", DENSE_ATTR_MAX_MANAGED_OBJECT)];
    write::DenseAttrs::new(&at_limit, DenseAttrCreationOrder::Untracked, []).unwrap();

    let past = vec![dense_attr_of_size(
        "edge",
        DENSE_ATTR_MAX_MANAGED_OBJECT + 1,
    )];
    write::DenseAttrs::new(&past, DenseAttrCreationOrder::Untracked, []).unwrap();
    assert_eq!(
        huge_object_count(
            &dense_attribute_write::build_dense_attrs(
                &past,
                DenseAttrCreationOrder::Untracked,
                RelativeAddress::new(0)
            )
            .unwrap()
            .blob
        ),
        1
    );
    assert_eq!(
        huge_object_count(
            &dense_attribute_write::build_dense_attrs(
                &at_limit,
                DenseAttrCreationOrder::Untracked,
                RelativeAddress::new(0)
            )
            .unwrap()
            .blob
        ),
        0
    );
}

// Sweep consecutive counts and managed/huge boundaries at multiple heap addresses.
#[test]
fn dense_attr_plan_length_matches_what_it_builds() {
    let mut shapes: Vec<(String, Vec<AttributeMessage>)> = Vec::new();

    for n in 0..=64usize {
        shapes.push((
            format!("{n} x 512B"),
            (0..n)
                .map(|i| dense_attr_of_size(&format!("a{i}"), 512))
                .collect(),
        ));
    }
    for n in [100usize, 200] {
        shapes.push((
            format!("{n} x 512B"),
            (0..n)
                .map(|i| dense_attr_of_size(&format!("a{i}"), 512))
                .collect(),
        ));
    }

    // Objects this size need a block from a row past the last direct one, so
    // the heap reaches them through nested indirect blocks.
    shapes.push((
        "40 x 60,000B".to_string(),
        (0..40)
            .map(|i| dense_attr_of_size(&format!("big{i}"), 60_000))
            .collect(),
    ));

    // The managed/huge boundary, from both sides and mixed. "One past" also
    // leaves the doubling table with no managed objects at all.
    shapes.push((
        "at the managed limit".to_string(),
        vec![dense_attr_of_size("edge", DENSE_ATTR_MAX_MANAGED_OBJECT)],
    ));
    shapes.push((
        "one past the managed limit".to_string(),
        vec![dense_attr_of_size(
            "edge",
            DENSE_ATTR_MAX_MANAGED_OBJECT + 1,
        )],
    ));
    // Managed attributes on both sides of the huge ones, so a managed object
    // that *follows* a huge one takes the heap offset its own position
    // in the managed order implies.
    let mut mixed: Vec<AttributeMessage> = (0..10)
        .map(|i| dense_attr_of_size(&format!("small{i}"), 300))
        .collect();
    mixed.push(dense_attr_of_size(
        "huge0",
        DENSE_ATTR_MAX_MANAGED_OBJECT + 1,
    ));
    mixed.push(dense_attr_of_size(
        "huge1",
        DENSE_ATTR_MAX_MANAGED_OBJECT * 4,
    ));
    mixed.extend((10..20).map(|i| dense_attr_of_size(&format!("small{i}"), 300)));
    shapes.push(("managed and huge mixed".to_string(), mixed));

    for (label, attrs) in shapes {
        let plan =
            dense_attribute_write::dense_attrs_plan(&attrs, DenseAttrCreationOrder::Untracked)
                .unwrap();
        for base in [0u64, 0x1000, 0x8000_0000].map(RelativeAddress::new) {
            let built = plan.build(base).unwrap();
            assert_eq!(
                plan.blob_len(),
                built.blob.len() as u64,
                "planned length must match the emitted heap for {label} at base {:#x}",
                base.get()
            );
        }
    }
}

#[test]
fn the_name_index_order_does_not_depend_on_insertion_order() {
    // "k155448" sorts before "k69209" and hashes the same, so an order that is
    // not fully determined by the names shows up as a difference here.
    let names = [
        "k69209", "k155448", "zeta", "alpha", "m", "beta", "gamma", "delta", "epsilon", "eta",
    ];
    let forward: Vec<AttributeMessage> = names
        .iter()
        .map(|n| type_builders::build_attr_message(n, &AttrValue::I64(1)).unwrap())
        .collect();
    let mut reversed = forward.clone();
    reversed.reverse();

    let order = name_index_order(&forward);
    assert_eq!(
        order,
        name_index_order(&reversed),
        "the index order changed with the insertion order"
    );

    // Verify the input hash collision before checking the records' positions.
    assert_eq!(
        dense_attribute_write::jenkins_lookup3(b"k69209"),
        dense_attribute_write::jenkins_lookup3(b"k155448"),
        "the fixture names no longer hash alike; pick a new colliding pair"
    );
    let at = |name: &str| {
        order
            .iter()
            .position(|n| n == name)
            .expect("every attribute is indexed")
    };
    assert_eq!(
        at("k155448") + 1,
        at("k69209"),
        "the colliding pair is not indexed in name order"
    );
}

// Check the advertised creation-order address and correspondence with name-index heap IDs.
#[test]
fn an_indexed_dense_set_emits_a_creation_order_btree() {
    const COUNT: usize = SCRAMBLE.len();
    let (attrs, creation) = scrambled_creation_order();
    let heap_address = RelativeAddress::new(0x4000);
    let built = dense_attribute_write::build_dense_attrs(&attrs, creation, heap_address).unwrap();

    let info =
        AttributeInfoMessage::decode_frame(&built.attribute_info.to_bytes().unwrap(), OFFSET_WIDTH)
            .expect("the emitted message parses");
    assert_eq!(info.max_creation_index(), Some(40), "the recorded maximum");
    let corder_addr = info
        .creation_order_index()
        .defined_address()
        .expect("an indexed set names its creation-order B-tree");

    let (at, record_size, root, nrec) = btree_header(&built.blob, 9);
    assert_eq!(
        heap_address.checked_add(at as u64).unwrap(),
        corder_addr,
        "the Attribute Info message names a different address than the tree sits at"
    );
    assert_eq!(
        record_size,
        8 + 1 + 4,
        "heap ID, message flags, creation order"
    );
    assert_eq!(nrec as usize, COUNT);

    // Creation indices are sorted independently of the input permutation.
    let leaf = (root - heap_address.get()) as usize + 6; // signature(4) + version(1) + type(1)
    let orders: Vec<u32> = (0..COUNT)
        .map(|i| {
            let at = leaf + i * record_size as usize + 9;
            u32::from_le_bytes(built.blob[at..at + 4].try_into().unwrap())
        })
        .collect();
    assert_eq!(orders, (0..COUNT as u32).collect::<Vec<_>>());

    // Identify each attribute through heap IDs shared with the name index.
    let (name_at, name_record, name_root, _) = btree_header(&built.blob, 8);
    assert_ne!(name_at, at, "the two indexes must be separate trees");
    let name_leaf = (name_root - heap_address.get()) as usize + 6;
    for (position, index) in SCRAMBLE.iter().enumerate() {
        let corder_at = leaf + *index as usize * record_size as usize;
        let id = &built.blob[corder_at..corder_at + 8];
        let hash = (0..COUNT)
            .find_map(|j| {
                let at = name_leaf + j * name_record as usize;
                (&built.blob[at..at + 8] == id)
                    .then(|| u32::from_le_bytes(built.blob[at + 13..at + 17].try_into().unwrap()))
            })
            .expect("every creation-order record's heap ID is in the name index");
        assert_eq!(
            hash,
            dense_attribute_write::jenkins_lookup3(format!("a{position:02}").as_bytes()),
            "creation index {index} names the wrong attribute",
        );
    }
}

#[test]
fn an_untracked_dense_set_emits_no_creation_order_btree() {
    let (attrs, _) = scrambled_creation_order();
    let built = dense_attribute_write::build_dense_attrs(
        &attrs,
        DenseAttrCreationOrder::Untracked,
        RelativeAddress::new(0x4000),
    )
    .unwrap();
    let info =
        AttributeInfoMessage::decode_frame(&built.attribute_info.to_bytes().unwrap(), OFFSET_WIDTH)
            .expect("the emitted message parses");
    assert_eq!(info.max_creation_index(), None);
    assert_eq!(
        info.creation_order_index(),
        AttributeCreationOrderIndex::Absent
    );
    assert!(
        !built
            .blob
            .windows(6)
            .any(|w| &w[..4] == b"BTHD" && w[5] == 9),
        "an untracked set must carry no creation-order index"
    );
}

// Check both managed and huge object counts across the managed-object limit.
#[test]
fn the_managed_object_limit_is_where_storage_changes_class() {
    // Sized under their final names: the name is part of the serialized
    // message, so renaming afterwards would move the attribute back across
    // the very threshold this is testing.
    let mixed = vec![
        dense_attr_of_size("at", DENSE_ATTR_MAX_MANAGED_OBJECT),
        dense_attr_of_size("past", DENSE_ATTR_MAX_MANAGED_OBJECT + 1),
    ];
    let blob = dense_attribute_write::build_dense_attrs(
        &mixed,
        DenseAttrCreationOrder::Untracked,
        RelativeAddress::new(0),
    )
    .unwrap()
    .blob;
    assert_eq!(huge_object_count(&blob), 1);
    assert_eq!(managed_object_count(&blob), 1);
}

#[test]
fn the_root_grows_into_an_indirect_block_rather_than_a_bigger_direct_one() {
    let fits = vec![dense_attr_of_size("a", 400)];
    let blob = dense_attribute_write::build_dense_attrs(
        &fits,
        DenseAttrCreationOrder::Untracked,
        RelativeAddress::new(0),
    )
    .unwrap()
    .blob;
    let (address, rows) = root_block(&blob);
    assert_eq!(rows, 0, "one starting-size block still holds this heap");
    assert_eq!(&blob[address..address + 4], b"FHDB");

    let spills: Vec<AttributeMessage> = (0..8)
        .map(|i| dense_attr_of_size(&format!("a{i}"), 400))
        .collect();
    let blob = dense_attribute_write::build_dense_attrs(
        &spills,
        DenseAttrCreationOrder::Untracked,
        RelativeAddress::new(0),
    )
    .unwrap()
    .blob;
    let (address, rows) = root_block(&blob);
    assert!(rows >= 1, "content past one block needs an indirect root");
    assert_eq!(&blob[address..address + 4], b"FHIB");
}

#[test]
fn attributes_survive_a_heap_with_nested_indirect_blocks() {
    let mut fw = FileWriter::new();
    let ds = fw.create_dataset("data");
    ds.with_data::<f64>(&[1.0]);
    // The count requires dense storage, and each value requires the largest direct block.
    let count = usize::from(attribute_policy::DEFAULT_MAX_COMPACT) + 2;
    let value = |i: usize| char::from(b'a' + i as u8).to_string().repeat(60_000);
    for i in 0..count {
        ds.set_attr(&format!("big{i}"), AttrValue::AsciiString(value(i)));
    }
    let bytes = fw.finish().unwrap();

    let nested = bytes.windows(4).filter(|w| *w == b"FHIB").count();
    assert!(
        nested >= 2,
        "expected a nested indirect block, got {nested}"
    );

    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("data"),
    )
    .unwrap();
    let hdr = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let attrs = attribute::extract_attributes_full_from_bytes(
        support::zero_base_bytes(&bytes),
        AccessMode::ReadOnly,
        &hdr,
        WIDTHS,
        None,
    )
    .unwrap();
    assert_eq!(attrs.len(), count);
    for i in 0..count {
        let attr = attrs.iter().find(|a| a.name == format!("big{i}")).unwrap();
        assert_eq!(
            data_read::read_as_strings(&attr.raw_data, &attr.datatype).unwrap(),
            vec![value(i)]
        );
    }
}

/// Builds an ASCII string attribute with exactly `size` serialized version 3 bytes.
fn dense_attr_of_size(name: &str, size: usize) -> AttributeMessage {
    // An empty fixed string includes padding, so measure overhead with a one-byte value.
    let probe =
        type_builders::build_attr_message(name, &AttrValue::AsciiString("y".to_string())).unwrap();
    let overhead = write::AttributeBody::v3(&probe, crate::file_writer::WIDTHS)
        .unwrap()
        .encoded_size()
        - 1;
    let attr = type_builders::build_attr_message(
        name,
        &AttrValue::AsciiString("y".repeat(size - overhead)),
    )
    .unwrap();
    assert_eq!(
        write::AttributeBody::v3(&attr, crate::file_writer::WIDTHS)
            .unwrap()
            .encoded_size(),
        size
    );
    attr
}

/// Returns attribute names in a single-leaf name index's stored order.
///
/// Uses the records' creation indices to look up names in `attrs`.
fn name_index_order(attrs: &[AttributeMessage]) -> Vec<String> {
    const RECORD: usize = 8 + 1 + 4 + 4;
    let blob = dense_attribute_write::build_dense_attrs(
        attrs,
        DenseAttrCreationOrder::Untracked,
        RelativeAddress::new(0),
    )
    .unwrap()
    .blob;
    let header = blob
        .windows(4)
        .position(|w| w == b"BTHD")
        .expect("a name index has a header");
    // Depth follows signature(4), version(1), type(1), node size(4), and record size(2).
    let depth = u16::from_le_bytes(blob[header + 12..header + 14].try_into().expect("2 bytes"));
    assert_eq!(depth, 0, "the fixture outgrew a single leaf");
    let leaf = blob
        .windows(4)
        .position(|w| w == b"BTLF")
        .expect("a name index has a leaf node");
    // signature(4) + version(1) + type(1), then the records.
    (0..attrs.len())
        .map(|i| {
            let at = leaf + 6 + i * RECORD + 9;
            let order = u32::from_le_bytes(blob[at..at + 4].try_into().expect("4 bytes"));
            attrs[order as usize].name.clone()
        })
        .collect()
}

/// Builds a dense set with the creation indices specified by [`SCRAMBLE`].
fn scrambled_creation_order() -> (Vec<AttributeMessage>, DenseAttrCreationOrder) {
    let attrs: Vec<AttributeMessage> = (0..SCRAMBLE.len())
        .map(|i| {
            type_builders::build_attr_message(&format!("a{i:02}"), &AttrValue::I64(i as i64))
                .unwrap()
        })
        .collect();
    (
        attrs,
        DenseAttrCreationOrder::Tracked {
            indices: SCRAMBLE.to_vec(),
            max: 40,
            indexed: true,
        },
    )
}

/// Reads a B-tree header as `(offset, record size, root address, record count)`.
fn btree_header(blob: &[u8], tree_type: u8) -> (usize, u16, u64, u16) {
    let at = (0..blob.len().saturating_sub(6))
        .find(|&i| &blob[i..i + 4] == b"BTHD" && blob[i + 4] == 0 && blob[i + 5] == tree_type)
        .unwrap_or_else(|| panic!("no v2 B-tree of type {tree_type} in the blob"));
    let record_size = u16::from_le_bytes(blob[at + 10..at + 12].try_into().unwrap());
    let depth = u16::from_le_bytes(blob[at + 12..at + 14].try_into().unwrap());
    assert_eq!(depth, 0, "the fixture outgrew a single leaf");
    let root = u64::from_le_bytes(blob[at + 16..at + 24].try_into().unwrap());
    let nrec = u16::from_le_bytes(blob[at + 24..at + 26].try_into().unwrap());
    (at, record_size, root, nrec)
}

/// Reads the huge-object count from a built fractal-heap header.
fn huge_object_count(blob: &[u8]) -> u64 {
    let ls = LENGTH_SIZE as usize;
    let os = OFFSET_SIZE as usize;
    assert_eq!(&blob[..4], b"FRHP");
    // version(1) + heap ID length(2) + I/O filter length(2) + flags(1) +
    // max managed object size(4) + next huge object ID + huge B-tree address +
    // free space + free-space manager address + managed space + allocated
    // managed space + allocation iterator + managed object count + huge
    // objects size.
    let at = 4 + 1 + 2 + 2 + 1 + 4 + ls + os + ls + os + ls + ls + ls + ls + ls;
    u64::from_le_bytes(blob[at..at + 8].try_into().unwrap())
}

/// Reads the managed-object count from a built fractal-heap header.
fn managed_object_count(blob: &[u8]) -> u64 {
    let ls = LENGTH_SIZE as usize;
    let os = OFFSET_SIZE as usize;
    assert_eq!(&blob[..4], b"FRHP");
    let at = 4 + 1 + 2 + 2 + 1 + 4 + ls + os + ls + os + ls + ls + ls;
    u64::from_le_bytes(blob[at..at + 8].try_into().unwrap())
}

/// Reads the heap header's root-block address and current root-row count.
fn root_block(blob: &[u8]) -> (usize, u16) {
    let ls = LENGTH_SIZE as usize;
    let os = OFFSET_SIZE as usize;
    assert_eq!(&blob[..4], b"FRHP");
    // The fixed prefix, then next huge object ID, huge B-tree address, free
    // space, free-space manager address, the eight 8-byte statistics, table
    // width, starting block size, maximum direct block size, maximum heap
    // size and starting root rows.
    let at = 4 + 1 + 2 + 2 + 1 + 4 + ls + os + ls + os + 8 * ls + 2 + ls + ls + 2 + 2;
    let address = u64::from_le_bytes(blob[at..at + os].try_into().unwrap());
    let rows = u16::from_le_bytes(blob[at + os..at + os + 2].try_into().unwrap());
    (address as usize, rows)
}

/// Creation indices in input attribute order for [`scrambled_creation_order`].
const SCRAMBLE: [u16; 6] = [3, 1, 4, 0, 2, 5];
