#![cfg(feature = "__libhdf5-1.10")]
//! Reading dense (fractal-heap) group link storage that libhdf5
//! writes, across group sizes that grow the heap's root indirect block past a
//! single direct block.
//!
//! Regression for a fractal-heap reader bug: the doubling-table row classifier
//! used the `start_root_rows` header field as the direct/indirect boundary
//! instead of the computed `max_direct_rows`. Once a dense group's heap grew a
//! root indirect block with more direct-block rows than that hint (empirically
//! ~150 short links), rows that are actually direct were mis-read as indirect
//! and the reader recursed into a direct block expecting an indirect-block
//! signature, failing with `InvalidFractalHeapSignature`. These groups are read
//! through both the buffered and the streaming reader.

use alloc::collections::BTreeSet;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FormatError;
use hdf5_pure::Source;
use hdf5_pure_core::__private::{BaseAddressExt as _, FileRange, FileRegion};
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::{BaseAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    BTREE_V2_ATTRIBUTE_NAME, BTREE_V2_LINK_CREATION_ORDER, BTREE_V2_LINK_NAME, BTreeV2Header,
    BTreeV2Layout, FormatWidths, FractalHeapBlock, FractalHeapBlockLayout, FractalHeapDirectBlock,
    FractalHeapGeometry, FractalHeapHeader, FractalHeapHeaderLocator, FractalHeapIdKind,
    FractalHeapIdLayout, FractalHeapLayout, LengthWidth, LinkMessage, ManagedHeapPlan, OffsetWidth,
};
use rstest::rstest;
use test_util_hdf5::native::heap_interop;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

/// Write a group of `n` single-i32 datasets `g/d{i}` with the latest format, so
/// the C library stores the links densely in a fractal heap.
fn write_dense_group(path: &Path, n: usize) {
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_latest())
        .create(path)
        .unwrap();
    let g = file.create_group("g").unwrap();
    for i in 0..n {
        g.new_dataset::<i32>()
            .shape((1,))
            .create(format!("d{i}").as_str())
            .unwrap()
            .write(&[i as i32])
            .unwrap();
    }
    file.close().unwrap();
}

#[test]
fn reads_c_written_dense_link_groups_across_sizes() {
    let dir = tempfile::tempdir().unwrap();
    // 16: spills compact storage into a single fractal-heap direct block.
    // 150: the root grows to a 2-row indirect block — both rows direct — which
    // is the size that used to fail outright. 600: a larger root indirect block
    // with several direct-block rows, exercising the corrected boundary.
    for &n in &[16usize, 150, 600] {
        let path = dir.path().join(format!("dense_{n}.h5"));
        write_dense_group(&path, n);

        // Buffered reader: every link resolves to the right dataset value.
        let buffered = File::from_bytes(std::fs::read(&path).unwrap()).unwrap();
        for i in 0..n {
            let v = buffered
                .dataset(format!("g/d{i}").as_str())
                .unwrap()
                .read::<i32>()
                .unwrap();
            assert_eq!(v, vec![i as i32], "buffered n={n} d{i}");
        }

        // Streaming reader: exercises the on-demand indirect-block window sizing
        // (`indirect_block_entries_len`), which shares the same row classifier.
        let streaming = File::open(&path).unwrap();
        for i in 0..n {
            let v = streaming
                .dataset(format!("g/d{i}").as_str())
                .unwrap()
                .read::<i32>()
                .unwrap();
            assert_eq!(v, vec![i as i32], "streaming n={n} d{i}");
        }
    }
}

#[rstest]
#[case::leaf(16)]
#[case::internal(150)]
#[case::larger(600)]
fn borrowed_nodes_search_c_written_name_indexes(
    #[case] count: usize,
    #[values(false, true)] relocated: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("indexed.h5");
    write_dense_group(&path, count);
    let original = std::fs::read(&path).unwrap();
    let base = if relocated { 512 } else { 0 };
    let mut bytes = vec![0; base];
    bytes.extend_from_slice(&original);
    let at = test_util::bytes::sole_signature(&bytes, test_util::btree::v2::SIGNATURE);
    let header = BTreeV2Header::parse_at(
        &bytes,
        at,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(header.tree_type, BTREE_V2_LINK_NAME);
    assert_eq!(header.total_records, count as u64);
    assert_eq!(header.depth == 0, count == 16);
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let wanted = hdf5_pure_format::__private::jenkins_lookup3(format!("d{}", count - 1).as_bytes());
    let mut node = layout.root().unwrap();
    let mut visited = 0;
    let found = loop {
        visited += 1;
        let start = base + usize::try_from(node.address().get()).unwrap();
        let view = node.parse(&bytes[start..]).unwrap();
        let mut left = 0;
        let mut right = view.record_count();
        let mut matched = false;
        while left < right {
            let mid = left + (right - left) / 2;
            let hash = u32::from_le_bytes(view.record(mid).unwrap()[..4].try_into().unwrap());
            match hash.cmp(&wanted) {
                core::cmp::Ordering::Less => left = mid + 1,
                core::cmp::Ordering::Equal => {
                    matched = true;
                    break;
                }
                core::cmp::Ordering::Greater => right = mid,
            }
        }
        if matched {
            break true;
        }
        let Some(child) = view.child(left).unwrap() else {
            break false;
        };
        node = child;
    };
    assert!(found);
    assert!(visited <= usize::from(header.depth) + 1);
}

#[rstest]
#[case::leaf(16)]
#[case::internal(150)]
#[case::larger(600)]
fn indexed_named_lookups_preserve_relocated_dense_groups(
    #[case] count: usize,
    #[values((0, 0), (0, 512), (512, 512), (512, 1024), (512, 0))] placement: (usize, usize),
    #[values(false, true)] streaming: bool,
) {
    let (userblock, signature_offset) = placement;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("named.h5");
    let reference = libhdf5::FileBuilder::new()
        .with_fapl(|properties| properties.libver_latest())
        .with_fcpl(|properties| properties.userblock(userblock as u64))
        .create(&path)
        .unwrap();
    let group = reference.create_group("g").unwrap();
    for index in 0..count {
        group
            .new_dataset::<i32>()
            .shape(())
            .create(format!("d{index}").as_str())
            .unwrap()
            .write_scalar(&(index as i32))
            .unwrap();
    }
    drop(group);
    reference.close().unwrap();
    let original = std::fs::read(&path).unwrap();
    let mut bytes = vec![0; signature_offset];
    bytes.extend_from_slice(&original[userblock..]);
    std::fs::write(&path, bytes).unwrap();
    let reference = libhdf5::File::open(&path).unwrap();
    let reader = open_dense_reader(&path, streaming);
    let name = format!("g/d{}", count - 1);
    assert_eq!(
        reader.dataset(&name).unwrap().read::<i32>().unwrap(),
        [i32::try_from(count - 1).unwrap()]
    );
    assert_eq!(
        reference.dataset(&name).unwrap().read_raw::<i32>().unwrap(),
        [i32::try_from(count - 1).unwrap()]
    );
    let Error::Format(error) = reader.dataset("g/absent").unwrap_err() else {
        panic!("expected missing path");
    };
    assert_eq!(error, FormatError::PathNotFound("g/absent".into()));
}

#[rstest]
#[case::leaf(16)]
#[case::internal(150)]
#[case::larger(600)]
fn dense_named_lookup_reads_at_most_one_btree_node_per_depth(
    #[case] count: usize,
    #[values(false, true)] absent: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reads.h5");
    write_dense_group(&path, count);
    let bytes = std::fs::read(&path).unwrap();
    let (_, header) = dense_index(&bytes);
    let node_reads = Arc::new(AtomicUsize::new(0));
    let reader = File::from_source(DenseNodeCountingSource {
        bytes,
        node_reads: Arc::clone(&node_reads),
    })
    .unwrap();
    node_reads.store(0, Ordering::Relaxed);
    if absent {
        let Error::Format(error) = reader.dataset("g/absent").unwrap_err() else {
            panic!("expected missing path");
        };
        assert_eq!(error, FormatError::PathNotFound("g/absent".into()));
    } else {
        assert_eq!(reader.dataset("g/d0").unwrap().read::<i32>().unwrap(), [0]);
    }
    let visited = node_reads.load(Ordering::Relaxed);
    assert!(visited > 0);
    assert!(
        visited <= usize::from(header.depth) + 1,
        "{visited} node reads for depth {}",
        header.depth
    );
}

#[rstest]
#[case::hard_soft(DenseLink::Hard, DenseLink::Soft)]
#[case::soft_hard(DenseLink::Soft, DenseLink::Hard)]
#[case::external_hard(DenseLink::External, DenseLink::Hard)]
#[case::hard_external(DenseLink::Hard, DenseLink::External)]
#[case::soft_external(DenseLink::Soft, DenseLink::External)]
#[case::external_soft(DenseLink::External, DenseLink::Soft)]
fn indexed_colliding_names_preserve_link_targets(
    #[case] first_type: DenseLink,
    #[case] second_type: DenseLink,
    #[values(false, true)] streaming: bool,
) {
    let names = ["k69209", "k155448"];
    assert_eq!(
        hdf5_pure_format::__private::jenkins_lookup3(names[0].as_bytes()),
        hdf5_pure_format::__private::jenkins_lookup3(names[1].as_bytes())
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("collisions.h5");
    write_dense_group(&path, 150);
    let reference = libhdf5::File::open_rw(&path).unwrap();
    let group = reference.group("g").unwrap();
    for ((name, link_type), target) in names
        .into_iter()
        .zip([first_type, second_type])
        .zip(["d0", "d1"])
    {
        match link_type {
            DenseLink::Hard => group.link_hard(target, name).unwrap(),
            DenseLink::Soft => group.link_soft(target, name).unwrap(),
            DenseLink::External => group.link_external("absent.h5", "/value", name).unwrap(),
        }
    }
    drop(group);
    reference.close().unwrap();
    let reference = libhdf5::File::open(&path).unwrap();
    let group = reference.group("g").unwrap();
    let reader = open_dense_reader(&path, streaming);
    for ((name, link_type), expected) in
        names.into_iter().zip([first_type, second_type]).zip([0, 1])
    {
        assert!(group.link_exists(name));
        let path = format!("g/{name}");
        if matches!(link_type, DenseLink::External) {
            let Error::Format(error) = reader.dataset(&path).unwrap_err() else {
                panic!("expected external link error");
            };
            assert_eq!(
                error,
                FormatError::ExternalLinkUnsupported {
                    path,
                    filename: "absent.h5".into(),
                    object_path: "/value".into()
                }
            );
        } else {
            assert_eq!(
                reader.dataset(&path).unwrap().read::<i32>().unwrap(),
                [expected]
            );
            assert_eq!(
                group.dataset(name).unwrap().read_raw::<i32>().unwrap(),
                [expected]
            );
        }
    }
}

#[rstest]
#[case::internal_match(false, false)]
#[case::corrupt_leaf(true, false)]
#[case::invalid_pointer(true, true)]
fn indexed_matches_validate_only_the_selected_path(
    #[case] selected_leaf: bool,
    #[case] invalid_pointer: bool,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("internal.h5");
    write_dense_group(&path, 150);
    let mut bytes = std::fs::read(&path).unwrap();
    let (_, header) = dense_index(&bytes);
    assert_eq!(header.depth, 1);
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let root = layout.root().unwrap();
    let view = root.parse(&bytes[root.address().get() as usize..]).unwrap();
    let child = view.child(0).unwrap().unwrap();
    let hash = if selected_leaf {
        let leaf = child
            .parse(&bytes[child.address().get() as usize..])
            .unwrap();
        u32::from_le_bytes(
            leaf.record(0).unwrap()[..LINK_NAME_HASH_LEN]
                .try_into()
                .unwrap(),
        )
    } else {
        u32::from_le_bytes(
            view.record(0).unwrap()[..LINK_NAME_HASH_LEN]
                .try_into()
                .unwrap(),
        )
    };
    let index = (0..150)
        .find(|index| {
            hdf5_pure_format::__private::jenkins_lookup3(format!("d{index}").as_bytes()) == hash
        })
        .unwrap();
    if invalid_pointer {
        let start = root.address().get() as usize;
        let pointer = start
            + test_util::btree::v2::NODE_PREFIX
            + usize::from(header.num_records_in_root) * usize::from(header.record_size);
        bytes[pointer..pointer + usize::from(OffsetWidth::Eight.get())].fill(0xff);
        test_util::checksum::restamp(&mut bytes, start, root.encoded_len().unwrap());
    } else {
        bytes[child.address().get() as usize] = b'X';
    }
    std::fs::write(&path, &bytes).unwrap();
    let reader = open_dense_reader(&path, streaming);
    if selected_leaf {
        let Error::Format(error) = reader.dataset(&format!("g/d{index}")).unwrap_err() else {
            panic!("expected selected path error");
        };
        assert_eq!(error, FormatError::InvalidBTreeV2Signature);
    } else {
        assert_eq!(
            reader
                .dataset(&format!("g/d{index}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            [index]
        );
    }
    if invalid_pointer {
        return;
    }
    let Error::Format(error) = reader.group("g").unwrap().datasets().unwrap_err() else {
        panic!("expected corrupt node error");
    };
    assert_eq!(error, FormatError::InvalidBTreeV2Signature);
}

#[rstest]
#[case::attribute_client(
    NameIndexFault::Client(BTREE_V2_ATTRIBUTE_NAME),
    FormatError::InvalidBTreeNodeType(BTREE_V2_ATTRIBUTE_NAME)
)]
#[case::creation_client(
    NameIndexFault::Client(BTREE_V2_LINK_CREATION_ORDER),
    FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_CREATION_ORDER)
)]
#[case::unknown_client(NameIndexFault::Client(0xFF), FormatError::InvalidBTreeNodeType(0xFF))]
#[case::short_record(NameIndexFault::ShortRecord, FormatError::InvalidBTreeV2Signature)]
#[case::zero_id(NameIndexFault::HeapIdLength(0), FormatError::InvalidBTreeV2Signature)]
#[case::oversized_id(
    NameIndexFault::HeapIdLength(u16::MAX),
    FormatError::InvalidBTreeV2Signature
)]
fn dense_operations_reject_malformed_name_indexes(
    #[case] fault: NameIndexFault,
    #[case] expected: FormatError,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(
        DenseOperation::List,
        DenseOperation::Lookup,
        DenseOperation::LossyLookup
    )]
    operation: DenseOperation,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad-index.h5");
    write_dense_group(&path, 16);
    {
        let reference = libhdf5::File::open(&path).unwrap();
        assert_eq!(
            reference
                .dataset("g/d0")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [0]
        );
    }
    let mut bytes = std::fs::read(&path).unwrap();
    let (at, header) = dense_index(&bytes);
    assert_eq!(header.depth, 0);
    let start = usize::try_from(header.root_node_address.get()).unwrap()
        + test_util::btree::v2::NODE_PREFIX;
    let end = start + usize::from(header.num_records_in_root) * usize::from(header.record_size);
    let records: Vec<_> = bytes[start..end]
        .chunks_exact(usize::from(header.record_size))
        .map(|record| {
            record[..if matches!(fault, NameIndexFault::ShortRecord) {
                LINK_NAME_HASH_LEN
            } else {
                record.len()
            }]
                .to_vec()
        })
        .collect();
    test_util::btree::v2::replace_leaf_records(
        &mut bytes,
        at,
        match fault {
            NameIndexFault::Client(kind) => kind,
            NameIndexFault::HeapIdLength(_) | NameIndexFault::ShortRecord => BTREE_V2_LINK_NAME,
        },
        &records,
    );
    if let NameIndexFault::HeapIdLength(length) = fault {
        let heap_at = test_util::fractal_heap::header_offsets(&bytes)[0];
        test_util::bytes::set_u16_at(&mut bytes, heap_at + HEAP_ID_LENGTH_OFFSET, length);
        test_util::checksum::restamp(
            &mut bytes,
            heap_at,
            FractalHeapHeader::serialized_size(OffsetWidth::Eight, LengthWidth::Eight),
        );
    }
    std::fs::write(&path, bytes).unwrap();
    let reader = backend.open(&path).unwrap();
    let error = match operation {
        DenseOperation::List => reader.group("g").unwrap().datasets().unwrap_err(),
        DenseOperation::Lookup => reader.dataset("g/d0").unwrap_err(),
        DenseOperation::LossyLookup => reader.dataset("g/\u{fffd}0").unwrap_err(),
    };
    let Error::Format(error) = error else {
        panic!("expected malformed index error");
    };
    assert_eq!(error, expected);
}

#[derive(Clone, Copy)]
enum NameIndexFault {
    Client(u8),
    HeapIdLength(u16),
    ShortRecord,
}

#[derive(Clone, Copy)]
enum DenseOperation {
    List,
    Lookup,
    LossyLookup,
}

#[rstest]
#[case::header(true)]
#[case::node(false)]
fn indexed_lookup_reports_metadata_checksums(
    #[case] header_checksum: bool,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("checksum.h5");
    write_dense_group(&path, 16);
    let mut bytes = std::fs::read(&path).unwrap();
    let (at, header) = dense_index(&bytes);
    let layout = BTreeV2Layout::new(&header, OffsetWidth::Eight).unwrap();
    let (start, len) = if header_checksum {
        (
            at,
            hdf5_pure_format::__private::btree_v2_header_size(
                OffsetWidth::Eight,
                LengthWidth::Eight,
            ),
        )
    } else {
        let root = layout.root().unwrap();
        (root.address().get() as usize, root.encoded_len().unwrap())
    };
    let end = start + len - INDEX_CHECKSUM_LEN;
    let computed = hdf5_pure_format::__private::jenkins_lookup3(&bytes[start..end]);
    bytes[end] ^= 1;
    let expected = u32::from_le_bytes(bytes[end..end + INDEX_CHECKSUM_LEN].try_into().unwrap());
    std::fs::write(&path, bytes).unwrap();
    let Error::Format(error) = open_dense_reader(&path, streaming)
        .dataset("g/d0")
        .unwrap_err()
    else {
        panic!("expected checksum error");
    };
    assert_eq!(error, FormatError::ChecksumMismatch { expected, computed });
}

#[rstest]
#[case::matched("g/d0", true)]
#[case::unrelated("g/d1", false)]
fn indexed_lookup_validates_prefixes_when_the_name_hash_matches(
    #[case] name: &str,
    #[case] malformed_match: bool,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prefix.h5");
    write_dense_group(&path, 16);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = test_util::bytes::sole_signature(&bytes, &[1, 0, 2, b'd', b'0']);
    bytes[at] = 2;
    repair_direct_heap_checksum(&mut bytes);
    std::fs::write(&path, bytes).unwrap();
    let reader = open_dense_reader(&path, streaming);
    if malformed_match {
        let Error::Format(error) = reader.dataset(name).unwrap_err() else {
            panic!("expected bad prefix");
        };
        assert_eq!(error, FormatError::InvalidLinkVersion(2));
    } else {
        assert_eq!(reader.dataset(name).unwrap().read::<i32>().unwrap(), [1]);
    }
    let Error::Format(error) = reader.group("g").unwrap().datasets().unwrap_err() else {
        panic!("expected bad prefix in enumeration");
    };
    assert_eq!(error, FormatError::InvalidLinkVersion(2));
}

#[rstest]
#[case::invalid_utf8(true)]
#[case::literal_replacement(false)]
fn dense_lookup_preserves_replacement_character_names(
    #[case] invalid_utf8: bool,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lossy.h5");
    write_dense_group(&path, 16);
    let wanted = "\u{fffd}0";
    if invalid_utf8 {
        let mut bytes = std::fs::read(&path).unwrap();
        let name_at = test_util::bytes::sole_signature(&bytes, b"d0");
        bytes[name_at] = 0xff;
        let (_, header) = dense_index(&bytes);
        assert_eq!(header.depth, 0);
        let start = header.root_node_address.get() as usize + test_util::btree::v2::NODE_PREFIX;
        let end = start + usize::from(header.num_records_in_root) * usize::from(header.record_size);
        let old_hash = hdf5_pure_format::__private::jenkins_lookup3(b"d0");
        let hash = hdf5_pure_format::__private::jenkins_lookup3(&[0xff, b'0']);
        let mut records: Vec<_> = bytes[start..end]
            .chunks_exact(usize::from(header.record_size))
            .map(<[u8]>::to_vec)
            .collect();
        let record = records
            .iter_mut()
            .find(|record| record[..LINK_NAME_HASH_LEN] == old_hash.to_le_bytes())
            .unwrap();
        record[..LINK_NAME_HASH_LEN].copy_from_slice(&hash.to_le_bytes());
        records.sort_by_key(|record| {
            u32::from_le_bytes(record[..LINK_NAME_HASH_LEN].try_into().unwrap())
        });
        bytes[start..end].copy_from_slice(&records.concat());
        let node_at = start - test_util::btree::v2::NODE_PREFIX;
        test_util::checksum::restamp(&mut bytes, node_at, end + INDEX_CHECKSUM_LEN - node_at);
        repair_direct_heap_checksum(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
    } else {
        let reference = libhdf5::File::open_rw(&path).unwrap();
        reference
            .group("g")
            .unwrap()
            .link_hard("d0", wanted)
            .unwrap();
        reference.close().unwrap();
    }
    let reference = libhdf5::File::open(&path).unwrap();
    assert!(
        reference
            .group("g")
            .unwrap()
            .member_names()
            .unwrap()
            .iter()
            .any(|name| name == wanted)
    );
    let reader = open_dense_reader(&path, streaming);
    let names = reader.group("g").unwrap().datasets().unwrap();
    assert!(names.iter().any(|name| name == wanted));
    assert_eq!(
        reader
            .dataset(&format!("g/{wanted}"))
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [0]
    );
}

fn repair_direct_heap_checksum(bytes: &mut [u8]) {
    let at = test_util::fractal_heap::header_offsets(bytes)[0];
    let image = FileRegion::new(
        FileRange::new(PhysicalAddress::new(0), bytes.len() as u64).unwrap(),
        bytes,
    )
    .unwrap();
    let locator = FractalHeapHeaderLocator::new(
        PhysicalAddress::new(at as u64),
        OffsetWidth::Eight,
        LengthWidth::Eight,
    );
    let header = locator.parse(image).unwrap().parse(image).unwrap();
    let heap = FractalHeapBlockLayout::new(
        &header,
        OffsetWidth::Eight,
        LengthWidth::Eight,
        RelativeAddress::new(at as u64),
    )
    .unwrap();
    let Some(FractalHeapBlock::Direct(block)) = heap.root().unwrap() else {
        panic!("expected a direct heap root");
    };
    let reference = block
        .at(PhysicalAddress::new(block.address().get()))
        .unwrap();
    reference.parse_prefix(image).unwrap();
    let start = reference.range().start().get() as usize;
    let end = reference.range().end().get() as usize;
    let checksum_at = reference.prefix_range().unwrap().end().get() as usize;
    bytes[checksum_at..checksum_at + DIRECT_BLOCK_CHECKSUM_LEN].fill(0);
    let checksum = hdf5_pure_format::__private::jenkins_lookup3(&bytes[start..end]);
    bytes[checksum_at..checksum_at + DIRECT_BLOCK_CHECKSUM_LEN]
        .copy_from_slice(&checksum.to_le_bytes());
}

fn dense_index(bytes: &[u8]) -> (usize, BTreeV2Header) {
    let at = test_util::bytes::sole_signature(bytes, test_util::btree::v2::SIGNATURE);
    (
        at,
        BTreeV2Header::parse_at(
            bytes,
            at,
            FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: LengthWidth::Eight,
            },
        )
        .unwrap(),
    )
}

#[derive(Clone, Copy)]
enum DenseLink {
    External,
    Hard,
    Soft,
}

struct DenseNodeCountingSource {
    bytes: Vec<u8>,
    node_reads: Arc<AtomicUsize>,
}

impl Source for DenseNodeCountingSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        let start = usize::try_from(offset).unwrap();
        let end = start + buffer.len();
        let bytes = self
            .bytes
            .get(start..end)
            .ok_or(FormatError::UnexpectedSourceEof {
                expected: end as u64,
                available: self.len(),
            })?;
        if bytes.starts_with(test_util::btree::v2::LEAF_SIGNATURE)
            || bytes.starts_with(test_util::btree::v2::INTERNAL_SIGNATURE)
        {
            self.node_reads.fetch_add(1, Ordering::Relaxed);
        }
        buffer.copy_from_slice(bytes);
        Ok(())
    }
}

fn open_dense_reader(path: &Path, streaming: bool) -> File {
    if streaming {
        File::open(path)
    } else {
        File::from_bytes(std::fs::read(path).unwrap())
    }
    .unwrap()
}

#[rstest]
#[case::direct(16, 8, 0, false, 0, false)]
#[case::indirect(150, 8, 512, false, 1, false)]
#[case::nested(800, 1024, 0, false, 2, false)]
#[case::attributes(32, 8, 512, true, 0, false)]
#[case::huge_only(16, 70_000, 0, false, 0, true)]
fn caller_supplied_regions_parse_c_written_heap_blocks(
    #[case] count: usize,
    #[case] name_len: usize,
    #[case] userblock: u64,
    #[case] attributes: bool,
    #[case] minimum_indirect: usize,
    #[case] huge_only: bool,
    #[values(false, true)] streaming: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blocks.h5");
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|properties| properties.libver_latest())
        .with_fcpl(|properties| properties.userblock(userblock))
        .create(&path)
        .unwrap();
    let group = file.create_group("g").unwrap();
    for index in 0..count {
        let prefix = format!("d{index}_");
        let name = format!(
            "{prefix}{}",
            "x".repeat(name_len.saturating_sub(prefix.len()))
        );
        if attributes {
            group
                .new_attr::<i32>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .write_scalar(&i32::try_from(index).unwrap())
                .unwrap();
        } else {
            group
                .new_dataset::<i32>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .write_scalar(&i32::try_from(index).unwrap())
                .unwrap();
        }
    }
    drop(group);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let image = FileRegion::new(
        FileRange::new(PhysicalAddress::new(0), bytes.len() as u64).unwrap(),
        &bytes,
    )
    .unwrap();
    let positions = test_util::fractal_heap::header_offsets(&bytes);
    assert_eq!(positions.len(), 1);
    let header_at = positions[0] as u64;
    let base = BaseAddress::new(userblock);
    let locator = FractalHeapHeaderLocator::new(
        PhysicalAddress::new(header_at),
        OffsetWidth::Eight,
        LengthWidth::Eight,
    );
    let header_ref = locator
        .parse(image.subregion(locator.parse_range().unwrap()).unwrap())
        .unwrap();
    let header = header_ref
        .parse(image.subregion(header_ref.parse_range()).unwrap())
        .unwrap();
    let heap = FractalHeapBlockLayout::new(
        &header,
        OffsetWidth::Eight,
        LengthWidth::Eight,
        base.relative(PhysicalAddress::new(header_at)).unwrap(),
    )
    .unwrap();
    let mut pending = heap.root().unwrap().into_iter().collect::<Vec<_>>();
    let mut direct = Vec::new();
    let mut indirect = Vec::new();
    let mut visited = BTreeSet::new();
    while let Some(block) = pending.pop() {
        match block {
            FractalHeapBlock::Direct(block) => {
                assert!(visited.insert(block.address()), "duplicate managed block");
                let reference = block.at(base.resolve(block.address()).unwrap()).unwrap();
                let region = image.subregion(reference.parse_range()).unwrap();
                let view = reference.parse(region).unwrap();
                assert_eq!(view.bytes().len() as u64, block.decoded_size());
                assert!(!view.data().is_empty());
                reference
                    .parse_prefix(image.subregion(reference.prefix_range().unwrap()).unwrap())
                    .unwrap();
                direct.push((block.address(), reference.range().length()));
            }
            FractalHeapBlock::Indirect(block) => {
                assert!(visited.insert(block.address()), "duplicate managed block");
                let reference = block.at(base.resolve(block.address()).unwrap()).unwrap();
                let view = reference
                    .parse(image.subregion(reference.parse_range()).unwrap())
                    .unwrap();
                pending.extend(view.children().collect::<Result<Vec<_>, _>>().unwrap());
                indirect.push(block.address());
            }
        }
    }
    assert_eq!(
        direct.iter().map(|(_, length)| length).sum::<u64>(),
        header.allocated_managed_space
    );
    assert!(
        indirect.len() >= minimum_indirect,
        "indirect count: {}",
        indirect.len()
    );
    if huge_only {
        assert_eq!(heap.root().unwrap(), None);
        assert_eq!(header.huge_objects_count, count as u64);
        assert_eq!(direct, Vec::<(RelativeAddress, u64)>::new());
    } else {
        assert!(!direct.is_empty());
        assert_eq!(header.managed_objects_count, count as u64);
    }
    let reader = if streaming {
        File::open(&path)
    } else {
        File::from_bytes(std::fs::read(&path).unwrap())
    }
    .unwrap();
    let group = reader.group("g").unwrap();
    if attributes {
        assert_eq!(group.attrs().unwrap().len(), count);
    } else {
        assert_eq!(group.datasets().unwrap().len(), count);
        let index = count - 1;
        let prefix = format!("d{index}_");
        let name = format!(
            "{prefix}{}",
            "x".repeat(name_len.saturating_sub(prefix.len()))
        );
        assert_eq!(
            group.dataset(&name).unwrap().read::<i32>().unwrap(),
            vec![i32::try_from(index).unwrap()]
        );
    }
    let reopened = libhdf5::File::open(&path).unwrap();
    let group = reopened.group("g").unwrap();
    assert_eq!(
        if attributes {
            group.attr_names().unwrap().len()
        } else {
            group.member_names().unwrap().len()
        },
        count
    );
}

#[test]
fn edits_reject_corrupt_checksummed_direct_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt_direct.h5");
    write_dense_group(&path, 16);
    let mut bytes = std::fs::read(&path).unwrap();
    let positions = test_util::fractal_heap::header_offsets(&bytes);
    assert_eq!(positions.len(), 1);
    let at = positions[0];
    let locator = FractalHeapHeaderLocator::new(
        PhysicalAddress::new(at as u64),
        OffsetWidth::Eight,
        LengthWidth::Eight,
    );
    let image = FileRegion::new(
        FileRange::new(PhysicalAddress::new(0), bytes.len() as u64).unwrap(),
        &bytes,
    )
    .unwrap();
    let reference = locator.parse(image).unwrap();
    let header = reference.parse(image).unwrap();
    let heap = FractalHeapBlockLayout::new(
        &header,
        OffsetWidth::Eight,
        LengthWidth::Eight,
        BaseAddress::ZERO
            .relative(PhysicalAddress::new(at as u64))
            .unwrap(),
    )
    .unwrap();
    let Some(FractalHeapBlock::Direct(block)) = heap.root().unwrap() else {
        panic!("expected direct root")
    };
    let reference = block
        .at(PhysicalAddress::new(block.address().get()))
        .unwrap();
    let view = reference.parse(image).unwrap();
    let block_at = reference.range().start().get() as usize;
    let block_end = reference.range().end().get() as usize;
    let checksum_at = view.bytes().len() - view.data().len() - DIRECT_BLOCK_CHECKSUM_LEN;
    let stored = u32::from_le_bytes(
        view.bytes()[checksum_at..checksum_at + DIRECT_BLOCK_CHECKSUM_LEN]
            .try_into()
            .unwrap(),
    );
    bytes[block_end - 1] ^= 1;
    let mut zeroed = bytes[block_at..block_end].to_vec();
    zeroed[checksum_at..checksum_at + DIRECT_BLOCK_CHECKSUM_LEN].fill(0);
    let computed = hdf5_pure_format::__private::jenkins_lookup3(&zeroed);
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        File::from_bytes(bytes.clone())
            .unwrap()
            .dataset("g/d0")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![0]
    );
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("g/d0")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![0]
    );
    {
        let session = session::open_rw(&path).unwrap();
        session.root().delete("g/d0").unwrap();
        let error = session.commit().unwrap_err();
        let Error::Format(error) = error else {
            panic!("expected format error, got {error:?}")
        };
        assert_eq!(
            error,
            FormatError::ChecksumMismatch {
                expected: stored,
                computed
            }
        );
    }
    assert_eq!(
        &std::fs::read(&path).unwrap()[block_at..block_end],
        &bytes[block_at..block_end]
    );
}

// "Fractal Heap" in the format specification, version 4.0, defines the four-byte
// direct-block checksum.
const DIRECT_BLOCK_CHECKSUM_LEN: usize = 4;

// "Fractal Heap" of the format specification, version 4.0, places the ID length after the
// signature and version.
const HEAP_ID_LENGTH_OFFSET: usize = test_util::fractal_heap::SIGNATURE.len() + size_of::<u8>();

// "Version 2 B-trees" in the format specification, version 4.0, defines the four-byte name hash
// of type 5 records and the trailing checksum width.
const LINK_NAME_HASH_LEN: usize = 4;
const INDEX_CHECKSUM_LEN: usize = 4;

#[rstest]
#[case::group(false, 512, 32, 7)]
#[case::attributes(true, 1024, 40, 8)]
fn c_written_managed_ids_use_the_shared_geometry_and_field_encoding(
    #[case] attributes: bool,
    #[case] starting_block_size: u64,
    #[case] heap_bits: u16,
    #[case] id_length: u16,
    #[values(0, 64)] name_padding: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("managed-ids.h5");
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|properties| properties.libver_latest())
        .create(&path)
        .unwrap();
    let group = file.create_group("g").unwrap();
    for index in 0..16 {
        let name = format!("entry_{index}{}", "x".repeat(name_padding));
        if attributes {
            group
                .new_attr::<i32>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .write_scalar(&index)
                .unwrap();
        } else {
            group.create_group(name.as_str()).unwrap();
        }
    }
    drop(group);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let heap_at = test_util::bytes::sole_signature(&bytes, test_util::fractal_heap::SIGNATURE);
    let header = FractalHeapHeader::parse_at(
        &bytes,
        heap_at,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(header.starting_block_size, starting_block_size);
    assert_eq!(header.max_heap_size, heap_bits);
    assert_eq!(header.heap_id_length, id_length);
    let geometry = FractalHeapGeometry::new(
        header.table_width,
        header.starting_block_size,
        header.max_direct_block_size,
        header.max_heap_size,
    )
    .unwrap();
    let layout = FractalHeapLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight).unwrap();
    assert_eq!(layout.geometry(), &geometry);
    assert_eq!(geometry.block_size_for_row(0), Ok(starting_block_size));
    assert_eq!(geometry.row_offset(1), Ok(starting_block_size * 4));
    let index_at = test_util::bytes::sole_signature(&bytes, test_util::btree::v2::SIGNATURE);
    let tree_header = BTreeV2Header::parse_at(
        &bytes,
        index_at,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(
        tree_header.tree_type,
        if attributes {
            BTREE_V2_ATTRIBUTE_NAME
        } else {
            BTREE_V2_LINK_NAME
        }
    );
    let tree_layout = BTreeV2Layout::new(&tree_header, OffsetWidth::Eight).unwrap();
    let root = tree_layout.root().unwrap();
    assert_eq!(tree_header.depth, 0);
    let view = root
        .parse(&bytes[usize::try_from(root.address().get()).unwrap()..])
        .unwrap();
    let record = view.record(0).unwrap();
    let id = if attributes {
        &record[..usize::from(id_length)]
    } else {
        &record[LINK_NAME_HASH_LEN..]
    };
    let id_layout = FractalHeapIdLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight);
    let FractalHeapIdKind::Managed {
        heap_offset,
        object_length,
    } = id_layout.parse(id).unwrap().kind()
    else {
        panic!("expected a managed object ID");
    };
    assert_eq!(
        header
            .encode_managed_id(heap_offset, object_length)
            .unwrap(),
        id
    );
    let mut placements = (0..view.record_count())
        .map(|index| {
            let record = view.record(index).unwrap();
            let id = if attributes {
                &record[..usize::from(id_length)]
            } else {
                &record[LINK_NAME_HASH_LEN..]
            };
            let FractalHeapIdKind::Managed {
                heap_offset,
                object_length,
            } = id_layout.parse(id).unwrap().kind()
            else {
                panic!("expected a managed object ID")
            };
            (heap_offset, object_length, id.to_vec())
        })
        .collect::<Vec<_>>();
    placements.sort_unstable_by_key(|entry| entry.0);
    let sizes: Vec<u64> = placements.iter().map(|entry| entry.1).collect();
    let plan = if attributes {
        ManagedHeapPlan::attributes(&sizes, OffsetWidth::Eight)
    } else {
        ManagedHeapPlan::group_links(&sizes, OffsetWidth::Eight)
    }
    .unwrap();
    assert_eq!(plan.managed_space(), header.managed_space);
    assert_eq!(plan.allocated_space(), header.allocated_managed_space);
    assert_eq!(plan.free_space(), header.free_space_in_managed_blocks);
    assert_eq!(
        plan.allocation_iterator(),
        header.direct_block_allocation_iterator_offset
    );
    assert_eq!(plan.root_rows(), header.current_rows_in_root_indirect_block);
    for (index, (heap_offset, object_length, id)) in placements.iter().enumerate() {
        assert_eq!(plan.heap_offset(index), *heap_offset);
        assert_eq!(
            header
                .encode_managed_id(plan.heap_offset(index), *object_length)
                .unwrap(),
            *id
        );
    }
    let owner = RelativeAddress::new(heap_at as u64);
    let block_layout =
        FractalHeapBlockLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight, owner)
            .unwrap();
    let image = FileRegion::new(
        FileRange::new(PhysicalAddress::new(0), bytes.len() as u64).unwrap(),
        &bytes,
    )
    .unwrap();
    let root = block_layout.root().unwrap().unwrap();
    let (mut addresses, directs) = match root {
        FractalHeapBlock::Direct(block) => (Vec::new(), vec![block]),
        FractalHeapBlock::Indirect(block) => {
            let view = block
                .at(PhysicalAddress::new(block.address().get()))
                .unwrap()
                .parse(image)
                .unwrap();
            let directs = view
                .children()
                .map(|child| {
                    let FractalHeapBlock::Direct(block) = child.unwrap() else {
                        panic!("expected direct children")
                    };
                    block
                })
                .collect::<Vec<_>>();
            (vec![block.address()], directs)
        }
    };
    addresses.extend(directs.iter().map(FractalHeapDirectBlock::address));
    let placement = plan.place(&addresses).unwrap();
    let expected_lengths: Vec<_> = match root {
        FractalHeapBlock::Direct(_) => Vec::new(),
        FractalHeapBlock::Indirect(block) => vec![
            block
                .at(PhysicalAddress::new(block.address().get()))
                .unwrap()
                .range()
                .length(),
        ],
    }
    .into_iter()
    .chain(directs.iter().map(FractalHeapDirectBlock::decoded_size))
    .collect();
    assert_eq!(plan.block_lengths().collect::<Vec<_>>(), expected_lengths);
    let allocations: Vec<_> = placement.blocks().collect();
    if allocations.len() > 1 {
        assert!(
            allocations
                .windows(2)
                .any(|pair| pair[0].0.get() + pair[0].1 != pair[1].0.get())
        );
    }
    assert_eq!(placement.root_address(), header.root_block_address);
    let objects: Vec<_> = placements
        .iter()
        .map(|&(offset, length, _)| {
            let block = directs
                .iter()
                .find(|block| {
                    offset >= block.heap_offset()
                        && offset < block.heap_offset() + block.decoded_size()
                })
                .unwrap();
            let reference = block
                .at(PhysicalAddress::new(block.address().get()))
                .unwrap();
            reference
                .parse_object(image, offset, length)
                .unwrap()
                .parse(image)
                .unwrap()
        })
        .collect();
    let mut rewritten = bytes.clone();
    for block in placement.serialize_blocks(&objects, owner).unwrap() {
        let (address, data) = block.unwrap();
        let start = usize::try_from(address.get()).unwrap();
        rewritten[start..start + data.len()].copy_from_slice(&data);
    }
    std::fs::write(&path, rewritten).unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    let group = file.group("g").unwrap();
    let expected: Vec<_> = (0..16)
        .map(|index| format!("entry_{index}{}", "x".repeat(name_padding)))
        .collect();
    if attributes {
        let mut names = group.attr_names().unwrap();
        names.sort();
        let mut sorted = expected.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        for (index, name) in expected.iter().enumerate() {
            assert_eq!(
                group.attr(name).unwrap().read_scalar::<i32>().unwrap(),
                i32::try_from(index).unwrap()
            );
        }
    } else {
        let mut names = group.member_names().unwrap();
        names.sort();
        let mut sorted = expected;
        sorted.sort();
        assert_eq!(names, sorted);
    }
    drop(group);
    file.close().unwrap();
}

#[rstest]
fn c_written_tiny_ids_borrow_their_inline_objects(#[values(false, true)] streaming: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny_ids.h5");
    let expected = heap_interop::write_tiny_link_group(&path);

    let image = std::fs::read(&path).unwrap();
    let heap_at = test_util::bytes::sole_signature(&image, test_util::fractal_heap::SIGNATURE);
    let header = FractalHeapHeader::parse_at(
        &image,
        heap_at,
        FormatWidths {
            offsets: OffsetWidth::Two,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(header.heap_id_length, 7);
    assert_eq!(header.tiny_objects_count, 16);
    assert_eq!(header.managed_objects_count, 0);
    let index_at = test_util::bytes::sole_signature(&image, test_util::btree::v2::SIGNATURE);
    let tree_header = BTreeV2Header::parse_at(
        &image,
        index_at,
        FormatWidths {
            offsets: OffsetWidth::Two,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    assert_eq!(tree_header.tree_type, BTREE_V2_LINK_NAME);
    assert_eq!(tree_header.depth, 0);
    let tree_layout = BTreeV2Layout::new(&tree_header, OffsetWidth::Two).unwrap();
    let root = tree_layout.root().unwrap();
    let view = root
        .parse(&image[usize::try_from(root.address().get()).unwrap()..])
        .unwrap();
    let id_layout = FractalHeapIdLayout::new(&header, OffsetWidth::Two, LengthWidth::Eight);
    let mut parsed_names: Vec<_> = (0..view.record_count())
        .map(|index| {
            let id = &view.record(index).unwrap()[LINK_NAME_HASH_LEN..];
            let parsed = id_layout.parse(id).unwrap();
            let FractalHeapIdKind::Tiny { bytes: object } = parsed.kind() else {
                panic!("expected a tiny ID, got {:?}", parsed.kind());
            };
            assert_eq!(object.len(), 6);
            assert_eq!(object.as_ptr(), id[1..].as_ptr());
            LinkMessage::parse(object, OffsetWidth::Two).unwrap().name
        })
        .collect();
    parsed_names.sort();
    assert_eq!(parsed_names, expected);

    let file = open_dense_reader(&path, streaming);
    let mut names = file.group("g").unwrap().groups().unwrap();
    names.sort();
    assert_eq!(names, expected);
    for (value, name) in expected.iter().enumerate() {
        assert_eq!(
            test_util_hdf5::attr::attrs_map(
                file.group(&format!("g/{name}")).unwrap().attrs().unwrap()
            )
            .get("value"),
            Some(&AttrValue::I32(i32::try_from(value).unwrap()))
        );
    }
}
