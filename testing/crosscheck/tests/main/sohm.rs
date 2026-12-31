#![cfg(feature = "__libhdf5-1.10")]
//! Shared object header messages (SOHM), written by libhdf5 and
//! read back by hdf5-pure (issue #417).
//!
//! A file created with `H5Pset_shared_mesg_index` stores one copy of each message
//! it shares in a fractal heap the superblock extension names, and every object
//! past the first carries an eight-byte heap ID in place of the message. Nothing
//! in the referring bytes says what the message *was*: a heap ID decodes as a
//! perfectly well-formed datatype, dataspace or attribute if a reader mistakes it
//! for content. So the whole file — its attributes, its element types, its shapes
//! and its data — is what these fixtures assert, against the values the C library
//! put there.
//!
//! Two things the reader must not depend on are varied deliberately: whether the
//! index is a **list** or a **version 2 B-tree** (forced by driving the message
//! count past the list maximum), and how many objects share one message.

#[cfg(target_endian = "little")]
use alloc::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(target_endian = "little")]
use hdf5_pure::Error;
use hdf5_pure::FixedPointType;
#[cfg(target_endian = "little")]
use hdf5_pure::FormatError;
use hdf5_pure::{AttrValue, Datatype, DatatypeByteOrder, File};
#[cfg(target_endian = "little")]
use hdf5_pure_core::RelativeAddress;
#[cfg(target_endian = "little")]
use hdf5_pure_format::__private::{
    AccessMode, DecodePrefix as _, FormatWidths, ObjectHeader, ObjectHeaderVersion, SharedLocation,
    SharedMessageRef,
};
#[cfg(target_endian = "little")]
use hdf5_pure_format::{LengthWidth, MessageType, OffsetWidth};
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::{SharedMessageIndex, SharedMessageType, Sizeof, SizeofInfo};
#[cfg(target_endian = "little")]
use libhdf5::{MajorErrorCode, MinorErrorCode};
use rstest::rstest;
use tempfile::TempDir;
use test_util::btree::v2 as btree_v2;
use test_util::bytes;
#[cfg(target_endian = "little")]
use test_util::sohm as shared_fixture;
#[cfg(target_endian = "little")]
use test_util_hdf5::__private::c_object;
#[cfg(target_endian = "little")]
use test_util_hdf5::lock;
#[cfg(target_endian = "little")]
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

// Section `subsubsec_fmt4_infra_btrees_v2`, version 4.0, assigns type 7 to shared-message indexes.
const SHARED_MESSAGE_INDEX_TYPE: u8 = 7;

/// The attribute two or more objects carry identically, which is what puts it in
/// the shared-message heap. Its value is the assertion: a reader that followed a
/// heap ID to the wrong place returns *something*, and only the value says which.
const SHARED_ATTR: &str = "units";
const SHARED_ATTR_VALUE: i64 = -12345;

/// A second attribute, on one object only, so a fixture also proves that a
/// private attribute beside a shared one still reads as itself.
const PRIVATE_ATTR: &str = "private";
const PRIVATE_ATTR_VALUE: i64 = 77;

/// The element values every shared-shape dataset holds, distinct per dataset by
/// its first element so a mixed-up dataspace or datatype shows up as data.
const ROWS: usize = 4;

fn dataset_values(seed: i32) -> Vec<i32> {
    (0..ROWS as i32).map(|i| seed * 100 + i).collect()
}

/// Returns the expected [`i32`] datatype in the host's byte order.
fn i32_type() -> Datatype {
    Datatype::FixedPoint(
        FixedPointType::new(
            4,
            if cfg!(target_endian = "big") {
                DatatypeByteOrder::BigEndian
            } else {
                DatatypeByteOrder::LittleEndian
            },
            true,
            0,
            32,
        )
        .unwrap(),
    )
}

/// A fixture file plus the directory that keeps it alive.
struct Fixture {
    _dir: TempDir,
    path: PathBuf,
}

/// Create a file whose single shared-message index covers every shareable type,
/// with the given list/B-tree phase-change thresholds.
///
/// `min_message_size` is set to 1 so that even a short attribute or dataspace is
/// shared; the C library's own default (250) shares almost nothing in a small
/// fixture.
fn create_shared_file(path: &Path, max_list: u32, min_btree: u32) -> libhdf5::File {
    create_shared_file_with_offsets(path, max_list, min_btree, Sizeof::Bytes8)
}

fn create_shared_file_with_offsets(
    path: &Path,
    max_list: u32,
    min_btree: u32,
    offsets: Sizeof,
) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
        .with_fcpl(|p| {
            p.sizes(SizeofInfo {
                sizeof_addr: offsets,
                sizeof_size: Sizeof::Bytes8,
            })
            .shared_mesg_phase_change(max_list, min_btree)
            .shared_mesg_indexes(&[SharedMessageIndex {
                message_types: SharedMessageType::ALL,
                min_message_size: 1,
            }])
        })
        .create(path)
        .expect("create a file with a shared-message index")
}

/// Write `count` groups, each carrying the same attribute, plus `count` datasets
/// of the same shape and type. Everything past the first user of each message is
/// stored as a reference into the shared-message heap.
fn write_shared_objects(file: &libhdf5::File, count: usize) {
    for i in 0..count {
        let group = file.create_group(&format!("g{i}")).expect("create group");
        group
            .new_attr::<i64>()
            .shape(())
            .create(SHARED_ATTR)
            .expect("create shared attribute")
            .write_scalar(&SHARED_ATTR_VALUE)
            .expect("write shared attribute");
        if i == 0 {
            group
                .new_attr::<i64>()
                .shape(())
                .create(PRIVATE_ATTR)
                .expect("create private attribute")
                .write_scalar(&PRIVATE_ATTR_VALUE)
                .expect("write private attribute");
        }

        let dataset = file
            .new_dataset::<i32>()
            .shape([ROWS])
            .create(format!("d{i}").as_str())
            .expect("create dataset");
        dataset
            .write(dataset_values(i as i32).as_slice())
            .expect("write dataset");
    }
}

/// A file whose shared-message index is a **list**: the phase-change maximum is
/// far above the handful of distinct messages the fixture creates.
fn list_fixture(count: usize) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sohm_list.h5");
    {
        let file = create_shared_file(&path, 50, 40);
        write_shared_objects(&file, count);
        file.close().unwrap();
    }
    Fixture { _dir: dir, path }
}

/// How many objects [`btree_fixture`] writes at the root. Kept under this
/// crate's dense-link threshold so the root group stays compact: a dense root is
/// refused by the in-place editor before any shared-message screen runs, which
/// would leave the B-tree index unexercised by the edit test below.
const BTREE_FIXTURE_OBJECTS: usize = 3;

/// A file whose shared-message index has been converted to a **version 2
/// B-tree**: the list maximum is two, and the fixture creates far more distinct
/// shared messages than that (one dataspace per distinct shape, plus the
/// datatype and the attribute), which is what makes the C library convert.
fn btree_fixture() -> Fixture {
    btree_fixture_with_offsets(Sizeof::Bytes8)
}

fn btree_fixture_with_offsets(offsets: Sizeof) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sohm_btree.h5");
    {
        let file = create_shared_file_with_offsets(&path, 2, 1, offsets);
        write_shared_objects(&file, BTREE_FIXTURE_OBJECTS);
        // Distinct shapes, so each contributes its own dataspace message to the
        // index rather than sharing one already there. They live in a subgroup so
        // the root keeps few links.
        let wide = file.create_group("wide").unwrap();
        for rank in 1..=6usize {
            wide.new_dataset::<i32>()
                .shape([rank, rank + 1])
                .create(format!("w{rank}").as_str())
                .expect("create dataset with a distinct shape");
        }
        file.close().unwrap();
    }
    Fixture { _dir: dir, path }
}

/// Every group's shared attribute, and every dataset's type, shape and data,
/// read through hdf5-pure.
fn assert_reads_back(path: &Path, count: usize) {
    for (label, file) in [
        (
            "in-memory",
            File::from_bytes(fs::read(path).unwrap())
                .expect("hdf5-pure opens an in-memory file with shared messages"),
        ),
        (
            "positioned",
            File::open(path).expect("hdf5-pure opens a file with shared messages"),
        ),
    ] {
        for i in 0..count {
            let group = file
                .group(&format!("g{i}"))
                .unwrap_or_else(|e| panic!("{label} group g{i}: {e}"));
            let attrs = group.attrs().expect("read group attributes");
            assert_eq!(
                attrs.get(SHARED_ATTR),
                Some(&AttrValue::I64(SHARED_ATTR_VALUE)),
                "{label} g{i}/{SHARED_ATTR}"
            );
            if i == 0 {
                assert_eq!(
                    attrs.get(PRIVATE_ATTR),
                    Some(&AttrValue::I64(PRIVATE_ATTR_VALUE)),
                    "{label}: the private attribute beside the shared one"
                );
            }

            let dataset = file
                .dataset(&format!("d{i}"))
                .unwrap_or_else(|e| panic!("{label} dataset d{i}: {e}"));
            assert_eq!(
                dataset.datatype().unwrap(),
                i32_type(),
                "{label} d{i} datatype"
            );
            assert_eq!(
                dataset.shape().unwrap(),
                vec![ROWS as u64],
                "{label} d{i} shape"
            );
            assert_eq!(
                dataset.read::<i32>().unwrap(),
                dataset_values(i as i32),
                "{label} d{i} data"
            );
        }
        file.close().unwrap();
    }
}

/// The baseline: a file whose shared-message index is a list, read whole.
///
/// Before the heap lookup existed, every object past the first failed with
/// `FormatError::UnsupportedSohmReference`, so this is the case the issue is
/// about.
#[test]
#[cfg(target_endian = "little")]
fn a_list_indexed_shared_message_file_reads_back_whole() {
    let fixture = list_fixture(4);
    assert_reads_back(&fixture.path, 4);
}

#[test]
#[cfg(target_endian = "little")]
fn the_streaming_backend_resolves_shared_messages_too() {
    let fixture = list_fixture(3);
    let file = File::open(&fixture.path).expect("streaming open");
    for i in 0..3i32 {
        let group = file.group(&format!("g{i}")).unwrap();
        assert_eq!(
            group.attrs().unwrap().get(SHARED_ATTR),
            Some(&AttrValue::I64(SHARED_ATTR_VALUE))
        );
        let dataset = file.dataset(&format!("d{i}")).unwrap();
        assert_eq!(dataset.datatype().unwrap(), i32_type());
        assert_eq!(dataset.read::<i32>().unwrap(), dataset_values(i));
    }
}

/// The reader must not depend on which kind of index the file keeps: the heap ID
/// in a reference locates the message directly, and the list-to-B-tree conversion
/// changes only how a *writer* finds an equal message to share.
#[test]
#[cfg(target_endian = "little")]
fn a_btree_indexed_shared_message_file_reads_back_whole() {
    let fixture = btree_fixture();
    // The fixture is only a B-tree fixture if the file really carries the low
    // list maximum it was created with; the C library reports it back off the
    // reopened file's creation property list.
    let phase = libhdf5::File::open(&fixture.path)
        .unwrap()
        .fcpl()
        .unwrap()
        .get_shared_mesg_phase_change()
        .unwrap();
    assert_eq!(phase.max_list, 2, "the list-to-B-tree threshold");

    let image = fs::read(&fixture.path).unwrap();
    let index = bytes::sole_signature(&image, btree_v2::SIGNATURE);
    assert_eq!(
        bytes::u8_at(&image, index + btree_v2::SIGNATURE.len() + size_of::<u8>()),
        SHARED_MESSAGE_INDEX_TYPE,
    );

    assert_reads_back(&fixture.path, BTREE_FIXTURE_OBJECTS);
    let file = File::open(&fixture.path).unwrap();
    for rank in 1..=6usize {
        let dataset = file.dataset(&format!("wide/w{rank}")).unwrap();
        assert_eq!(
            dataset.shape().unwrap(),
            vec![rank as u64, rank as u64 + 1],
            "w{rank} shape"
        );
        assert_eq!(dataset.datatype().unwrap(), i32_type());
    }
}

#[cfg(target_endian = "little")]
#[rstest]
#[case::two(Sizeof::Bytes2)]
#[case::four(Sizeof::Bytes4)]
fn libhdf5_declares_a_seventeen_byte_shared_message_btree_stride_at_narrow_offsets(
    #[case] offsets: Sizeof,
) {
    let _guard = lock::libhdf5_guard();
    let fixture = btree_fixture_with_offsets(offsets);
    let file = libhdf5::File::open(&fixture.path).unwrap();
    assert_eq!(
        file.fcpl().unwrap().get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr: offsets,
            sizeof_size: Sizeof::Bytes8,
        }
    );
    file.close().unwrap();

    let image = fs::read(&fixture.path).unwrap();
    let header = bytes::sole_signature(&image, btree_v2::SIGNATURE);
    let tree_type = header + btree_v2::SIGNATURE.len() + size_of::<u8>();
    let record_size = tree_type + size_of::<u8>() + size_of::<u32>();
    assert_eq!(bytes::u8_at(&image, tree_type), SHARED_MESSAGE_INDEX_TYPE);
    assert_eq!(
        bytes::u16_at(&image, record_size),
        shared_fixture::RECORD_SIZE
    );
}

#[cfg(target_endian = "little")]
#[test]
fn a_damaged_shared_message_heap_block_is_rejected() {
    let fixture = list_fixture(4);
    let mut image = fs::read(&fixture.path).unwrap();
    let block_at = bytes::sole_signature(&image, test_util::fractal_heap::DIRECT_BLOCK_SIGNATURE);
    let name_at = image[block_at..]
        .windows(SHARED_ATTR.len())
        .position(|window| window == SHARED_ATTR.as_bytes())
        .expect("the heap block holds the shared attribute");
    image[block_at + name_at] ^= 1;
    fs::write(&fixture.path, &image).unwrap();

    for file in [
        File::from_bytes(image).unwrap(),
        File::open(&fixture.path).unwrap(),
    ] {
        let error = file.group("g1").unwrap().attrs().unwrap_err();
        assert!(
            matches!(error, Error::Format(FormatError::ChecksumMismatch { .. })),
            "{error:?}"
        );
    }
}

/// A message shared by many objects is one message: every user must read the
/// same value, and the count of users is not something the heap entry records
/// per user.
#[test]
#[cfg(target_endian = "little")]
fn one_message_shared_by_many_objects_reads_the_same_everywhere() {
    let fixture = list_fixture(12);
    assert_reads_back(&fixture.path, 12);
}

/// A chunked, filtered dataset shares its filter pipeline and its fill value with
/// the next one like it — the other two message types `H5Pset_shared_mesg_index`
/// covers — so the second dataset's pipeline is a heap reference and its chunks
/// cannot be inflated without following it.
#[test]
fn shared_filter_pipelines_and_fill_values_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sohm_filters.h5");
    let data: Vec<i32> = (0..64).collect();
    write_shared_filter_pipelines(&path, &data);

    let file = File::open(&path).unwrap();
    for i in 0..3 {
        let dataset = file.dataset(&format!("c{i}")).unwrap();
        assert_eq!(
            dataset.filters().unwrap().len(),
            1,
            "c{i} must report its shared deflate pipeline"
        );
        assert_eq!(dataset.read::<i32>().unwrap(), data, "c{i} data");
    }
}

#[test]
fn repack_preserves_datasets_with_shared_filter_pipelines() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sohm_filters.h5");
    let repacked_path = dir.path().join("repacked.h5");
    let data: Vec<i32> = (0..64).collect();
    write_shared_filter_pipelines(&path, &data);
    hdf5_pure::repack(&path, &repacked_path, &hdf5_pure::RepackOptions::default()).unwrap();

    let source = File::open(&path).unwrap();
    let repacked = File::open(&repacked_path).unwrap();
    for dataset_name in ["c0", "c1", "c2", "unwritten"] {
        let filters = repacked
            .dataset(dataset_name)
            .unwrap()
            .filter_pipeline()
            .unwrap();
        assert_eq!(filters.len(), 1, "{dataset_name}");
        assert_eq!(
            filters,
            source
                .dataset(dataset_name)
                .unwrap()
                .filter_pipeline()
                .unwrap(),
            "{dataset_name}"
        );
    }
    assert_eq!(repacked.dataset("unwritten").unwrap().chunks().unwrap(), []);
    repacked.close().unwrap();

    let file = libhdf5::File::open(&repacked_path).unwrap();
    for dataset_name in ["c0", "c1", "c2"] {
        assert_eq!(
            file.dataset(dataset_name)
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            data,
            "{dataset_name}"
        );
    }
    assert_eq!(
        file.dataset("unwritten")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        vec![-1; data.len()]
    );
}

fn write_shared_filter_pipelines(path: &Path, data: &[i32]) {
    let file = create_shared_file(path, 50, 40);
    for dataset_name in ["c0", "c1", "c2", "unwritten"] {
        let dataset = file
            .new_dataset::<i32>()
            .deflate(4)
            .chunk([16])
            .shape([data.len()])
            .fill_value(-1i32)
            .create(dataset_name)
            .expect("create filtered dataset");
        if dataset_name != "unwritten" {
            dataset.write(data).unwrap();
        }
    }
    file.close().unwrap();
}

/// Every commit on a shared-message file walks that file's index — list or
/// B-tree — to check that nothing it moves or removes is named there, so a
/// misread index shows up as a failed commit rather than as a stranded record.
///
/// Neither fixture's index references an object header (libhdf5 puts
/// even a single-user message straight in the heap here), so both commits go
/// through; what they prove is that the walk reads both index kinds.
#[rstest]
#[case::list(list_fixture(4), 4)]
#[case::btree(btree_fixture(), BTREE_FIXTURE_OBJECTS)]
fn a_commit_on_a_shared_message_file_walks_its_index_and_proceeds(
    #[case] fixture: Fixture,
    #[case] count: usize,
) {
    {
        // Release the exclusive lock before reopening the completed file on Windows.
        let session = session::open_rw(&fixture.path).expect("open a shared-message file for edit");
        session.root().create_group("added").unwrap();
        session.commit().expect("commit on a shared-message file");
    }

    let file = File::open(&fixture.path).unwrap();
    let added = file.group("added").unwrap();
    assert!(added.attrs().unwrap().is_empty());
    assert!(added.groups().unwrap().is_empty());
    assert!(added.datasets().unwrap().is_empty());
    assert!(added.named_datatypes().unwrap().is_empty());
    drop(added);
    file.close().unwrap();
    assert_reads_back(&fixture.path, count);
}

/// `repack` rewrites a shared-message file into one that shares nothing: every
/// message it resolves is written back inline, which is a faithful file (sharing
/// is a storage choice, not something a reader can name) and one this crate can
/// then edit freely.
#[test]
#[cfg(target_endian = "little")]
fn repack_rewrites_a_shared_message_file_without_sharing() {
    let fixture = list_fixture(4);
    let dst = fixture.path.with_file_name("repacked.h5");
    hdf5_pure::repack(&fixture.path, &dst, &hdf5_pure::RepackOptions::default())
        .expect("repack a shared-message file");

    assert_reads_back(&dst, 4);
    libhdf5::File::open(&dst).expect("libhdf5 opens the repacked file");
}

#[cfg(target_endian = "little")]
#[derive(Clone, Copy, Debug)]
enum DenseSharing {
    All,
    Mixed,
}

#[rstest]
#[case::all_shared(DenseSharing::All)]
#[case::private_and_shared(DenseSharing::Mixed)]
#[cfg(target_endian = "little")]
fn dense_shared_attribute_records_read_from_the_shared_heap(
    #[case] sharing: DenseSharing,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_shared_attrs.h5");
    let expected: BTreeMap<_, _> = (0..9i64)
        .map(|i| {
            let name = if matches!(sharing, DenseSharing::Mixed) && i % 2 == 0 {
                format!("a{i}_{}", "long".repeat(32))
            } else {
                format!("a{i}")
            };
            (name, AttrValue::I64(i))
        })
        .collect();
    {
        let file = match sharing {
            DenseSharing::All => create_shared_file(&path, 50, 40),
            DenseSharing::Mixed => libhdf5::File::with_options()
                .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
                .with_fcpl(|p| {
                    p.shared_mesg_phase_change(50, 40)
                        .shared_mesg_indexes(&[SharedMessageIndex {
                            message_types: SharedMessageType::ALL,
                            min_message_size: 80,
                        }])
                })
                .create(&path)
                .unwrap(),
        };
        let group = file.create_group("g").unwrap();
        for (name, value) in &expected {
            let AttrValue::I64(value) = value else {
                panic!("expected a scalar i64 attribute")
            };
            group
                .new_attr::<i64>()
                .shape(())
                .create(name.as_str())
                .unwrap()
                .write_scalar(value)
                .unwrap();
        }
        drop(group);
        file.close().unwrap();
    }
    {
        let file = libhdf5::File::open(&path).unwrap();
        let group = file.group("g").unwrap();
        let observed: BTreeMap<_, _> = group
            .attr_names()
            .unwrap()
            .into_iter()
            .map(|name| {
                let value = group.attr(&name).unwrap().read_scalar::<i64>().unwrap();
                (name, AttrValue::I64(value))
            })
            .collect();
        assert_eq!(observed, expected);
        drop(group);
        file.close().unwrap();
    }
    let image = fs::read(&path).unwrap();
    let records = btree_v2::attribute_name_root_records(&image);
    assert_eq!(records.len(), expected.len());
    assert!(
        records
            .iter()
            .any(|record| record.flags & SHARED_ATTRIBUTE_FLAG != 0)
    );
    if matches!(sharing, DenseSharing::Mixed) {
        assert!(
            records
                .iter()
                .any(|record| record.flags & SHARED_ATTRIBUTE_FLAG == 0)
        );
    }
    let file = backend.open(&path).unwrap();
    assert_eq!(
        file.group("g")
            .unwrap()
            .attrs()
            .unwrap()
            .into_iter()
            .collect::<BTreeMap<_, _>>(),
        expected
    );
    file.close().unwrap();
}

// "Version 1 Data Object Header Prefix" of the format specification, version 4.0, defines bit 1
// as the shared-message flag.
#[cfg(target_endian = "little")]
const SHARED_ATTRIBUTE_FLAG: u8 = 0x02;

#[rstest]
#[case::zero_base(0, 0)]
#[case::userblock(512, 512)]
#[case::forward_relocated(0, 512)]
#[case::backward_relocated(512, 0)]
#[cfg(target_endian = "little")]
fn shared_and_committed_messages_resolve_after_native_file_relocation(
    #[case] encoded_base: usize,
    #[case] effective_base: usize,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shared-relocated.h5");
    write_shared_committed_file(&path, encoded_base);
    let image = fs::read(&path).unwrap();
    let mut relocated = vec![0; effective_base];
    relocated.extend_from_slice(&image[encoded_base..]);
    fs::write(&path, relocated).unwrap();
    let file = backend.open(&path).unwrap();
    assert_shared_committed_messages(&file);
    file.close().unwrap();
}

#[rstest]
#[case::zero_base(0, 0, None)]
#[case::userblock(512, 512, None)]
#[case::forward_relocated(
    0,
    512,
    Some("a file whose superblock is not located at its base address is not editable in place")
)]
#[case::backward_relocated(
    512,
    0,
    Some("a file whose superblock is not located at its base address is not editable in place")
)]
#[cfg(target_endian = "little")]
fn writable_shared_and_committed_messages_retain_the_opened_frame(
    #[case] encoded_base: usize,
    #[case] effective_base: usize,
    #[case] rejected: Option<&str>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shared-writable.h5");
    write_shared_committed_file(&path, encoded_base);
    let image = fs::read(&path).unwrap();
    let mut relocated = vec![0; effective_base];
    relocated.extend_from_slice(&image[encoded_base..]);
    fs::write(&path, relocated).unwrap();
    let opened = session::open_rw(&path);
    if let Some(expected) = rejected {
        let error = opened.unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(&error, expected);
        return;
    }
    let file = opened.unwrap();
    assert_shared_committed_messages(&file);
    file.root().create_group("added").unwrap();
    file.commit().unwrap();
    assert_shared_committed_messages(&file);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_shared_committed_messages(&file);
    assert_eq!(
        file.group("added").unwrap().groups().unwrap(),
        Vec::<String>::new()
    );
    file.close().unwrap();
}

#[cfg(target_endian = "little")]
fn write_shared_committed_file(path: &Path, base: usize) {
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V18, LibraryVersion::latest())
        })
        .with_fcpl(|properties| {
            properties
                .userblock(base as u64)
                .shared_mesg_phase_change(50, 40)
                .shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::ALL,
                    min_message_size: 1,
                }])
        })
        .create(path)
        .unwrap();
    write_shared_objects(&file, 2);
    let group = file.group("g0").unwrap();
    for index in 0..9i64 {
        group
            .new_attr::<i64>()
            .shape(())
            .create(format!("dense{index}").as_str())
            .unwrap()
            .write_scalar(&index)
            .unwrap();
    }
    assert_eq!(
        group.attr("dense8").unwrap().read_scalar::<i64>().unwrap(),
        8
    );
    drop(group);
    let datatype = libhdf5::Datatype::from_type::<i32>().unwrap();
    file.commit_datatype("integer_type", &datatype).unwrap();
    let dataset = file
        .new_dataset_builder()
        .empty_as(&datatype)
        .shape([3])
        .create("typed")
        .unwrap();
    dataset.write(&[11, 13, 17]).unwrap();
    assert!(dataset.dtype().unwrap().is_committed());
    assert_eq!(dataset.read_raw::<i32>().unwrap(), [11, 13, 17]);
    assert_eq!(
        file.dataset("d1").unwrap().read_raw::<i32>().unwrap(),
        dataset_values(1)
    );
    drop(dataset);
    drop(datatype);
    file.close().unwrap();
    bytes::sole_signature(&fs::read(path).unwrap(), shared_fixture::TABLE_SIGNATURE);
}

/// libhdf5 writes the file and reads each dataset as the oracle.
#[rstest]
#[case::version_1(LibraryVersion::Earliest, ObjectHeaderVersion::One)]
#[case::version_2(LibraryVersion::V18, ObjectHeaderVersion::Two)]
#[cfg(target_endian = "little")]
fn committed_and_heap_shared_messages_resolve_from_either_header_version(
    #[case] low: LibraryVersion,
    #[case] version: ObjectHeaderVersion,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("committed-and-heap.h5");
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_bounds(low, LibraryVersion::latest()))
        .with_fcpl(|properties| {
            properties.shared_mesg_indexes(&[SharedMessageIndex {
                message_types: SharedMessageType::SIMPLE_DATASPACE,
                min_message_size: 1,
            }])
        })
        .create(&path)
        .unwrap();
    let datatype = libhdf5::Datatype::from_type::<i32>().unwrap();
    file.commit_datatype("integer_type", &datatype).unwrap();
    for (name, values) in COMMITTED_DATASETS {
        file.new_dataset_builder()
            .empty_as(&datatype)
            .shape([values.len()])
            .create(name)
            .unwrap()
            .write(&values)
            .unwrap();
    }
    let native =
        COMMITTED_DATASETS.map(|(name, _)| file.dataset(name).unwrap().read_raw::<i32>().unwrap());
    let committed = c_object::header_address(&file, "integer_type");
    let user = c_object::header_address(&file, COMMITTED_DATASETS[1].0);
    drop(datatype);
    file.close().unwrap();

    let image = fs::read(&path).unwrap();
    assert_eq!(object_header(&image, committed).version, version);
    let user = object_header(&image, user);
    assert_eq!(user.version, version);
    assert_eq!(
        shared_location(&user, MessageType::DATATYPE),
        SharedLocation::ObjectHeader(RelativeAddress::new(committed))
    );
    assert!(matches!(
        shared_location(&user, MessageType::DATASPACE),
        SharedLocation::SohmHeap(_)
    ));

    let pure = File::open(&path).unwrap();
    for ((name, _), values) in COMMITTED_DATASETS.into_iter().zip(native) {
        let dataset = pure.dataset(name).unwrap();
        assert_eq!(dataset.datatype().unwrap(), i32_type());
        assert_eq!(dataset.shape().unwrap(), [values.len() as u64]);
        assert_eq!(dataset.read::<i32>().unwrap(), values);
    }
    pure.close().unwrap();
}

#[cfg(target_endian = "little")]
fn object_header(image: &[u8], address: u64) -> ObjectHeader {
    hdf5_pure_metadata::__private::object_header::parse(
        image,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        FormatWidths::EIGHT,
    )
    .unwrap()
}

#[cfg(target_endian = "little")]
fn shared_location(header: &ObjectHeader, msg_type: MessageType) -> SharedLocation {
    let message = header
        .messages
        .iter()
        .find(|message| message.msg_type == msg_type)
        .unwrap();
    assert!(message.flags.is_shared());
    SharedMessageRef::decode_prefix(&message.data, WIDTHS)
        .unwrap()
        .into_value()
        .location
}

#[cfg(target_endian = "little")]
const COMMITTED_DATASETS: [(&str, [i32; 3]); 2] = [("a", [11, 13, 17]), ("b", [19, 23, 29])];
#[cfg(target_endian = "little")]
const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

#[cfg(target_endian = "little")]
fn assert_shared_committed_messages(file: &File) {
    let expected: BTreeMap<_, _> = (0..9i64)
        .map(|index| (format!("dense{index}"), AttrValue::I64(index)))
        .chain([
            (SHARED_ATTR.into(), AttrValue::I64(SHARED_ATTR_VALUE)),
            (PRIVATE_ATTR.into(), AttrValue::I64(PRIVATE_ATTR_VALUE)),
        ])
        .collect();
    assert_eq!(
        file.group("g0")
            .unwrap()
            .attrs()
            .unwrap()
            .into_iter()
            .collect::<BTreeMap<_, _>>(),
        expected
    );
    let shared = file.dataset("d1").unwrap();
    assert_eq!(shared.datatype().unwrap(), i32_type());
    assert_eq!(shared.shape().unwrap(), [ROWS as u64]);
    assert_eq!(shared.read::<i32>().unwrap(), dataset_values(1));
    let committed = file.dataset("typed").unwrap();
    assert_eq!(committed.datatype().unwrap(), i32_type());
    assert_eq!(committed.shape().unwrap(), [3]);
    assert_eq!(committed.read::<i32>().unwrap(), [11, 13, 17]);
}

#[rstest]
#[case::zero_base(0)]
#[case::userblock(512)]
#[cfg(target_endian = "little")]
fn unreadable_shared_tables_are_rejected_at_open(
    #[case] base: usize,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shared-corrupt.h5");
    write_shared_committed_file(&path, base);
    let mut image = fs::read(&path).unwrap();
    let table = bytes::sole_signature(&image, shared_fixture::TABLE_SIGNATURE);
    image[table] = 0;
    fs::write(&path, image).unwrap();

    let native_err = libhdf5::File::open(&path).unwrap_err();
    assert!(
        native_err.contains_major(MajorErrorCode::SharedObjectHeaderMessage),
        "{native_err}"
    );
    assert!(
        native_err.contains_minor(MinorErrorCode::CantProtect),
        "{native_err}"
    );

    let error = backend.open(&path).unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::InvalidSohmTableSignature)),
        "{error:?}"
    );
    let error = File::open(&path).unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::InvalidSohmTableSignature)),
        "{error:?}"
    );
    let error = File::open_swmr(&path).unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::InvalidSohmTableSignature)),
        "{error:?}"
    );
    let error = session::open_rw(&path).unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::InvalidSohmTableSignature)),
        "{error:?}"
    );
}
