use std::fs;
use std::path::Path;

use hdf5_pure::{ChunkIndex, Error, FileBuilder, UserblockSize};
use rstest::rstest;
use test_util_hdf5::dataset::{self, AppendInteropFixture, Unlimited};
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

#[test]
fn pure_creates_pure_appends_c_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    AppendInteropFixture::filtered_pure(12, 4).write(&path);
    // Aligned append (12 -> 20) then unaligned (20 -> 27).
    dataset::pure_append_staged(&path, "d", &(12..20).collect::<Vec<_>>());
    dataset::pure_append_staged(&path, "d", &(20..27).collect::<Vec<_>>());
    let expected: Vec<i32> = (0..27).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
#[cfg(target_endian = "little")]
fn c_creates_pure_appends_both_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    AppendInteropFixture::filtered_libhdf5(20, 5).write(&path);
    dataset::pure_append_staged(&path, "d", &(20..33).collect::<Vec<_>>()); // unaligned 20 -> 33
    let expected: Vec<i32> = (0..33).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
#[cfg(target_endian = "little")]
fn c_partial_tail_replacement_preserves_values() {
    let path = test_util::temp::temp_path("partial-tail.h5");
    AppendInteropFixture::filtered_libhdf5(7, 5).write(&path);
    dataset::pure_append_staged(&path, "d", &[7, 8]);
    dataset::pure_append_staged(&path, "d", &[9, 10, 11, 12]);
    let expected: Vec<i32> = (0..13).collect();
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
}

#[test]
#[cfg(target_endian = "little")]
fn c_incompressible_kept_chunks_filter_mask_preserved() {
    // libhdf5 stores incompressible chunks uncompressed with a nonzero filter mask. Appending
    // preserves each kept chunk's mask in the rebuilt index so libhdf5 reads those chunks raw.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // 8 chunks of 5, all incompressible.
    let base = AppendInteropFixture::incompressible_libhdf5(0xABCD_1234, 40, 5).write(&path);

    let extra = dataset::incompressible(0x5555_AAAA, 17); // unaligned append (40 -> 57)
    dataset::pure_append_staged(&path, "d", &extra);

    let mut expected = base.clone();
    expected.extend_from_slice(&extra);
    assert_eq!(
        dataset::read_libhdf5::<i32>(&path, "d"),
        expected,
        "C must read the kept incompressible chunks intact"
    );
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
}

#[test]
#[cfg(target_endian = "little")]
fn append_to_c_empty_extensible() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // C creates an empty (0-length) resizable filtered dataset.
    Unlimited::<i32>::new("d", &[], 4)
        .filters(dataset::SHUFFLE_DEFLATE_6)
        .libhdf5_create(&path);
    dataset::pure_append_staged(&path, "d", &(0..10).collect::<Vec<_>>());
    let expected: Vec<i32> = (0..10).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
fn pure_unfiltered_append_c_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    AppendInteropFixture::unfiltered_pure(10, 4).write(&path);
    dataset::pure_append_staged(&path, "d", &(10..23).collect::<Vec<_>>());
    let expected: Vec<i32> = (0..23).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
fn userblock_append_c_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    Unlimited::new("d", &(0..10).collect::<Vec<i32>>(), 4)
        .filters(dataset::SHUFFLE_DEFLATE_6)
        .add_to(&mut b);
    b.write(&path).unwrap();
    dataset::pure_append_staged(&path, "d", &(10..21).collect::<Vec<_>>()); // unaligned
    let expected: Vec<i32> = (0..21).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
fn large_paged_ea_append_c_reads() {
    // Append enough chunks (chunk length 1) that the rebuilt Extensible Array uses
    // super blocks / paged data blocks, then confirm the C library reads it back.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    AppendInteropFixture::filtered_pure(64, 1).write(&path);
    dataset::pure_append_staged(&path, "d", &(64..4096).collect::<Vec<_>>());
    let expected: Vec<i32> = (0..4096).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[rstest]
#[case::unfiltered(None)]
#[case::deflate(Some(6))]
fn btree_v1_partial_tail_rejects_staged_append_and_keeps_file_bytes(
    #[case] deflate: Option<u8>,
    #[values(3, 6)] current_len: i32,
    #[values(1, 6)] appended_len: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let stored: Vec<i32> = (0..current_len).collect();
    create_btree_v1_dataset(&path, &stored, deflate);
    let before = fs::read(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));
    dataset
        .append_staged(|builder| {
            builder.append(&vec![-1_i32; appended_len]);
        })
        .unwrap();
    assert_btree_v1_partial_tail_unsupported(&file.commit().unwrap_err());
    assert_eq!(dataset.read::<i32>().unwrap(), stored);
    drop(dataset);
    file.close().unwrap();

    assert!(fs::read(&path).unwrap() == before, "the file changed");
}

#[test]
fn session_commits_overwrite_and_append_after_rejecting_btree_v1_partial_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    create_btree_v1_dataset(&path, &[0, 1, 2, 3, 4, 5], None);

    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset
        .append_staged(|builder| {
            builder.append(&[-1_i32]);
        })
        .unwrap();
    assert_btree_v1_partial_tail_unsupported(&file.commit().unwrap_err());

    dataset.write(&[10_i32, 11, 12, 13, 14, 15]).unwrap();
    dataset
        .append_staged(|builder| {
            builder.append(&[16_i32, 17, 18]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(dataset);
    file.close().unwrap();

    let expected: Vec<i32> = (10..19).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
fn overwrite_after_staged_append_replaces_btree_v1_partial_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    create_btree_v1_dataset(&path, &[0, 1, 2, 3, 4, 5], None);

    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset
        .append_staged(|builder| {
            builder.append(&[6_i32, 7, 8]);
        })
        .unwrap();
    let expected: Vec<i32> = (10..19).collect();
    dataset.write(&expected).unwrap();
    file.commit().unwrap();
    drop(dataset);
    file.close().unwrap();

    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

fn create_btree_v1_dataset(path: &Path, values: &[i32], deflate: Option<u8>) {
    let file = libhdf5::File::create(path).unwrap();
    let mut builder = file
        .new_dataset_builder()
        .empty_as(ByteOrder::LittleEndian.i32_datatype())
        .shape((values.len()..,))
        .chunk([4]);
    if let Some(level) = deflate {
        builder = builder.deflate(level);
    }
    builder.create("d").unwrap().write(values).unwrap();
    file.close().unwrap();
}

#[track_caller]
fn assert_btree_v1_partial_tail_unsupported(error: &Error) {
    let Error::AppendUnsupported(reason) = error else {
        panic!("expected AppendUnsupported, got {error:?}");
    };
    assert_eq!(
        *reason,
        "append to a partly filled last chunk requires a single-chunk, Fixed Array, or \
         Extensible Array index"
    );
}
