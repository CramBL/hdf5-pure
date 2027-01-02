//! Owned-handle write surface (issue #148, phase 2b): overwrite values, edit
//! attributes, create subgroups, and delete objects through owned handles on a
//! `File::open_rw` file, applied by `File::commit`. Immediate appends are covered
//! in `owned_append.rs`.

use core::num::NonZeroU64;
use std::fs;
use std::path::Path;

use hdf5_pure::{AttrValue, Error, File, FileBuilder, FormatError, MaxExtent};
use rstest::rstest;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2::Header;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::assertion;
use test_util_hdf5::file_builder;
use test_util_hdf5::session;

#[test]
fn write_overwrites_values_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = session::open_rw(&path).unwrap();
    {
        let mut ds = file.dataset("d").unwrap();
        ds.write(&[10i32, 20, 30]).unwrap(); // staged (same shape)
    }
    // Staged: not visible until commit.
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
}

#[test]
fn set_and_remove_attr() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = session::open_rw(&path).unwrap();
    {
        let mut ds = file.dataset("d").unwrap();
        ds.set_attr("count", AttrValue::I64(42)).unwrap();
        ds.set_attr("unit", AttrValue::String("m/s".into()))
            .unwrap();
    }
    file.commit().unwrap();
    let attrs = test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap());
    assert_eq!(attrs.get("count"), Some(&AttrValue::I64(42)));
    assert_eq!(attrs.get("unit"), Some(&AttrValue::String("m/s".into())));

    {
        let mut ds = file.dataset("d").unwrap();
        ds.remove_attr("count").unwrap();
    }
    file.commit().unwrap();
    assert!(
        !test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap())
            .contains_key("count")
    );
}

#[test]
fn create_group_and_delete_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = session::open_rw(&path).unwrap();

    file.root().create_group("newgrp").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.group("newgrp").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );

    file.root().delete("d").unwrap();
    file.commit().unwrap();
    assertion::path_not_found(file.dataset("d").unwrap_err(), "d");
}

#[test]
fn writes_on_readonly_file_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let bytes = fs::read(&path).unwrap();
    let file = File::from_bytes(bytes).unwrap();
    let mut ds = file.dataset("d").unwrap();
    assert!(matches!(ds.write(&[9i32]), Err(Error::ReadOnly)));
    assert!(matches!(
        ds.set_attr("x", AttrValue::I64(1)),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(file.commit(), Err(Error::ReadOnly)));
    assert!(matches!(
        file.root().create_group("g"),
        Err(Error::ReadOnly)
    ));
}

#[test]
fn create_dataset_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = session::open_rw(&path).unwrap();
    file.root()
        .create_dataset("new", |b| {
            b.with_data::<i32>(&[7, 8, 9]).with_shape(&[3]);
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("new").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9]
    );
}

#[test]
fn create_file_and_build_through_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("new.h5");
    let file = File::create(&path).unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_data::<i32>(&[1, 2, 3]).with_shape(&[3]);
        })
        .unwrap();
    file.root().create_group("grp").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        file.group("grp").unwrap().datasets().unwrap(),
        Vec::<String>::new()
    );
    // Reopen read-only to confirm it persisted as a valid file.
    drop(file);
    let ro = File::open(&path).unwrap();
    assert_eq!(
        ro.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn copy_dataset_within_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    file_builder::write_i32_dataset(&path, "d", &[1, 2, 3]);
    let file = session::open_rw(&path).unwrap();
    file.copy("d", "d_copy").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.dataset("d_copy").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    // Original is untouched.
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[rstest]
#[case::scalar_contiguous(&[], None, vec![1.0], vec![9.5])]
#[case::rank_one_contiguous(&[4], None, vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0])]
#[case::rank_two_contiguous(&[2, 2], None, vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0])]
#[case::rank_three_contiguous(
    &[2, 3, 2],
    None,
    (0..12).map(f64::from).collect(),
    (100..112).map(f64::from).collect(),
)]
#[case::rank_one_chunked(&[4], Some(&[2][..]), vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0])]
#[case::rank_two_chunked(&[2, 2], Some(&[1, 2][..]), vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0])]
#[case::rank_three_chunked(
    &[2, 3, 2],
    Some(&[1, 2, 2][..]),
    (0..12).map(f64::from).collect(),
    (100..112).map(f64::from).collect(),
)]
#[case::zero_length_rank_one_contiguous(&[0], None, Vec::new(), Vec::new())]
#[case::zero_length_rank_two_contiguous(&[2, 0], None, Vec::new(), Vec::new())]
#[case::zero_length_rank_two_chunked(&[2, 0], Some(&[1, 1][..]), Vec::new(), Vec::new())]
fn write_preserves_shape_and_updates_values_across_ranks_and_layouts(
    #[case] shape: &[u64],
    #[case] chunks: Option<&[u64]>,
    #[case] initial: Vec<f64>,
    #[case] updated: Vec<f64>,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shaped.h5");
    write_f64_dataset(&path, "d", shape, chunks, &initial);

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    ds.write(&updated).unwrap();
    assert_eq!(ds.shape().unwrap(), shape);
    assert_eq!(ds.read::<f64>().unwrap(), initial);

    file.commit().unwrap();
    assert_eq!(ds.shape().unwrap(), shape);
    assert_eq!(ds.read::<f64>().unwrap(), updated);
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("d").unwrap();
    assert_eq!(ds.shape().unwrap(), shape);
    assert_eq!(ds.read::<f64>().unwrap(), updated);
    drop(ds);
    reopened.close().unwrap();
}

#[rstest]
#[case::scalar_empty(&[], vec![1.0], Vec::new(), vec![9.0], 8, 0)]
#[case::scalar_too_many(&[], vec![1.0], vec![1.0, 2.0], vec![9.0], 8, 16)]
#[case::rank_one_too_few(&[4], vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0], vec![10.0, 20.0, 30.0, 40.0], 32, 16)]
#[case::rank_one_too_many(
    &[4],
    vec![1.0, 2.0, 3.0, 4.0],
    vec![1.0, 2.0, 3.0, 4.0, 5.0],
    vec![10.0, 20.0, 30.0, 40.0],
    32,
    40,
)]
#[case::rank_two_too_few(&[2, 2], vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, 3.0], vec![5.0, 6.0, 7.0, 8.0], 32, 24)]
#[case::rank_two_too_many(
    &[2, 2],
    vec![1.0, 2.0, 3.0, 4.0],
    vec![1.0, 2.0, 3.0, 4.0, 5.0],
    vec![5.0, 6.0, 7.0, 8.0],
    32,
    40,
)]
#[case::rank_three_too_few(
    &[2, 3, 2],
    (0..12).map(f64::from).collect(),
    (0..11).map(f64::from).collect(),
    (100..112).map(f64::from).collect(),
    96,
    88,
)]
#[case::rank_three_too_many(
    &[2, 3, 2],
    (0..12).map(f64::from).collect(),
    (0..13).map(f64::from).collect(),
    (100..112).map(f64::from).collect(),
    96,
    104,
)]
#[case::zero_length_nonempty(&[2, 0], Vec::new(), vec![1.0], Vec::new(), 0, 8)]
fn write_rejects_mismatched_element_count_before_staging(
    #[case] shape: &[u64],
    #[case] initial: Vec<f64>,
    #[case] invalid: Vec<f64>,
    #[case] valid: Vec<f64>,
    #[case] expected_bytes: u64,
    #[case] actual_bytes: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mismatch.h5");
    write_f64_dataset(&path, "d", shape, None, &initial);

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    let error = ds.write(&invalid).unwrap_err();
    assert_logical_shape_data_mismatch(error, expected_bytes, actual_bytes, 8);
    assert!(!file.has_staged_edits());
    assert_eq!(ds.shape().unwrap(), shape);
    assert_eq!(ds.read::<f64>().unwrap(), initial);

    ds.write(&valid).unwrap();
    assert!(file.has_staged_edits());
    file.commit().unwrap();
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("d").unwrap();
    assert_eq!(ds.shape().unwrap(), shape);
    assert_eq!(ds.read::<f64>().unwrap(), valid);
    drop(ds);
    reopened.close().unwrap();
}

#[test]
fn write_rejection_leaves_file_bytes_and_prior_staged_edits_intact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("untouched.h5");
    write_f64_dataset(&path, "d", &[2, 2], None, &[1.0, 2.0, 3.0, 4.0]);
    let before = fs::read(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    assert_logical_shape_data_mismatch(ds.write(&[1.0_f64, 2.0, 3.0]).unwrap_err(), 32, 24, 8);
    assert!(!file.has_staged_edits());
    drop(ds);
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);

    let file = session::open_rw(&path).unwrap();
    file.root().create_group("kept").unwrap();
    let mut ds = file.dataset("d").unwrap();
    assert_logical_shape_data_mismatch(ds.write(&[1.0_f64, 2.0, 3.0]).unwrap_err(), 32, 24, 8);
    assert!(file.has_staged_edits());
    file.commit().unwrap();
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().groups().unwrap(), vec!["kept"]);
    let ds = reopened.dataset("d").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2, 2]);
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    drop(ds);
    reopened.close().unwrap();
}

#[test]
fn write_after_staged_append_checks_and_uses_grown_shape() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_then_write.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("series").unwrap();
    ds.append_staged(|append| {
        append.append::<i32>(&[5, 6]);
    })
    .unwrap();

    let error = ds.write(&[10_i32, 20, 30, 40]).unwrap_err();
    assert_logical_shape_data_mismatch(error, 24, 16, 4);
    assert!(file.has_staged_edits());

    ds.write(&[10_i32, 20, 30, 40, 50, 60]).unwrap();
    file.commit().unwrap();
    drop(ds);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let ds = reopened.dataset("series").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![6]);
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30, 40, 50, 60]);
    drop(ds);
    reopened.close().unwrap();
}

#[test]
fn write_rejects_null_dataspace_dataset_before_staging() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("null_space.h5");
    let before = build_null_dataspace_file();
    fs::write(&path, &before).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    assertion::edit_unsupported(
        &ds.write::<f64>(&[]).unwrap_err(),
        "cannot overwrite a dataset with a null dataspace",
    );
    assertion::edit_unsupported(
        &ds.write(&[1.0_f64]).unwrap_err(),
        "cannot overwrite a dataset with a null dataspace",
    );
    assert!(!file.has_staged_edits());
    drop(ds);
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn write_on_multidimensional_dataset_rejects_datatype_mismatch_at_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dtype_mismatch.h5");
    write_f64_dataset(&path, "d", &[2, 2], None, &[1.0, 2.0, 3.0, 4.0]);
    let before = fs::read(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let mut ds = file.dataset("d").unwrap();
    ds.write(&[1_i32, 2, 3, 4]).unwrap();
    assert!(file.has_staged_edits());
    assertion::edit_unsupported(
        &file.commit().unwrap_err(),
        "dataset overwrite datatype does not match the on-disk dataset (overwrite, not retype)",
    );
    assert!(!file.has_staged_edits());
    drop(ds);
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
}

fn write_f64_dataset(
    path: &Path,
    dataset_name: &str,
    shape: &[u64],
    chunks: Option<&[u64]>,
    values: &[f64],
) {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset(dataset_name)
        .with_data(values)
        .with_shape(shape);
    if let Some(chunks) = chunks {
        dataset.with_chunks(chunks);
    }
    builder.write(path).unwrap();
}

fn assert_logical_shape_data_mismatch(error: Error, expected: u64, actual: u64, element_size: u64) {
    let Error::Format(actual_error) = error else {
        panic!("expected FormatError::LogicalShapeDataMismatch, got {error:?}");
    };
    assert_eq!(
        actual_error,
        FormatError::LogicalShapeDataMismatch {
            expected,
            actual,
            element_size: NonZeroU64::new(element_size).unwrap(),
        }
    );
}

fn build_null_dataspace_file() -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let dataset = image.append(
        &Header::new()
            .messages([
                Message::new(
                    MessageType::DATASPACE,
                    &dataspace::v2(0, dataspace::Flags::NONE, dataspace::Kind::NULL, &[], None),
                ),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::contiguous(u64::MAX, 0),
                ),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
            ))
            .build(),
    );
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}
