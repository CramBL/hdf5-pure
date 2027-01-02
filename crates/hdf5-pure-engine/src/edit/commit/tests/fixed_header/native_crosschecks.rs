use alloc::collections::BTreeSet;
use std::fs;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use rstest::rstest;
use test_util::disk_log;
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;

use super::dataset_appends;
use super::support;
use crate::edit::AppendBuilder;
use crate::edit::object_header;
use crate::error::Error;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::{ChunkIndex, File, FileBuilder, SyncPolicy};

#[rstest]
#[case::unfiltered(false)]
#[case::filtered_fletcher32(true)]
fn btree_v1_chunked_overwrite_power_loss_replay_preserves_all_old_or_all_new_values(
    #[case] filtered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v1_power_loss.h5");
    let old_values: Vec<i32> = (0..64).collect();
    let new_values: Vec<i32> = (500..564).collect();
    {
        let native = file::libhdf5_create_v18_only(&path);
        let mut builder = native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([16])
            .shape([64]);
        if filtered {
            builder = builder.fletcher32();
        }
        builder.create("data").unwrap().write(&old_values).unwrap();
        native.close().unwrap();
    }

    let check = File::open(&path).unwrap();
    assert_eq!(
        check.dataset("data").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::BTreeV1)
    );
    check.close().unwrap();

    let header_addr = support::dataset_header_address(&path, "data");
    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let widths = engine.context.widths();
    let base_map = engine.context.address_map();
    let base_bytes = engine.image.disk_bytes().unwrap();

    let mut builder = DatasetBuilder::new("");
    builder.with_data::<i32>(&new_values);
    engine
        .stage_dataset_write(&ObjectPathBuf::parse("data").unwrap(), builder)
        .unwrap();
    disk_log::start();
    engine.commit().unwrap();
    let recording = disk_log::finish();
    engine.close_session(false).unwrap();
    drop(engine);

    let trace = PowerLossTrace::parse(base_bytes, &recording).unwrap();
    let mut observed = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        object_header::read_oh_chunks(
            &BytesSource::new(state.bytes()),
            header_addr,
            base_map,
            widths,
        )
        .map_err(|error| format!("object header unreadable: {error:?}"))?;
        let file = File::from_bytes(state.bytes().to_vec())
            .map_err(|error| format!("File::from_bytes failed: {error:?}"))?;
        let values = file
            .dataset("data")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<i32>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        if values == old_values {
            observed.insert("old");
            Ok(())
        } else if values == new_values {
            observed.insert("new");
            Ok(())
        } else {
            Err(format!("partial chunk mix observed: {values:?}"))
        }
    });
    report.assert_clean("btree-v1-chunked-overwrite");
    assert_eq!(observed, BTreeSet::from(["old", "new"]));

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        new_values
    );
    native.close().unwrap();
}

#[rstest]
#[case::single_unfiltered(Some(8), 8, false)]
#[case::single_filtered(Some(8), 8, true)]
#[case::fixed_unfiltered(Some(32), 8, false)]
#[case::fixed_filtered(Some(32), 8, true)]
#[case::extensible_unfiltered(None, 8, false)]
#[case::extensible_filtered(None, 8, true)]
fn fixed_header_staged_append_with_hard_links_and_attrs_matches_libhdf5(
    #[case] max_elems: Option<usize>,
    #[case] chunk_elems: usize,
    #[case] filtered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_append_interop.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let base = native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([chunk_elems]);
        let mut builder = match max_elems {
            Some(max) => base.shape((chunk_elems..=max,)),
            None => base.shape((3..,)),
        };
        if filtered {
            builder = builder.fletcher32();
        }
        let ds = builder.create("a").unwrap();
        if max_elems.is_some() {
            ds.resize((3,)).unwrap();
        }
        ds.write(&[0_i32, 1, 2]).unwrap();
        native.link_hard("a", "b").unwrap();
        native.close().unwrap();
    }

    let header_addr = support::dataset_header_address(&path, "a");
    let first_append: Vec<i32> = vec![3, 4];
    let second_append: Vec<i32> = if max_elems == Some(8) {
        vec![5, 6, 7]
    } else {
        (5..19).collect()
    };
    let expected: Vec<i32> = [0_i32, 1, 2]
        .into_iter()
        .chain(first_append.iter().copied())
        .chain(second_append.iter().copied())
        .collect();

    {
        let session = crate::reader::test_util::open_rw(&path).unwrap();
        session
            .dataset("a")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&first_append);
            })
            .unwrap();
        session
            .dataset("b")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&second_append);
            })
            .unwrap();
        session
            .dataset("b")
            .unwrap()
            .set_attr("note", AttrValue::String("n".repeat(320)))
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    assert_eq!(support::dataset_header_address(&path, "a"), header_addr);
    assert_eq!(support::dataset_header_address(&path, "b"), header_addr);

    let pure = File::open(&path).unwrap();
    assert_eq!(pure.dataset("a").unwrap().read::<i32>().unwrap(), expected);
    assert_eq!(pure.dataset("b").unwrap().read::<i32>().unwrap(), expected);
    assert_eq!(
        crate::reader::attrs_map(pure.dataset("a").unwrap().attrs().unwrap())["note"],
        AttrValue::String("n".repeat(320))
    );
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        expected
    );
    assert_eq!(
        native.dataset("b").unwrap().read_raw::<i32>().unwrap(),
        expected
    );
    native.close().unwrap();
}

#[rstest]
#[case::single_unfiltered(Some(4), false)]
#[case::single_filtered(Some(4), true)]
#[case::fixed_unfiltered(Some(16), false)]
#[case::fixed_filtered(Some(16), true)]
#[case::extensible_unfiltered(None, false)]
#[case::extensible_filtered(None, true)]
fn immediate_append_on_split_chunk_zero_dataspace_from_empty_matches_libhdf5(
    #[case] max_elems: Option<usize>,
    #[case] filtered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split_chunk_zero_empty_interop.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let base = native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([4]);
        let mut builder = match max_elems {
            Some(max) => base.shape((4..=max,)),
            None => base.shape((0..,)),
        };
        if filtered {
            builder = builder.fletcher32();
        }
        let ds = builder.create("data").unwrap();
        if max_elems.is_some() {
            ds.resize((0,)).unwrap();
        }
        native.close().unwrap();
    }

    let header_addr = support::dataset_header_address(&path, "data");
    {
        let session = crate::reader::test_util::open_rw(&path).unwrap();
        session
            .dataset("data")
            .unwrap()
            .set_attr("pad", AttrValue::String("p".repeat(320)))
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    {
        let engine = support::open_engine(
            &path,
            SyncPolicy::Always,
            None,
            MetadataCacheConfig::disabled(),
        );
        let chunks = support::read_object_chunks(&engine, header_addr);
        assert_eq!(chunks.len(), 2);
        let mut chunk0_types = Vec::new();
        let (_, mut pos) = chunks[0].message_region();
        while let Some(record) = chunks[0].next_record(pos).unwrap() {
            pos = record.range().end;
            chunk0_types.push(record.msg_type());
        }
        assert!(chunk0_types.contains(&MessageType::DATASPACE));
    }

    let expected: Vec<i32> = if max_elems == Some(4) {
        vec![1, 2, 3, 4]
    } else {
        (1..=11).collect()
    };
    {
        let session = crate::reader::test_util::open_rw(&path).unwrap();
        let mut ds = session.dataset("data").unwrap();
        ds.append(&expected[..2]).unwrap();
        let mut appender = ds.buffered_appender().unwrap();
        appender.append(&expected[2..3]).unwrap();
        appender.append(&expected[3..]).unwrap();
        appender.finish().unwrap();
        drop(ds);
        session.close().unwrap();
    }

    assert_eq!(support::dataset_header_address(&path, "data"), header_addr);
    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("data").unwrap().read::<i32>().unwrap(),
        expected
    );
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        expected
    );
    native.close().unwrap();
}

#[rstest]
#[case::single(MaxExtent::fixed(4).unwrap())]
#[case::fixed(MaxExtent::fixed(16).unwrap())]
#[case::extensible(MaxExtent::unlimited())]
fn immediate_append_on_continuation_chunk_dataspace_fallback_matches_libhdf5(
    #[case] max_extent: MaxExtent,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("continuation_dataspace_interop.h5");
    dataset_appends::write_tight_chunk_zero_appendable_file(&path, &[], 4, max_extent, true);

    let expected: Vec<i32> = if max_extent.size() == Some(4) {
        vec![10, 20, 30, 40]
    } else {
        (10..=110).step_by(10).collect()
    };
    {
        let session = crate::reader::test_util::open_rw(&path).unwrap();
        let mut ds = session.dataset("data").unwrap();
        ds.append(&expected[..2]).unwrap();
        let mut appender = ds.buffered_appender().unwrap();
        appender.append(&expected[2..]).unwrap();
        appender.finish().unwrap();
        drop(ds);
        session.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("data").unwrap().read::<i32>().unwrap(),
        expected
    );
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        expected
    );
    native.close().unwrap();
}

#[test]
fn phase_zero_rejects_sparse_chunk_grid_staged_append_with_zero_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse_append.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([4])
            .shape((12..,))
            .create("sparse")
            .unwrap();
        native.close().unwrap();
    }
    let before = fs::read(&path).unwrap();

    let mut engine = support::open_engine(
        &path,
        SyncPolicy::Always,
        Some(WriteBuffering::Unbuffered),
        MetadataCacheConfig::disabled(),
    );
    let mut builder = AppendBuilder::new();
    builder.append::<i32>(&[1, 2]);
    engine
        .stage_dataset_append(&ObjectPathBuf::parse("sparse").unwrap(), builder)
        .unwrap();
    disk_log::start();
    let err = engine.commit().unwrap_err();
    let rec = disk_log::finish();
    assert!(rec.operations.is_empty());
    assert!(matches!(
        err,
        Error::AppendUnsupported("dataset has a sparse or inconsistent chunk grid; cannot append")
    ));
    engine.close_session(false).unwrap();
    drop(engine);
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn staged_append_on_version_one_header_updates_dataset_at_fixed_address() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_header_append.h5");
    {
        let native = file::libhdf5_create_earliest(&path);
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .chunk([4])
            .shape((4..,))
            .create("data")
            .unwrap()
            .write(&[1_i32, 2, 3, 4])
            .unwrap();
        native.close().unwrap();
    }

    let before_addr = support::dataset_header_address(&path, "data");
    let session = crate::reader::test_util::open_rw(&path).unwrap();
    session
        .dataset("data")
        .unwrap()
        .append_staged(|b| {
            b.append::<i32>(&[5, 6]);
        })
        .unwrap();
    session.commit().unwrap();
    session.close().unwrap();

    assert_eq!(support::dataset_header_address(&path, "data"), before_addr);
    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("data").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3, 4, 5, 6]
    );
    native.close().unwrap();
}

#[test]
fn repeated_small_staged_appends_truncate_on_close_for_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("small_staged_append_crosscheck.h5");
    let initial: Vec<u64> = (0..40).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("rows")
        .with_data::<u64>(&initial)
        .with_shape(&[40])
        .with_chunks(&[64])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let total_appends = 10u64;
    let session = File::open_rw(&path).unwrap();
    for step in 0..total_appends {
        let next_value = 40 + step;
        session
            .dataset("rows")
            .unwrap()
            .append_staged(|append| {
                append.append::<u64>(&[next_value]);
            })
            .unwrap();
        session.commit().unwrap();
    }
    let len_before_close = fs::metadata(&path).unwrap().len();
    session.close().unwrap();

    let len_after_close = fs::metadata(&path).unwrap().len();
    assert!(len_after_close < len_before_close);
    let expected: Vec<u64> = (0..40 + total_appends).collect();

    let pure = File::open(&path).unwrap();
    assert_eq!(pure.file_size(), len_after_close);
    assert_eq!(
        pure.dataset("rows").unwrap().read::<u64>().unwrap(),
        expected
    );
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(
        native.dataset("rows").unwrap().read_raw::<u64>().unwrap(),
        expected
    );
    native.close().unwrap();
}
