use std::collections::BTreeSet;

use rstest::rstest;
use test_util::disk_log;
use test_util::power_loss::{PowerLossConfig, PowerLossTrace};
use test_util_hdf5::file;

use super::support;
use crate::edit::object_header;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};
use crate::{ChunkIndex, File, SyncPolicy};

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
        let mut builder = native.new_dataset::<i32>().chunk([16]).shape([64]);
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
        .stage_dataset_write(&ObjectPathBuf::parse("data"), builder)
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
