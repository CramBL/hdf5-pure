use ::test_util;
use rstest::rstest;
use test_util::disk_log::{self, DiskOp};

use super::super::*;
use crate::FileBuilder;
use crate::image::WriteBuffering;

#[rstest]
#[case::index_before(false, 0, 0)]
#[case::extent_before(true, 0, 0)]
#[case::extent_after(true, usize::MAX, 509)]
fn buffered_replacement_failure_keeps_landed_prefix_and_live_storage(
    #[case] extent: bool,
    #[case] prefix: usize,
    #[case] landed: usize,
    #[values(false, true)] owned: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("buffered-retirement-failure.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0, 1, 2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[512]);
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let control_path = directory.path().join("control.h5");
    std::fs::write(&control_path, &original).unwrap();
    let control = File::open_rw(&control_path).unwrap();
    control
        .with_edit_session(Change::Nothing, |engine| {
            engine.set_write_buffering(WriteBuffering::Unbuffered)
        })
        .unwrap();
    let index_offset =
        u64::try_from(test_util::bytes::find_signature(&original, EA_INDEX_SIGNATURE).unwrap())
            .unwrap();
    let values = (3..603).collect::<Vec<i32>>();
    disk_log::start();
    control
        .dataset("d")
        .unwrap()
        .append(&values[..509])
        .unwrap();
    let operations = disk_log::take();
    let dimension_offset = operations
        .iter()
        .find_map(|operation| match operation {
            DiskOp::Write { offset, bytes }
                if bytes
                    .windows(8)
                    .any(|window| window == 512_u64.to_le_bytes()) =>
            {
                Some(*offset)
            }
            DiskOp::Write { .. } | DiskOp::SetLen(_) => None,
        })
        .unwrap();
    let failure_write = operations
        .iter()
        .filter_map(|operation| match operation {
            DiskOp::Write { offset, .. } => Some(*offset),
            DiskOp::SetLen(_) => None,
        })
        .position(|offset| {
            if extent {
                offset == dimension_offset
            } else {
                offset >= index_offset && offset < index_offset + 200
            }
        })
        .unwrap();
    control.close().unwrap();
    let file = File::open_rw(&path).unwrap();
    file.with_edit_session(Change::Nothing, |engine| {
        engine.set_write_buffering(WriteBuffering::Unbuffered)
    })
    .unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let predecessor = dataset.chunks().unwrap().remove(0);
    let expected_unwritten = values[landed..]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let object_changes = file.object_changes();
    disk_log::fail_write_after(failure_write, prefix);
    let (error, unwritten, blocked) = if owned {
        let mut appender = dataset.into_buffered_appender().unwrap();
        let error = appender.append(&values).unwrap_err();
        disk_log::start();
        let unwritten = appender.unwritten().to_vec();
        let blocked = appender.flush().unwrap_err();
        assert_eq!(appender.discard(), unwritten);
        dataset = file.dataset("d").unwrap();
        (error, unwritten, blocked)
    } else {
        let mut appender = dataset.buffered_appender().unwrap();
        let error = appender.append(&values).unwrap_err();
        disk_log::start();
        let unwritten = appender.unwritten().to_vec();
        let blocked = appender.flush().unwrap_err();
        assert_eq!(appender.discard(), unwritten);
        (error, unwritten, blocked)
    };
    let Error::Io(error) = error else {
        panic!("expected injected write error, got {error:?}")
    };
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert!(
        matches!(blocked, Error::AllocationPublicationUncertain),
        "{blocked:?}"
    );
    assert!(file.object_changes() > object_changes);
    assert_eq!(unwritten, expected_unwritten);
    assert_eq!(
        dataset.read::<i32>().unwrap(),
        (0..i32::try_from(3 + landed).unwrap()).collect::<Vec<_>>()
    );
    file.with_edit_session(Change::Nothing, |engine| {
        let ownership = engine.storage_snapshot();
        let predecessor_ranges = if extent {
            &ownership.reusable_free_space
        } else {
            &ownership.live_raw_space
        };
        assert!(
            predecessor_ranges
                .iter()
                .any(|&(start, length)| start <= predecessor.address().get()
                    && predecessor.address().get() + predecessor.storage_size() <= start + length)
        );
        for &(start, length) in &ownership.reusable_free_space {
            for &(address, size) in ownership
                .live_raw_space
                .iter()
                .chain(&ownership.live_metadata_space)
            {
                assert!(start + length <= address || address + size <= start);
            }
        }
        Ok(())
    })
    .unwrap();
    let interrupted = file.disk_bytes().unwrap();
    drop(dataset);
    let error = file.close().unwrap_err();
    assert!(
        matches!(error, Error::AllocationPublicationUncertain),
        "{error:?}"
    );
    assert!(disk_log::finish().events.is_empty());
    assert_eq!(std::fs::read(&path).unwrap(), interrupted);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..i32::try_from(3 + landed).unwrap()).collect::<Vec<_>>()
    );
    drop(file);
    directory.close().unwrap();
}

/// The signature of a version 0 Extensible Array index block, defined in "The Extensible Array
/// Index" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_extarr
const EA_INDEX_SIGNATURE: &[u8; 4] = b"EAIB";
