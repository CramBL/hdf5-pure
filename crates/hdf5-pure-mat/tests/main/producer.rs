use alloc::sync::Arc;
use core::error::Error as CoreError;
use core::fmt;
use std::sync::Mutex;

#[cfg(target_pointer_width = "64")]
use hdf5_pure_core::FormatError;
use hdf5_pure_mat::{Block, Blocking, DataProducer, MatBuilder, MatError, Options};

use crate::support;

#[derive(Debug, Default)]
struct ProducerLog {
    calls: Vec<usize>,
    buffers: Vec<usize>,
    high_water: usize,
}

struct RampProducer {
    log: Arc<Mutex<ProducerLog>>,
    corrupt: Option<(usize, i64)>,
    fail_at: Option<usize>,
}

impl RampProducer {
    fn new() -> (Self, Arc<Mutex<ProducerLog>>) {
        let log = Arc::new(Mutex::new(ProducerLog::default()));
        (
            Self {
                log: Arc::clone(&log),
                corrupt: None,
                fail_at: None,
            },
            log,
        )
    }

    fn value(index: u64) -> f64 {
        index as f64 * 0.5
    }
}

impl DataProducer for RampProducer {
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        if self.fail_at == Some(block.index) {
            return Err(MatError::Custom(String::from("source disconnected")));
        }
        for offset in 0..block.elements {
            out.extend_from_slice(&Self::value(block.first_element + offset).to_le_bytes());
        }
        if let Some((target_block, delta)) = self.corrupt
            && target_block == block.index
        {
            if delta < 0 {
                out.truncate(out.len() - (-delta) as usize);
            } else {
                out.extend_from_slice(&vec![0u8; delta as usize]);
            }
        }
        let mut log = self.log.lock().unwrap();
        log.calls.push(block.index);
        log.buffers.push(out.as_ptr() as usize);
        log.high_water = log.high_water.max(out.len());
        Ok(())
    }
}

#[derive(Debug, Eq, PartialEq)]
struct AcquisitionStopped {
    channel: u32,
}

impl fmt::Display for AcquisitionStopped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "channel {} stopped", self.channel)
    }
}

impl CoreError for AcquisitionStopped {}

struct StoppingProducer;

impl DataProducer for StoppingProducer {
    fn block_bytes(&self, _block: Block, _out: &mut Vec<u8>) -> Result<(), MatError> {
        Err(MatError::from_source(AcquisitionStopped { channel: 3 }))
    }
}

fn ramp_elements(count: u64) -> Vec<f64> {
    (0..count).map(RampProducer::value).collect()
}

#[test]
fn produced_multiblock_dataset_matches_materialized_bytes_and_reuses_buffer() {
    const DIMS: [usize; 2] = [3, 100_001];
    let element_count = (DIMS[0] * DIMS[1]) as u64;
    let blocking = Blocking::plan::<f64>(&DIMS).unwrap();
    assert!(blocking.block_count > 1);
    assert!(blocking.last_block_elements < blocking.block_elements);

    let mut materialized_mb = MatBuilder::new(Options::default());
    materialized_mb
        .write_f64("samples", &DIMS, &ramp_elements(element_count))
        .unwrap();
    let materialized = materialized_mb.finish().unwrap();

    let (producer, log) = RampProducer::new();
    let mut produced_mb = MatBuilder::new(Options::default());
    produced_mb
        .write_blocks::<f64>("samples", &DIMS, Box::new(producer))
        .unwrap();
    assert!(log.lock().unwrap().calls.is_empty());

    let produced = produced_mb.finish().unwrap();
    assert_eq!(materialized, produced);

    let recorded = log.lock().unwrap();
    assert_eq!(
        recorded.calls,
        (0..blocking.block_count).collect::<Vec<_>>()
    );
    let first_buffer = recorded.buffers[0];
    assert!(recorded.buffers.iter().all(|&addr| addr == first_buffer));
    assert_eq!(recorded.high_water, blocking.block_len(0));

    let file = support::open_verified(produced);
    assert_eq!(support::dataset_class(&file, "samples"), "double");
    assert_eq!(
        file.dataset("samples").unwrap().read::<f64>().unwrap(),
        ramp_elements(element_count)
    );
}

#[test]
fn empty_produced_shape_writes_empty_marker_without_invoking_producer() {
    let materialized = {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_f64("nothing", &[0, 0], &[]).unwrap();
        mb.finish().unwrap()
    };

    let (producer, log) = RampProducer::new();
    let mut mb = MatBuilder::new(Options::default());
    mb.write_blocks::<f64>("nothing", &[0, 0], Box::new(producer))
        .unwrap();
    let produced = mb.finish().unwrap();

    assert_eq!(Blocking::plan::<f64>(&[0, 0]).unwrap().block_count, 0);
    assert!(log.lock().unwrap().calls.is_empty());
    assert_eq!(produced, materialized);
}

#[test]
fn write_blocks_rejects_block_size_mismatch_in_both_directions() {
    const DIMS: [usize; 2] = [4, 100_000];
    let blocking = Blocking::plan::<f64>(&DIMS).unwrap();

    for delta in [-8i64, 8] {
        let (mut producer, _) = RampProducer::new();
        producer.corrupt = Some((1, delta));
        let mut mb = MatBuilder::new(Options::default());
        mb.write_blocks::<f64>("samples", &DIMS, Box::new(producer))
            .unwrap();

        let err = mb.finish().unwrap_err();
        let MatError::BlockSizeMismatch {
            block,
            expected,
            actual,
        } = err
        else {
            panic!("expected BlockSizeMismatch for delta {delta}, got {err:?}");
        };
        assert_eq!(block, 1);
        assert_eq!(expected, blocking.block_len(1));
        assert_eq!(actual as i64, expected as i64 + delta);
    }
}

#[test]
fn write_blocks_propagates_producer_custom_and_source_errors() {
    const DIMS: [usize; 2] = [4, 100_000];
    let (mut producer, _) = RampProducer::new();
    producer.fail_at = Some(1);

    let mut mb = MatBuilder::new(Options::default());
    mb.write_blocks::<f64>("samples", &DIMS, Box::new(producer))
        .unwrap();
    let err = mb.finish().unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(message, "source disconnected");

    let mut source_mb = MatBuilder::new(Options::default());
    source_mb
        .write_blocks::<f64>("samples", &DIMS, Box::new(StoppingProducer))
        .unwrap();
    let err = source_mb.finish().unwrap_err();
    assert_eq!(err.to_string(), "channel 3 stopped");
    assert_eq!(
        err.source()
            .and_then(|source| source.downcast_ref::<AcquisitionStopped>()),
        Some(&AcquisitionStopped { channel: 3 })
    );
}

#[test]
fn write_blocks_inside_struct_records_field_and_writes_values() {
    let (producer, _) = RampProducer::new();
    let mut mb = MatBuilder::new(Options::default());
    mb.struct_("payload", |s| {
        s.write_scalar_i32("tag", 5)?;
        s.builder()
            .write_blocks::<f64>("samples", &[2, 3], Box::new(producer))?;
        Ok(())
    })
    .unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let attrs = test_util_hdf5::attr::attrs_map(file.group("payload").unwrap().attrs().unwrap());
    assert_eq!(
        attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["tag", "samples"]
    );
    assert_eq!(
        file.dataset("payload/samples")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        ramp_elements(6)
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn write_blocks_rejects_unlimited_dimension_without_modifying_builder() {
    let (producer, log) = RampProducer::new();
    let mut mb = MatBuilder::new(Options::default());
    let err = mb
        .write_blocks::<u8>("unlimited", &[usize::MAX], Box::new(producer))
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            MatError::Format(FormatError::DatasetDimensionUnlimited { dimension: 1 })
        ),
        "{err:?}"
    );
    assert!(log.lock().unwrap().calls.is_empty());

    mb.write_scalar_u8("unlimited", 7).unwrap();
    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(
        file.dataset("unlimited").unwrap().read::<u8>().unwrap(),
        vec![7]
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn write_blocks_rejects_byte_size_overflow_without_modifying_builder() {
    let (producer, log) = RampProducer::new();
    let mut mb = MatBuilder::new(Options::default());
    let err = mb
        .write_blocks::<u8>("overflow", &[1usize << 63, 2], Box::new(producer))
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            MatError::Format(FormatError::DatasetSizeOverflow {
                size: 2,
                dimension,
            }) if dimension == (1u64 << 63)
        ),
        "{err:?}"
    );
    assert!(log.lock().unwrap().calls.is_empty());

    mb.write_scalar_u8("overflow", 9).unwrap();
    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(
        file.dataset("overflow").unwrap().read::<u8>().unwrap(),
        vec![9]
    );
}

#[cfg(feature = "fs")]
#[test]
fn produced_dataset_write_matches_finish_and_attributes_errors() {
    const DIMS: [usize; 2] = [4, 50_000];
    let dir = tempfile::tempdir().unwrap();
    let ok_path = dir.path().join("produced.mat");
    let err_path = dir.path().join("failed.mat");

    let build = || {
        let (producer, _) = RampProducer::new();
        let mut mb = MatBuilder::new(Options::default());
        mb.write_f64("lead", &[1, 2], &[1.0, 2.0]).unwrap();
        mb.write_blocks::<f64>("samples", &DIMS, Box::new(producer))
            .unwrap();
        mb.write_char("tail", "abc").unwrap();
        mb
    };

    let buffered = build().finish().unwrap();
    build().write(&ok_path).unwrap();
    assert_eq!(buffered, std::fs::read(&ok_path).unwrap());

    let mut failing = MatBuilder::new(Options::default());
    failing
        .write_blocks::<f64>("samples", &DIMS, Box::new(StoppingProducer))
        .unwrap();
    let err = failing.write(&err_path).unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|source| source.downcast_ref::<AcquisitionStopped>()),
        Some(&AcquisitionStopped { channel: 3 })
    );
}
