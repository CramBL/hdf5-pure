use core::error::Error as CoreError;
use core::fmt;
use std::sync::{Arc, Mutex};

use hdf5_pure_core::{DeflateLevel, FormatError};
use hdf5_pure_mat::{Block, Blocking, Compression, DataProducer, MatBuilder, MatError, Options};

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

struct FixedBytesProducer(Vec<u8>);

impl DataProducer for FixedBytesProducer {
    fn block_bytes(&self, _block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        out.extend_from_slice(&self.0);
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
        file.dataset("samples").unwrap().read_f64().unwrap(),
        ramp_elements(element_count)
    );
}

#[test]
fn produced_complex_logical_and_integer_datasets_match_materialized_bytes() {
    let complex = [(1i16, -2i16), (3, -4), (5, -6), (7, -8)];
    let logical = [1u8, 0, 1, 1];
    let counts = [7u32, 8, 9, 10];

    let complex_bytes: Vec<u8> = complex
        .iter()
        .flat_map(|(re, im)| [re.to_le_bytes(), im.to_le_bytes()])
        .flatten()
        .collect();
    let count_bytes: Vec<u8> = counts
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    let produced = {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_blocks::<(i16, i16)>("iq", &[2, 2], Box::new(FixedBytesProducer(complex_bytes)))
            .unwrap();
        mb.write_blocks::<bool>(
            "flags",
            &[2, 2],
            Box::new(FixedBytesProducer(logical.to_vec())),
        )
        .unwrap();
        mb.write_blocks::<u32>("counts", &[2, 2], Box::new(FixedBytesProducer(count_bytes)))
            .unwrap();
        mb.finish().unwrap()
    };

    let materialized = {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_complex_i16("iq", &[2, 2], &complex).unwrap();
        mb.write_logical("flags", &[2, 2], &logical).unwrap();
        mb.write_u32("counts", &[2, 2], &counts).unwrap();
        mb.finish().unwrap()
    };

    assert_eq!(produced, materialized);
    let file = support::open_verified(produced);
    assert_eq!(support::dataset_class(&file, "iq"), "int16");
    assert_eq!(support::dataset_class(&file, "flags"), "logical");
    assert_eq!(support::dataset_class(&file, "counts"), "uint32");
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
fn write_blocks_rejects_compression_and_excessive_rank_without_modifying_builder() {
    let compressed_options = Options::new().with_compression(Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: false,
    });
    let (producer, _) = RampProducer::new();
    let mut compressed_mb = MatBuilder::new(compressed_options);
    let err = compressed_mb
        .write_blocks::<f64>("x", &[2, 4], Box::new(producer))
        .err()
        .unwrap();
    assert!(
        matches!(err, MatError::CompressionUnsupportedForBlocks),
        "{err:?}"
    );

    let (producer, log) = RampProducer::new();
    let mut mb = MatBuilder::new(Options::default());
    let mut over_rank = [1usize; 33];
    over_rank[32] = 2;
    let err = mb
        .write_blocks::<f64>("too_many_dims", &over_rank, Box::new(producer))
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            MatError::Format(FormatError::DatasetRankUnsupported {
                rank: 33,
                maximum: 32,
            })
        ),
        "{err:?}"
    );
    assert!(log.lock().unwrap().calls.is_empty());

    mb.write_scalar_f64("too_many_dims", 42.0).unwrap();
    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(
        file.dataset("too_many_dims").unwrap().read_f64().unwrap(),
        vec![42.0]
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
    let attrs = file.group("payload").unwrap().attrs().unwrap();
    assert_eq!(
        attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["tag", "samples"]
    );
    assert_eq!(
        file.dataset("payload/samples").unwrap().read_f64().unwrap(),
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
        file.dataset("unlimited").unwrap().read_u8().unwrap(),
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
        file.dataset("overflow").unwrap().read_u8().unwrap(),
        vec![9]
    );
}

#[cfg(feature = "std")]
#[test]
fn produced_dataset_finish_to_matches_finish_and_attributes_errors() {
    const DIMS: [usize; 2] = [4, 50_000];
    let build = || {
        let (producer, _) = RampProducer::new();
        let mut mb = MatBuilder::new(Options::default());
        mb.write_blocks::<f64>("samples", &DIMS, Box::new(producer))
            .unwrap();
        mb
    };

    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(buffered, streamed);

    let mut failing = MatBuilder::new(Options::default());
    failing
        .write_blocks::<f64>("samples", &DIMS, Box::new(StoppingProducer))
        .unwrap();
    let mut sink = Vec::new();
    let err = failing.finish_to(&mut sink).unwrap_err();
    assert_eq!(
        err.source()
            .and_then(|source| source.downcast_ref::<AcquisitionStopped>()),
        Some(&AcquisitionStopped { channel: 3 })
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
