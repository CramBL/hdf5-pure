use core::fmt;
use std::error::Error as StdError;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use hdf5_pure::{AttrValue, DeflateLevel, File, FormatError};
use hdf5_pure_mat::{Block, Blocking, Compression, DataProducer, MatBuilder, MatError, Options};

struct RampF64;

impl DataProducer for RampF64 {
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        for i in 0..block.elements {
            let value = (block.first_element + i) as f64;
            out.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

struct ComplexI16Producer;

impl DataProducer for ComplexI16Producer {
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        for i in 0..block.elements {
            let index = (block.first_element + i) as i16;
            out.extend_from_slice(&index.to_le_bytes());
            out.extend_from_slice(&(-index).to_le_bytes());
        }
        Ok(())
    }
}

struct LogicalProducer;

impl DataProducer for LogicalProducer {
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        for i in 0..block.elements {
            out.push(u8::from((block.first_element + i) % 2 == 0));
        }
        Ok(())
    }
}

struct CountingProducer {
    calls: Arc<AtomicUsize>,
}

impl DataProducer for CountingProducer {
    fn block_bytes(&self, _block: Block, _out: &mut Vec<u8>) -> Result<(), MatError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct ShortBlockProducer;

impl DataProducer for ShortBlockProducer {
    fn block_bytes(&self, block: Block, out: &mut Vec<u8>) -> Result<(), MatError> {
        out.resize(block.len().saturating_sub(1), 0);
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct ProducerFailure(u32);

impl fmt::Display for ProducerFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "producer failed at step {}", self.0)
    }
}

impl StdError for ProducerFailure {}

struct FailingProducer(u32);

impl DataProducer for FailingProducer {
    fn block_bytes(&self, _block: Block, _out: &mut Vec<u8>) -> Result<(), MatError> {
        Err(MatError::from_source(ProducerFailure(self.0)))
    }
}

#[test]
fn write_blocks_matches_materialized_bytes_for_f64_complex_and_logical() {
    let f64_dims = [4, 50_000];
    let f64_count = f64_dims[0] * f64_dims[1];
    let blocking = Blocking::plan::<f64>(&f64_dims).unwrap();
    assert!(blocking.block_count > 1);

    let f64_data: Vec<f64> = (0..f64_count).map(|i| i as f64).collect();
    let complex_data: Vec<(i16, i16)> = (0..16i16).map(|i| (i, -i)).collect();
    let logical_data: Vec<u8> = (0..10u64).map(|i| u8::from(i % 2 == 0)).collect();

    let mut materialized = MatBuilder::new(Options::default());
    materialized
        .write_f64("samples", &f64_dims, &f64_data)
        .unwrap()
        .write_complex_i16("iq", &[2, 8], &complex_data)
        .unwrap()
        .write_logical("flags", &[10, 1], &logical_data)
        .unwrap();
    let expected = materialized.finish().unwrap();

    let mut produced = MatBuilder::new(Options::default());
    produced
        .write_blocks::<f64>("samples", &f64_dims, Box::new(RampF64))
        .unwrap()
        .write_blocks::<(i16, i16)>("iq", &[2, 8], Box::new(ComplexI16Producer))
        .unwrap()
        .write_blocks::<bool>("flags", &[10, 1], Box::new(LogicalProducer))
        .unwrap();
    let actual = produced.finish().unwrap();

    assert_eq!(actual, expected);

    let file = File::from_bytes(actual).unwrap();
    let ds = file.dataset("samples").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![50_000, 4]);
    let read_back = ds.read_f64().unwrap();
    assert_eq!(read_back.len(), f64_count);
    assert_eq!(read_back[0], 0.0);
    assert_eq!(read_back[f64_count - 1], (f64_count - 1) as f64);
    assert_eq!(
        file.dataset("flags").unwrap().read_u8().unwrap(),
        logical_data
    );
}

#[test]
fn write_blocks_empty_shape_emits_empty_marker_without_calling_producer() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut mb = MatBuilder::new(Options::default());
    mb.write_blocks::<f64>(
        "empty",
        &[0, 4],
        Box::new(CountingProducer {
            calls: Arc::clone(&calls),
        }),
    )
    .unwrap();
    let file = File::from_bytes(mb.finish().unwrap()).unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let ds = file.dataset("empty").unwrap();
    assert_eq!(
        ds.attrs().unwrap()["MATLAB_class"],
        AttrValue::AsciiString("double".into())
    );
    assert_eq!(ds.attrs().unwrap()["MATLAB_empty"], AttrValue::U32(1));
    assert_eq!(ds.read_u64().unwrap(), vec![0, 4]);
}

#[test]
fn write_blocks_rejects_compressed_builder_up_front() {
    let mut opts = Options::default();
    opts.compression = Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: false,
    };

    let mut mb = MatBuilder::new(opts);
    let err = mb
        .write_blocks::<f64>("x", &[2, 2], Box::new(RampF64))
        .err()
        .expect("compressed write_blocks should fail");
    assert!(
        matches!(err, MatError::CompressionUnsupportedForBlocks),
        "{err:?}"
    );
}

#[test]
fn write_blocks_propagates_producer_source_error_through_finish_and_finish_to() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_blocks::<f64>("x", &[4, 1], Box::new(FailingProducer(99)))
        .unwrap();
    let err = mb.finish().unwrap_err();
    assert_eq!(
        err.source().unwrap().downcast_ref::<ProducerFailure>(),
        Some(&ProducerFailure(99))
    );

    let mut mb_stream = MatBuilder::new(Options::default());
    mb_stream
        .write_blocks::<f64>("x", &[4, 1], Box::new(FailingProducer(101)))
        .unwrap();
    let mut sink = Vec::new();
    let err = mb_stream.finish_to(&mut sink).unwrap_err();
    assert_eq!(
        err.source().unwrap().downcast_ref::<ProducerFailure>(),
        Some(&ProducerFailure(101))
    );
}

#[test]
fn write_blocks_rejects_wrong_block_byte_length() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_blocks::<f64>("x", &[4, 1], Box::new(ShortBlockProducer))
        .unwrap();
    let err = mb.finish().unwrap_err();
    assert!(
        matches!(
            err,
            MatError::BlockSizeMismatch {
                block: 0,
                expected: 32,
                actual: 31,
            }
        ),
        "{err:?}"
    );
}

#[test]
fn write_blocks_rank_planning_failure_leaves_builder_unchanged() {
    let mut mb = MatBuilder::new(Options::default());
    let over_rank = [1usize; 33];
    let err = mb
        .write_blocks::<f64>("x", &over_rank, Box::new(RampF64))
        .err()
        .expect("rank 33 should fail");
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

    mb.write_scalar_f64("x", 7.5).unwrap();
    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["x"]);
    assert_eq!(file.dataset("x").unwrap().read_f64().unwrap(), vec![7.5]);
}

#[test]
fn write_blocks_rank_planning_failure_inside_struct_leaves_fields_unchanged() {
    let mut mb = MatBuilder::new(Options::default());
    mb.struct_("s", |s| {
        let over_rank = [1usize; 33];
        let err = s
            .builder()
            .write_blocks::<f64>("field", &over_rank, Box::new(RampF64))
            .err()
            .expect("rank 33 should fail");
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
        s.write_scalar_i32("field", 12)?;
        Ok(())
    })
    .unwrap();

    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    assert_eq!(
        file.group("s").unwrap().attrs().unwrap()["MATLAB_fields"],
        AttrValue::VarLenAsciiCharArray(vec!["field".into()])
    );
    assert_eq!(
        file.dataset("s/field").unwrap().read_i32().unwrap(),
        vec![12]
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn write_blocks_unlimited_dimension_failure_leaves_builder_unchanged() {
    let mut mb = MatBuilder::new(Options::default());
    let err = mb
        .write_blocks::<u8>("x", &[usize::MAX], Box::new(LogicalProducer))
        .err()
        .expect("unlimited dimension should fail");
    assert!(
        matches!(
            err,
            MatError::Format(FormatError::DatasetDimensionUnlimited { dimension: 1 })
        ),
        "{err:?}"
    );

    mb.write_scalar_u8("x", 9).unwrap();
    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["x"]);
    assert_eq!(file.dataset("x").unwrap().read_u8().unwrap(), vec![9]);
}
