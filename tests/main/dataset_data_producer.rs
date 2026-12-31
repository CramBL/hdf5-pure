use alloc::sync::Arc;
use core::num::{NonZeroU32, NonZeroU64};
use core::panic::{RefUnwindSafe, UnwindSafe};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::io::{self, Write};
use std::sync::Mutex;

use hdf5_pure::{
    ArrayType, AttrValue, CharacterSet, ComplexType, CompoundTypeBuilder, DatasetBlock,
    DatasetBuilder, DatasetCreateProperties, DatasetDataProducer, Datatype, DeflateLevel, Error,
    File, FileBuilder, FileSpaceSettings, FinishedGroup, FloatingPointType, FormatError,
    GroupBuilder, LengthWidth, LibVer, MaxExtent, OffsetWidth, PartialEdgeFiltering, ReferenceKind,
    ReferenceType, ScaleOffset, StringPadding, VariableLengthType,
};
use rstest::rstest;

use test_util::temp;
use test_util_hdf5::file_builder;
use test_util_hdf5::session;

struct RecordingRampF64 {
    blocks: Arc<Mutex<Vec<DatasetBlock>>>,
}

impl DatasetDataProducer for RecordingRampF64 {
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
        if !out.is_empty() {
            return Err(FormatError::Internal(
                "output buffer must be cleared before callback".into(),
            ));
        }
        self.blocks.lock().unwrap().push(block);
        for offset in 0..block.element_count() {
            let value = (block.first_element() + offset) as f64 * 0.5 - 10.0;
            out.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

struct ComplexPairProducer {
    blocks: Arc<Mutex<Vec<DatasetBlock>>>,
}

impl DatasetDataProducer for ComplexPairProducer {
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
        if !out.is_empty() {
            return Err(FormatError::Internal(
                "output buffer must be cleared before callback".into(),
            ));
        }
        self.blocks.lock().unwrap().push(block);
        for offset in 0..block.element_count() {
            let idx = (block.first_element() + offset) as f64;
            let real = idx * 1.25;
            let imag = -idx * 0.75;
            out.extend_from_slice(&real.to_le_bytes());
            out.extend_from_slice(&imag.to_le_bytes());
        }
        Ok(())
    }
}

struct UncalledProducer(Arc<AtomicUsize>);

impl DatasetDataProducer for UncalledProducer {
    fn block_bytes(&self, _block: DatasetBlock, _out: &mut Vec<u8>) -> Result<(), FormatError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(FormatError::Internal("producer must not be invoked".into()))
    }
}

struct CountingSink {
    writes: Arc<AtomicUsize>,
    bytes: Vec<u8>,
}

impl CountingSink {
    fn new(writes: Arc<AtomicUsize>) -> Self {
        Self {
            writes,
            bytes: Vec::new(),
        }
    }
}

impl Write for CountingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn primitive_and_compound_produced_datasets_match_materialized_bytes_across_finalizers() {
    let f64_values: Vec<f64> = (0..13).map(|i| f64::from(i) * 0.5 - 10.0).collect();
    let complex_pairs: Vec<(f64, f64)> = (0..11)
        .map(|i| (f64::from(i) * 1.25, -f64::from(i) * 0.75))
        .collect();
    let complex_dt: Datatype = CompoundTypeBuilder::new()
        .f64_field("real")
        .f64_field("imag")
        .build()
        .unwrap()
        .into();

    let mut materialized = FileBuilder::new();
    materialized
        .create_dataset("signal")
        .with_data::<f64>(&f64_values)
        .with_shape(&[13])
        .set_attr("unit", AttrValue::String("volts".into()))
        .set_attr(
            "tags",
            AttrValue::VarLenAsciiCharArray(vec!["ch0".into(), "ch1".into()]),
        );
    materialized
        .create_dataset("spectrum")
        .with_complex64_data(&complex_pairs)
        .with_shape(&[11]);
    let expected = materialized.finish().unwrap();

    let build_produced = |f64_blocks: &Arc<Mutex<Vec<DatasetBlock>>>,
                          complex_blocks: &Arc<Mutex<Vec<DatasetBlock>>>| {
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("signal")
            .with_data_producer(
                Datatype::f64(),
                &[13],
                NonZeroU64::new(4).unwrap(),
                Box::new(RecordingRampF64 {
                    blocks: Arc::clone(f64_blocks),
                }),
            )
            .set_attr("unit", AttrValue::String("volts".into()))
            .set_attr(
                "tags",
                AttrValue::VarLenAsciiCharArray(vec!["ch0".into(), "ch1".into()]),
            );
        builder.create_dataset("spectrum").with_data_producer(
            complex_dt.clone(),
            &[11],
            NonZeroU64::new(5).unwrap(),
            Box::new(ComplexPairProducer {
                blocks: Arc::clone(complex_blocks),
            }),
        );
        builder
    };

    let f64_blocks = Arc::new(Mutex::new(Vec::new()));
    let complex_blocks = Arc::new(Mutex::new(Vec::new()));
    let finished = build_produced(&f64_blocks, &complex_blocks)
        .finish()
        .unwrap();
    assert_eq!(finished, expected);
    assert_eq!(
        f64_blocks
            .lock()
            .unwrap()
            .iter()
            .map(|b| (
                b.index(),
                b.first_element(),
                b.element_count(),
                b.element_size(),
                b.byte_len()
            ))
            .collect::<Vec<_>>(),
        vec![
            (0, 0, 4, 8, 32),
            (1, 4, 4, 8, 32),
            (2, 8, 4, 8, 32),
            (3, 12, 1, 8, 8),
        ]
    );
    assert_eq!(
        complex_blocks
            .lock()
            .unwrap()
            .iter()
            .map(|b| (
                b.index(),
                b.first_element(),
                b.element_count(),
                b.element_size(),
                b.byte_len()
            ))
            .collect::<Vec<_>>(),
        vec![(0, 0, 5, 16, 80), (1, 5, 5, 16, 80), (2, 10, 1, 16, 16)]
    );

    let f64_blocks_stream = Arc::new(Mutex::new(Vec::new()));
    let complex_blocks_stream = Arc::new(Mutex::new(Vec::new()));
    let mut streamed = Vec::new();
    build_produced(&f64_blocks_stream, &complex_blocks_stream)
        .finish_to(&mut streamed)
        .unwrap();
    assert_eq!(streamed, expected);

    let path = temp::temp_path("dataset_data_producer_write.h5");
    let f64_blocks_file = Arc::new(Mutex::new(Vec::new()));
    let complex_blocks_file = Arc::new(Mutex::new(Vec::new()));
    build_produced(&f64_blocks_file, &complex_blocks_file)
        .write(&path)
        .unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk, expected);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("signal").unwrap().read::<f64>().unwrap(),
        f64_values
    );
    let expected_complex_bytes: Vec<u8> = complex_pairs
        .iter()
        .flat_map(|&(real, imag)| [real.to_le_bytes(), imag.to_le_bytes()].concat())
        .collect();
    assert_eq!(
        file.dataset("spectrum").unwrap().read_raw().unwrap(),
        expected_complex_bytes
    );
    assert_eq!(
        file.dataset("signal").unwrap().attrs().unwrap()["tags"],
        AttrValue::VarLenAsciiCharArray(vec!["ch0".into(), "ch1".into()])
    );
    file.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}

#[rstest]
#[case::empty_1d(&[0], 4, &[])]
#[case::empty_2d(&[3, 0], 4, &[])]
#[case::scalar(&[], 4, &[(0, 0, 1, 8, 8)])]
#[case::exact_multiple(&[2, 4], 4, &[(0, 0, 4, 8, 32), (1, 4, 4, 8, 32)])]
#[case::partial_final_block(&[9], 4, &[(0, 0, 4, 8, 32), (1, 4, 4, 8, 32), (2, 8, 1, 8, 8)])]
#[case::block_larger_than_dataset(&[3], 1024, &[(0, 0, 3, 8, 24)])]
fn geometry_variants_match_materialized_output_and_callback_schedule(
    #[case] shape: &[u64],
    #[case] block_elements: u64,
    #[case] expected_blocks: &[(usize, u64, u64, usize, usize)],
) {
    let total_elements: usize = if shape.contains(&0) {
        0
    } else {
        shape.iter().map(|&d| usize::try_from(d).unwrap()).product()
    };
    let values: Vec<f64> = (0..total_elements).map(|i| i as f64 * 0.5 - 10.0).collect();

    let mut materialized = FileBuilder::new();
    materialized
        .create_dataset("data")
        .with_data::<f64>(&values)
        .with_shape(shape);
    let expected_bytes = materialized.finish().unwrap();

    let blocks = Arc::new(Mutex::new(Vec::new()));
    let mut produced = FileBuilder::new();
    produced.create_dataset("data").with_data_producer(
        Datatype::f64(),
        shape,
        NonZeroU64::new(block_elements).unwrap(),
        Box::new(RecordingRampF64 {
            blocks: Arc::clone(&blocks),
        }),
    );
    let actual_bytes = produced.finish().unwrap();
    assert_eq!(actual_bytes, expected_bytes);
    assert_eq!(
        blocks
            .lock()
            .unwrap()
            .iter()
            .map(|b| (
                b.index(),
                b.first_element(),
                b.element_count(),
                b.element_size(),
                b.byte_len()
            ))
            .collect::<Vec<_>>(),
        expected_blocks
    );
}

#[test]
fn paged_and_libver_18_files_support_produced_datasets() {
    let values: Vec<f64> = (0..50).map(|i| f64::from(i) * 0.5 - 10.0).collect();

    let mut mat_paged = FileBuilder::new();
    mat_paged.with_file_space_settings(FileSpaceSettings::page());
    mat_paged.create_dataset("d").with_data::<f64>(&values);
    let expected_paged = mat_paged.finish().unwrap();

    let blocks = Arc::new(Mutex::new(Vec::new()));
    let mut prod_paged = FileBuilder::new();
    prod_paged.with_file_space_settings(FileSpaceSettings::page());
    prod_paged.create_dataset("d").with_data_producer(
        Datatype::f64(),
        &[50],
        NonZeroU64::new(16).unwrap(),
        Box::new(RecordingRampF64 { blocks }),
    );
    assert_eq!(prod_paged.finish().unwrap(), expected_paged);

    let mut mat_v18 = FileBuilder::new();
    mat_v18.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    mat_v18.create_dataset("d").with_data::<f64>(&values);
    let expected_v18 = mat_v18.finish().unwrap();

    let blocks = Arc::new(Mutex::new(Vec::new()));
    let mut prod_v18 = FileBuilder::new();
    prod_v18.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    prod_v18.create_dataset("d").with_data_producer(
        Datatype::f64(),
        &[50],
        NonZeroU64::new(16).unwrap(),
        Box::new(RecordingRampF64 { blocks }),
    );
    assert_eq!(prod_v18.finish().unwrap(), expected_v18);
}

#[test]
fn emitter_reuses_one_cleared_output_buffer_across_blocks() {
    struct BufferObservation {
        index: usize,
        was_empty: bool,
        ptr: usize,
        cap: usize,
    }

    struct BufferReuseInspector {
        observations: Arc<Mutex<Vec<BufferObservation>>>,
    }

    impl DatasetDataProducer for BufferReuseInspector {
        fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
            let was_empty = out.is_empty();
            if block.index() == 0 {
                out.reserve(block.byte_len());
            }
            let ptr = out.as_ptr() as usize;
            let cap = out.capacity();
            self.observations.lock().unwrap().push(BufferObservation {
                index: block.index(),
                was_empty,
                ptr,
                cap,
            });
            out.resize(block.byte_len(), block.index() as u8);
            Ok(())
        }
    }

    let observations = Arc::new(Mutex::new(Vec::new()));
    let file = file_builder::build_and_open(|builder| {
        builder.create_dataset("reused").with_data_producer(
            Datatype::u8(),
            &[100],
            NonZeroU64::new(32).unwrap(),
            Box::new(BufferReuseInspector {
                observations: Arc::clone(&observations),
            }),
        );
    });
    assert_eq!(
        file.dataset("reused").unwrap().read::<u8>().unwrap().len(),
        100
    );

    let obs = observations.lock().unwrap();
    assert_eq!(obs.len(), 4);
    let first_ptr = obs[0].ptr;
    let first_cap = obs[0].cap;
    for (expected_index, observation) in obs.iter().enumerate() {
        assert_eq!(observation.index, expected_index);
        assert!(observation.was_empty);
        assert_eq!(observation.ptr, first_ptr);
        assert_eq!(observation.cap, first_cap);
    }
}

#[rstest]
#[case::too_short_first_block(0, 15)]
#[case::too_long_first_block(0, 17)]
#[case::too_short_later_block(2, 3)]
#[case::too_long_later_block(2, 5)]
fn wrong_length_block_response_stops_emission_with_data_size_mismatch(
    #[case] bad_block: usize,
    #[case] bad_len: usize,
) {
    struct WrongLengthProducer {
        bad_block: usize,
        bad_len: usize,
        calls: Arc<Mutex<Vec<usize>>>,
    }

    impl DatasetDataProducer for WrongLengthProducer {
        fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
            self.calls.lock().unwrap().push(block.index());
            if block.index() == self.bad_block {
                out.resize(self.bad_len, 0);
            } else {
                out.resize(block.byte_len(), 0);
            }
            Ok(())
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut builder = FileBuilder::new();
    builder.create_dataset("bad").with_data_producer(
        Datatype::i32(),
        &[9],
        NonZeroU64::new(4).unwrap(),
        Box::new(WrongLengthProducer {
            bad_block,
            bad_len,
            calls: Arc::clone(&calls),
        }),
    );
    let error = builder.finish().unwrap_err();
    let expected_len = if bad_block == 2 { 4 } else { 16 };
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DataSizeMismatch {
                expected,
                actual,
            }) if expected == expected_len && actual == bad_len
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(*calls.lock().unwrap(), (0..=bad_block).collect::<Vec<_>>());
}

#[test]
fn provider_error_propagates_and_stops_further_callbacks() {
    struct FailingProducer {
        calls: Arc<Mutex<Vec<usize>>>,
    }

    impl DatasetDataProducer for FailingProducer {
        fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
            self.calls.lock().unwrap().push(block.index());
            if block.index() == 1 {
                return Err(FormatError::Source("upstream generator failed".into()));
            }
            out.resize(block.byte_len(), 0);
            Ok(())
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut builder = FileBuilder::new();
    builder.create_dataset("failing").with_data_producer(
        Datatype::i32(),
        &[12],
        NonZeroU64::new(4).unwrap(),
        Box::new(FailingProducer {
            calls: Arc::clone(&calls),
        }),
    );
    let mut sink = Vec::new();
    let error = builder.finish_to(&mut sink).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::Source(ref message))
                if message == "upstream generator failed"
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(*calls.lock().unwrap(), vec![0, 1]);
}

#[test]
fn sink_io_error_propagates_and_stops_further_callbacks() {
    struct FailingSink {
        limit: usize,
        written: usize,
    }

    impl Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.written + buf.len() > self.limit {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "sink closed"));
            }
            self.written += buf.len();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut builder = FileBuilder::new();
    builder.create_dataset("large").with_data_producer(
        Datatype::u8(),
        &[65_536],
        NonZeroU64::new(4_096).unwrap(),
        Box::new(RecordingBytesProducer {
            calls: Arc::clone(&calls),
        }),
    );
    let error = builder
        .finish_to(FailingSink {
            limit: 12_000,
            written: 0,
        })
        .unwrap_err();
    let Error::Io(io_error) = error else {
        panic!("expected Error::Io, got {error:?}");
    };
    assert_eq!(io_error.kind(), io::ErrorKind::BrokenPipe);
    assert!(calls.lock().unwrap().len() < 16);
}

struct RecordingBytesProducer {
    calls: Arc<Mutex<Vec<usize>>>,
}

impl DatasetDataProducer for RecordingBytesProducer {
    fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
        self.calls.lock().unwrap().push(block.index());
        out.resize(block.byte_len(), 0xAB);
        Ok(())
    }
}

#[test]
fn with_data_producer_rejects_non_self_contained_datatypes_without_callbacks() {
    let vl_string = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let vl_seq = Datatype::VariableLength(VariableLengthType::sequence(Datatype::i32()));
    let obj_ref = Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(8).unwrap() },
        ReferenceKind::Object,
    ));
    let region_ref = Datatype::Reference(ReferenceType::new(
        const { NonZeroU32::new(12).unwrap() },
        ReferenceKind::DatasetRegion,
    ));
    let compound_vl: Datatype = CompoundTypeBuilder::new()
        .i32_field("id")
        .field("text", vl_string.clone())
        .build()
        .unwrap()
        .into();
    let compound_ref: Datatype = CompoundTypeBuilder::new()
        .i32_field("id")
        .field("ptr", obj_ref.clone())
        .build()
        .unwrap()
        .into();
    let array_vl = Datatype::Array(ArrayType::new(compound_vl.clone(), vec![2]).unwrap());
    let array_ref = Datatype::Array(ArrayType::new(region_ref.clone(), vec![2]).unwrap());

    for datatype in [
        vl_string,
        vl_seq,
        obj_ref,
        region_ref,
        compound_vl,
        compound_ref,
        array_vl,
        array_ref,
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let writes = Arc::new(AtomicUsize::new(0));
        let mut builder = FileBuilder::new();
        builder.create_dataset("d").with_data_producer(
            datatype,
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        );
        let Error::Format(error) = builder
            .finish_to(CountingSink::new(Arc::clone(&writes)))
            .unwrap_err()
        else {
            panic!("expected a format error");
        };
        assert_eq!(error, FormatError::DatasetProducerDatatypeUnsupported);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(writes.load(Ordering::SeqCst), 0);
    }
}

struct BuilderMutationCase {
    mutate: fn(&mut DatasetBuilder),
    expected: FormatError,
}

#[test]
fn incompatible_builder_state_before_with_data_producer_is_rejected_without_callbacks() {
    let cases = [
        BuilderMutationCase {
            mutate: |b| {
                b.with_chunks(&[2]);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_deflate(DeflateLevel::Six);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_shuffle();
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_lzf();
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_fletcher32();
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_scale_offset(ScaleOffset::Integer(0));
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_maxshape(&[MaxExtent::unlimited()]);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_create_properties(
                    DatasetCreateProperties::new()
                        .with_partial_edge_filtering(PartialEdgeFiltering::Skip),
                );
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_data::<f64>(&[1.0, 2.0]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_unallocated_storage(Datatype::f64(), &[4]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_vlen_strings(&["a", "b"]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_path_references(&["/other"]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
    ];

    for case in cases {
        let calls = Arc::new(AtomicUsize::new(0));
        let writes = Arc::new(AtomicUsize::new(0));
        let mut builder = FileBuilder::new();
        let ds = builder.create_dataset("d");
        (case.mutate)(ds);
        ds.with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        );
        let Error::Format(error) = builder
            .finish_to(CountingSink::new(Arc::clone(&writes)))
            .unwrap_err()
        else {
            panic!("expected a format error");
        };
        assert_eq!(error, case.expected);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(writes.load(Ordering::SeqCst), 0);
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    let ds = builder.create_dataset("d");
    ds.with_data_producer(
        Datatype::f64(),
        &[4],
        NonZeroU64::new(2).unwrap(),
        Box::new(UncalledProducer(Arc::clone(&calls))),
    );
    ds.with_data_producer(
        Datatype::f64(),
        &[4],
        NonZeroU64::new(2).unwrap(),
        Box::new(UncalledProducer(Arc::clone(&calls))),
    );
    let Error::Format(error) = builder
        .finish_to(CountingSink::new(Arc::clone(&writes)))
        .unwrap_err()
    else {
        panic!("expected a format error");
    };
    assert_eq!(error, FormatError::ConflictingDatasetStorage);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(writes.load(Ordering::SeqCst), 0);
}

#[test]
fn incompatible_builder_modifiers_after_with_data_producer_fail_before_producer_or_sink() {
    let cases = [
        BuilderMutationCase {
            mutate: |b| {
                b.with_chunks(&[2]);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_deflate(DeflateLevel::Six);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_maxshape(&[MaxExtent::unlimited()]);
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_create_properties(
                    DatasetCreateProperties::new()
                        .with_partial_edge_filtering(PartialEdgeFiltering::Skip),
                );
            },
            expected: FormatError::DatasetProducerRequiresContiguousStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_unallocated_storage(Datatype::f64(), &[4]);
            },
            expected: FormatError::ConflictingDatasetStorage,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_shape(&[2, 2]);
            },
            expected: FormatError::DatasetProducerSchemaMismatch,
        },
        BuilderMutationCase {
            mutate: |b| {
                b.with_shape(&[8]);
            },
            expected: FormatError::DatasetProducerSchemaMismatch,
        },
        BuilderMutationCase {
            mutate: |b| {
                #[expect(
                    deprecated,
                    reason = "verifies deprecated DatasetBuilder::with_dtype after a producer"
                )]
                b.with_dtype(Datatype::u64());
            },
            expected: FormatError::DatasetProducerSchemaMismatch,
        },
        BuilderMutationCase {
            mutate: |b| {
                #[expect(
                    deprecated,
                    reason = "verifies deprecated DatasetBuilder::with_dtype after a producer"
                )]
                b.with_dtype(Datatype::Reference(ReferenceType::new(
                    const { NonZeroU32::new(8).unwrap() },
                    ReferenceKind::Object,
                )));
            },
            expected: FormatError::DatasetProducerSchemaMismatch,
        },
    ];

    for case in cases {
        let calls = Arc::new(AtomicUsize::new(0));
        let writes = Arc::new(AtomicUsize::new(0));
        let mut builder = FileBuilder::new();
        let ds = builder.create_dataset("d");
        ds.with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        );
        (case.mutate)(ds);
        let error = builder
            .finish_to(CountingSink::new(Arc::clone(&writes)))
            .unwrap_err();
        assert!(
            matches!(error, Error::Format(ref actual) if actual == &case.expected),
            "expected {:?}, got {error:?}",
            case.expected
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(writes.load(Ordering::SeqCst), 0);
    }
}

#[cfg(feature = "provenance")]
#[test]
fn provenance_with_data_producer_is_rejected_in_both_orders_without_callbacks() {
    let calls = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_provenance("tester", "2026-01-01T00:00:00Z", None)
        .with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        );
    let Error::Format(error) = builder
        .finish_to(CountingSink::new(Arc::clone(&writes)))
        .unwrap_err()
    else {
        panic!("expected a format error");
    };
    assert_eq!(error, FormatError::DatasetProducerProvenanceUnsupported);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(writes.load(Ordering::SeqCst), 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        )
        .with_provenance("tester", "2026-01-01T00:00:00Z", None);
    let error = builder
        .finish_to(CountingSink::new(Arc::clone(&writes)))
        .unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetProducerProvenanceUnsupported)
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(writes.load(Ordering::SeqCst), 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_provenance("tester", "2026-01-01T00:00:00Z", None)
        .with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(&calls))),
        )
        .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    let Error::Format(error) = builder.finish().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(error, FormatError::DatasetProducerProvenanceUnsupported);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn file_width_and_libver_constraints_reject_produced_datasets_before_producer_or_sink() {
    let calls = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    builder.with_length_width(LengthWidth::Two);
    builder.create_dataset("too_long").with_data_producer(
        Datatype::u8(),
        &[70_000],
        NonZeroU64::new(1024).unwrap(),
        Box::new(UncalledProducer(Arc::clone(&calls))),
    );
    let error = builder
        .finish_to(CountingSink::new(Arc::clone(&writes)))
        .unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::LengthTooLarge { .. })),
        "unexpected error: {error:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(writes.load(Ordering::SeqCst), 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let mut builder = FileBuilder::new();
    builder.with_offset_width(OffsetWidth::Two);
    builder.create_dataset("too_far").with_data_producer(
        Datatype::u8(),
        &[65_500],
        NonZeroU64::new(1024).unwrap(),
        Box::new(UncalledProducer(Arc::clone(&calls))),
    );
    let error = builder
        .finish_to(CountingSink::new(Arc::clone(&writes)))
        .unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::AddressTooLarge { .. })),
        "unexpected error: {error:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(writes.load(Ordering::SeqCst), 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let path = temp::temp_path("dataset_data_producer_libver_reject.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::Earliest, LibVer::V110);
    builder.create_dataset("native_complex").with_data_producer(
        Datatype::Complex(
            ComplexType::new(FloatingPointType::ieee754_binary64(
                hdf5_pure::DatatypeByteOrder::LittleEndian,
            ))
            .unwrap(),
        ),
        &[4],
        NonZeroU64::new(2).unwrap(),
        Box::new(UncalledProducer(Arc::clone(&calls))),
    );
    let error = builder.write(&path).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::LibverTooOldForContent { .. })
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(!path.exists());
}

#[test]
fn in_place_editor_rejects_produced_datasets_before_invoking_producer() {
    let path = temp::temp_path("dataset_data_producer_edit_reject.h5");
    let mut seed = FileBuilder::new();
    seed.create_dataset("existing").with_data::<i32>(&[1, 2, 3]);
    seed.write(&path).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let file = session::open_rw(&path).unwrap();
    let root = file.root();
    let error = root
        .create_dataset("produced", |b| {
            b.with_data_producer(
                Datatype::i32(),
                &[4],
                NonZeroU64::new(2).unwrap(),
                Box::new(UncalledProducer(Arc::clone(&calls))),
            );
        })
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &error,
        "data producers cannot be added in place yet",
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    drop(root);
    file.close().unwrap();
    std::fs::remove_file(&path).unwrap();
}

#[rstest]
#[case::unsupported_datatype(
    |b: &mut DatasetBuilder, calls: &Arc<AtomicUsize>| {
        b.with_data_producer(
            Datatype::VariableLength(VariableLengthType::string(
                StringPadding::NullTerminate,
                CharacterSet::Utf8,
            )),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(calls))),
        );
    },
    FormatError::DatasetProducerDatatypeUnsupported,
)]
#[case::chunked_before_producer(
    |b: &mut DatasetBuilder, calls: &Arc<AtomicUsize>| {
        b.with_chunks(&[2]).with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(calls))),
        );
    },
    FormatError::DatasetProducerRequiresContiguousStorage,
)]
#[case::conflicting_storage(
    |b: &mut DatasetBuilder, calls: &Arc<AtomicUsize>| {
        b.with_data::<f64>(&[1.0, 2.0]).with_data_producer(
            Datatype::f64(),
            &[4],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(calls))),
        );
    },
    FormatError::ConflictingDatasetStorage,
)]
#[case::unlimited_dimension(
    |b: &mut DatasetBuilder, calls: &Arc<AtomicUsize>| {
        b.with_data_producer(
            Datatype::f64(),
            &[u64::MAX],
            NonZeroU64::new(2).unwrap(),
            Box::new(UncalledProducer(Arc::clone(calls))),
        );
    },
    FormatError::DatasetDimensionUnlimited { dimension: 0 },
)]
fn deferred_data_producer_errors_surface_across_write_and_edit_paths_and_persist_after_later_setters(
    #[case] stage: fn(&mut DatasetBuilder, &Arc<AtomicUsize>),
    #[case] expected: FormatError,
) {
    let dir = tempfile::tempdir().unwrap();
    let write_path = dir.path().join("producer_write.h5");
    let edit_path = dir.path().join("producer_edit.h5");

    let calls = Arc::new(AtomicUsize::new(0));
    let mut fb = FileBuilder::new();
    let ds = fb.create_dataset("d");
    stage(ds, &calls);
    ds.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
    let Error::Format(actual) = fb.finish().unwrap_err() else {
        panic!("expected a format error from finish");
    };
    assert_eq!(actual, expected);
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let calls = Arc::new(AtomicUsize::new(0));
    let mut fb = FileBuilder::new();
    let ds = fb.create_dataset("d");
    stage(ds, &calls);
    ds.with_unallocated_storage(Datatype::f64(), &[4]);
    let Error::Format(actual) = fb.write(&write_path).unwrap_err() else {
        panic!("expected a format error from write");
    };
    assert_eq!(actual, expected);
    assert!(!write_path.exists());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let mut seed = FileBuilder::new();
    seed.create_dataset("existing")
        .with_data::<f64>(&[1.0, 2.0]);
    seed.write(&edit_path).unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let file = session::open_rw(&edit_path).unwrap();
    let root = file.root();
    let Error::Format(actual) = root
        .create_dataset("created", |b| stage(b, &calls))
        .unwrap_err()
    else {
        panic!("expected a format error from Group::create_dataset");
    };
    assert_eq!(actual, expected);
    drop(root);

    let mut existing = file.dataset("existing").unwrap();
    let Error::Format(actual) = existing.write_staged(|b| stage(b, &calls)).unwrap_err() else {
        panic!("expected a format error from Dataset::write_staged");
    };
    assert_eq!(actual, expected);
    drop(existing);
    file.close().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn builders_remain_send_sync_and_unwind_safe() {
    fn assert_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}

    assert_traits::<DatasetBuilder>();
    assert_traits::<GroupBuilder>();
    assert_traits::<FinishedGroup>();
    assert_traits::<FileBuilder>();
}
