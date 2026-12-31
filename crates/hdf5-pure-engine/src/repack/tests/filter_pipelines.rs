use ::test_util;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
use rstest::rstest;
use test_util::data_layout;
use test_util::object_header::{Message, MessageType, v2};

use super::super::*;
use crate::filter_pipeline::FilterDescription;
use crate::scaleoffset::{FillAvailability, ScaleOffsetFill};

#[rstest]
#[case::mandatory(false, &[])]
#[case::optional_with_trailing_bytes(true, &[0xa5, 0, 0])]
fn repack_preserves_an_unallocated_unknown_filter(
    #[case] optional: bool,
    #[case] trailing_bytes: &[u8],
) {
    let mut pipeline = test_util::filter_pipeline::user_filter(optional);
    pipeline.extend_from_slice(trailing_bytes);
    let source = File::from_bytes(unallocated_pipeline_source(&pipeline, &[17], &[8])).unwrap();
    assert_eq!(source.dataset("d").unwrap().chunks().unwrap(), []);

    let destination = File::from_bytes(
        stage(&source, &RepackOptions::new(), REPACK_BUDGET)
            .unwrap()
            .finish()
            .unwrap(),
    )
    .unwrap();
    let dataset = destination.dataset("d").unwrap();
    assert_eq!(dataset.chunks().unwrap(), []);
    assert_eq!(dataset.shape().unwrap(), [17]);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![8]));
    let (state, shared_body) = dataset.filter_pipeline_source().unwrap();
    let (_, body) = state.filter_pipeline(shared_body).unwrap().unwrap();
    assert_eq!(body.as_bytes(), pipeline);
    assert_eq!(dataset.read::<f64>().unwrap(), vec![0.0; 17]);
}

#[rstest]
#[case::mandatory(false)]
#[case::optional(true)]
fn repack_rejects_an_unallocated_contiguous_filter(#[case] optional: bool) {
    let pipeline = test_util::filter_pipeline::user_filter(optional);
    let mut bytes = unallocated_pipeline_source(&pipeline, &[17, 1], &[8, 1]);
    let source = File::from_bytes(bytes.clone()).unwrap();
    let header = source.dataset("d").unwrap().header_address().unwrap();
    drop(source);
    v2::replace_message(
        &mut bytes,
        usize::try_from(header).unwrap(),
        MessageType::DATA_LAYOUT,
        &data_layout::contiguous(u64::MAX, 136),
    );
    let source = File::from_bytes(bytes.clone()).unwrap();
    assert_eq!(
        source.dataset("d").unwrap().layout().unwrap(),
        crate::Layout::Contiguous {
            storage: crate::ContiguousStorage::Unallocated,
            size: 136,
        },
    );
    let dataset = source.dataset("d").unwrap();
    let (state, shared_body) = dataset.filter_pipeline_source().unwrap();
    let (_, body) = state.filter_pipeline(shared_body).unwrap().unwrap();
    assert_eq!(body.as_bytes(), pipeline);
    drop(body);
    drop(state);
    drop(dataset);
    drop(source);
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    std::fs::write(&src, bytes).unwrap();

    let err = repack(&src, &dst, &RepackOptions::new()).unwrap_err();

    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "dataset \"d\": filter pipeline requires chunked storage"
    );
    assert!(!dst.exists());
}

#[test]
fn repack_rejects_an_unallocated_pipeline_with_reserved_flags() {
    let mut pipeline = test_util::filter_pipeline::user_filter(false);
    let mut bytes = unallocated_pipeline_source(&pipeline, &[17], &[8]);
    let source = File::from_bytes(bytes.clone()).unwrap();
    let header_at = source.dataset("d").unwrap().header_address().unwrap();
    drop(source);
    pipeline[7] = 1;
    v2::replace_message(
        &mut bytes,
        usize::try_from(header_at).unwrap(),
        MessageType::FILTER_PIPELINE,
        &pipeline,
    );
    let source = File::from_bytes(bytes).unwrap();

    let error = stage(&source, &RepackOptions::new(), REPACK_BUDGET)
        .map(|_| ())
        .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::InvalidFilterFlags {
            filter_id: 40_500,
            flags: 0x0100
        }
    );
}

#[rstest]
#[case::missing_uses_default(None, DeflateLevel::Six)]
#[case::level_zero(Some(0), DeflateLevel::Zero)]
#[case::level_six(Some(6), DeflateLevel::Six)]
#[case::level_nine(Some(9), DeflateLevel::Nine)]
fn reconstructs_typed_deflate_level(#[case] raw: Option<u32>, #[case] level: DeflateLevel) {
    let pipeline = deflate_pipeline(raw);
    let filters = check_pipeline(Some(&pipeline), &ObjectPathBuf::parse("data").unwrap()).unwrap();
    assert_eq!(filters[0].kind, FilterKind::Deflate(level));
}

#[rstest]
#[case::above_level_limit(10)]
#[case::u8_limit(255)]
#[case::above_u8_limit(256)]
#[case::six_in_low_byte(262)]
#[case::u32_limit(u32::MAX)]
fn rejects_invalid_deflate_metadata_without_truncation(#[case] level: u32) {
    let pipeline = deflate_pipeline(Some(level));
    let error =
        check_pipeline(Some(&pipeline), &ObjectPathBuf::parse("data").unwrap()).unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::InvalidDeflateLevel { level });
}

// Synthetic filter parameters cover both defined and undefined fill availability.
#[test]
fn a_repacked_scale_offset_filter_keeps_the_sources_fill_availability() {
    let ty = scaleoffset::scale_offset_type_from_datatype(&Datatype::i32())
        .expect("i32 is a scale-offset type");
    let carried = |fill: ScaleOffsetFill<'_>| {
        let pipeline = Some(
            FilterPipeline::new(
                FILTER_PIPELINE_VERSION_TWO,
                vec![FilterDescription {
                    filter_id: FILTER_SCALEOFFSET,
                    name: None,
                    flags: 0,
                    client_data: scaleoffset::build_cd_values(
                        ScaleOffset::Integer(0),
                        ty,
                        4,
                        16,
                        fill,
                    )
                    .unwrap(),
                }],
            )
            .unwrap(),
        );
        let mut db = DatasetBuilder::new("d");
        carry_shape_and_pipeline(
            &mut db,
            &[16],
            None,
            &DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                // Version 3 chunked layouts store the element size as a trailing
                // dimension, which `carry_shape_and_pipeline` trims.
                chunk_dimensions: vec![16, 4],
                index: ChunkIndexLayout::BTreeV1 {
                    address: Some(RelativeAddress::new(0x1000)),
                },
            },
            // Decode fill availability through `check_pipeline`, as production
            // callers do.
            &check_pipeline(pipeline.as_ref(), &ObjectPathBuf::parse("d").unwrap())
                .expect("integer scale-offset repacks"),
        );
        let [
            FilterSpec {
                kind: FilterKind::ScaleOffset(_, fill),
                ..
            },
        ] = db.chunk_options().filters[..]
        else {
            panic!(
                "expected one scale-offset filter, got {:?}",
                db.chunk_options().filters
            );
        };
        fill
    };

    assert_eq!(
        carried(ScaleOffsetFill::Undefined),
        FillAvailability::Undefined
    );
    assert_eq!(
        carried(ScaleOffsetFill::Defined(None)),
        FillAvailability::Defined
    );
}

#[test]
fn repack_rejects_lossy_explicit_integer_scale_offset_minbits() {
    let ty = scaleoffset::scale_offset_type_from_datatype(&Datatype::i32())
        .expect("i32 is a scale-offset type");
    let pipeline = FilterPipeline::new(
        FILTER_PIPELINE_VERSION_TWO,
        vec![FilterDescription {
            filter_id: FILTER_SCALEOFFSET,
            name: None,
            flags: 0,
            client_data: scaleoffset::build_cd_values(
                ScaleOffset::Integer(8),
                ty,
                4,
                16,
                ScaleOffsetFill::Undefined,
            )
            .unwrap(),
        }],
    )
    .unwrap();
    let err = check_pipeline(Some(&pipeline), &ObjectPathBuf::parse("d").unwrap()).unwrap_err();
    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "dataset \"d\": only lossless integer scale-offset can be repacked faithfully"
    );
}

// A synthetic pipeline represents a combination rejected by the public builder.
#[test]
fn lzf_plus_deflate_pipeline_is_rejected() {
    let pipeline = FilterPipeline::new(
        FILTER_PIPELINE_VERSION_TWO,
        vec![
            FilterDescription {
                filter_id: FILTER_LZF,
                name: Some("lzf".into()),
                flags: 0,
                client_data: vec![],
            },
            FilterDescription {
                filter_id: FILTER_DEFLATE,
                name: None,
                flags: 0,
                client_data: vec![6],
            },
        ],
    )
    .unwrap();
    let err = check_pipeline(Some(&pipeline), &ObjectPathBuf::parse("d").unwrap()).unwrap_err();
    let Error::RepackUnsupported(reason) = err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "dataset \"d\": an lzf + deflate pipeline cannot be re-encoded faithfully"
    );
}

fn unallocated_pipeline_source(pipeline: &[u8], shape: &[u64], chunks: &[u64]) -> Vec<u8> {
    let header_bytes = v2::Header::new()
        .message(Message::new(MessageType::FILTER_PIPELINE, pipeline))
        .build();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &header_bytes,
        AccessMode::ReadOnly,
        0,
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == hdf5_pure_core::MessageType::FILTER_PIPELINE)
        .unwrap();
    let retained = RetainedFilterPipeline::from_resolved(ResolvedBody::Inline(body))
        .unwrap()
        .1
        .into_owned();
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d");
    dataset
        .with_unallocated_storage(Datatype::f64(), shape)
        .with_chunks(chunks);
    dataset.chunk_options_mut().unallocated_pipeline = Some(retained);
    builder.finish().unwrap()
}

fn deflate_pipeline(level: Option<u32>) -> FilterPipeline {
    FilterPipeline::new(
        FILTER_PIPELINE_VERSION_TWO,
        vec![FilterDescription {
            filter_id: FILTER_DEFLATE,
            name: None,
            flags: 0,
            client_data: level.into_iter().collect(),
        }],
    )
    .unwrap()
}

const FILTER_PIPELINE_VERSION_TWO: u8 = 2;
