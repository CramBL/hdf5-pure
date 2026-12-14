use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private as filters;
use hdf5_pure_data::__private::EncodedChunk;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::LogicalChunkSize;
use hdf5_pure_filter::__private::{FILTER_SHUFFLE, FilterScratch};
use hdf5_pure_format::__private::{
    FILTER_PIPELINE_VERSION_TWO, FilterDescription, FilterPipeline, Narrow, OwnedBody,
};
use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
use rstest::rstest;

use super::super::ChunkIndexKind;
use super::super::ChunkOptions;
use super::super::CompressedChunkSet;
use super::super::FilterKind;
use super::super::PartialEdgeFiltering;
use super::super::PlannedChunkIndex;
use super::super::StorageAllocation;
use super::support;
use crate::chunked_write;
use crate::error::FormatError;
use crate::file_writer;
use crate::filter_pipeline::RetainedFilterPipeline;

#[test]
fn split_into_chunks_rejects_unknown_fill_only_for_partial_chunks() {
    let elem = support::nonzero_usize(4);
    let data = vec![0u8; 8 * 4];

    // 8 elements in chunks of 4: two whole chunks, nothing uncovered.
    assert_eq!(
        chunked_write::split_into_chunks(&data, &[8], &[4], elem, FillPattern::UNKNOWN).unwrap(),
        vec![vec![0; 16], vec![0; 16]]
    );

    // 5 elements in chunks of 4: the second chunk has three uncovered slots.
    assert!(matches!(
        chunked_write::split_into_chunks(&data[..5 * 4], &[5], &[4], elem, FillPattern::UNKNOWN),
        Err(FormatError::UnreadableFillValue)
    ));

    // The outer overhang requires padding whole rows.
    assert!(matches!(
        chunked_write::split_into_chunks(
            &data[..3 * 2 * 4],
            &[3, 2],
            &[2, 2],
            elem,
            FillPattern::UNKNOWN
        ),
        Err(FormatError::UnreadableFillValue)
    ));
}

#[rstest]
#[case::zero(FillPattern::ZERO, &[0; 12])]
#[case::defined(FillPattern::new(FillTime::IfSet, Some(&[7; 4]), support::nonzero_usize(4)), &[7; 12])]
fn known_fill_pads_partial_chunks(#[case] fill: FillPattern<'_>, #[case] padding: &[u8]) {
    assert_eq!(
        chunked_write::split_into_chunks(&[0; 20], &[5], &[4], support::nonzero_usize(4), fill)
            .unwrap(),
        vec![vec![0; 16], [&[0; 4][..], padding].concat()]
    );
}

#[test]
fn every_split_chunk_is_a_whole_chunk() {
    let cases: &[(&[u64], &[u64])] = &[
        (&[8], &[4]),             // even
        (&[7], &[4]),             // innermost overhang
        (&[1], &[512]),           // a single, almost entirely empty chunk
        (&[4, 6], &[2, 3]),       // even, 2-D
        (&[5, 6], &[2, 3]),       // outer overhang
        (&[4, 7], &[2, 3]),       // inner overhang
        (&[5, 7], &[2, 3]),       // both
        (&[3, 5, 7], &[2, 2, 4]), // both, 3-D
    ];
    for &(shape, chunk_dims) in cases {
        for elem in [1usize, 4, 8] {
            let n: u64 = shape.iter().product();
            let raw = vec![0u8; (n as usize) * elem];
            let expected = LogicalChunkSize::full(chunk_dims, support::nonzero_usize(elem))
                .unwrap()
                .get();
            let chunks = chunked_write::split_into_chunks(
                &raw,
                shape,
                chunk_dims,
                support::nonzero_usize(elem),
                FillPattern::ZERO,
            )
            .unwrap();
            assert!(
                !chunks.is_empty(),
                "shape {shape:?} chunk {chunk_dims:?} must produce chunks"
            );
            for (i, c) in chunks.iter().enumerate() {
                assert_eq!(
                    c.len() as u64,
                    expected,
                    "chunk {i} of shape {shape:?} chunk {chunk_dims:?} elem {elem} \
                     is not a whole chunk"
                );
            }
        }
    }
}

#[rstest]
#[case::just_over(1 << 29)]
#[case::unallocatable(1 << 40)]
fn a_created_chunk_larger_than_u32_max_bytes_is_rejected(
    #[case] chunk_len: u64,
    #[values(StorageAllocation::Allocated, StorageAllocation::Unallocated)]
    allocation: StorageAllocation,
) {
    let chunk_dims = [chunk_len];
    let raw: &[u8] = match allocation {
        StorageAllocation::Allocated => &[0; 8],
        StorageAllocation::Unallocated => &[],
    };
    let Err(err) = chunked_write::compress_chunks(
        file_writer::WIDTHS,
        raw,
        &[1],
        support::basic_chunk_context(&chunk_dims, 8),
        &ChunkOptions {
            chunk_dims: Some(chunk_dims.to_vec()),
            ..ChunkOptions::default()
        },
        None,
        FillPattern::ZERO,
        FillTime::IfSet,
        allocation,
    ) else {
        panic!("expected InvalidChunkGeometry");
    };
    assert_eq!(
        err,
        FormatError::InvalidChunkGeometry(
            "chunk logical byte size exceeds the reader's single-chunk allocation limit"
        )
    );
}

#[rstest]
#[case::rank_one(&[19], &[4], 38)]
#[case::short_rank_one(&[19], &[4], 17)]
#[case::full_width(&[8, 6], &[2, 6], 96)]
#[case::short_full_width(&[8, 6], &[2, 6], 71)]
#[case::gathered(&[8, 6], &[2, 3], 96)]
#[case::edges(&[7, 5], &[2, 3], 70)]
#[case::short_edges(&[7, 5], &[2, 3], 33)]
#[case::slabs(&[3, 4, 5], &[1, 4, 5], 120)]
#[case::gathered_rank_three(&[3, 4, 5], &[2, 3, 2], 120)]
#[case::empty(&[0, 4], &[2, 2], 0)]
fn incremental_encoding_matches_collected_chunk_bytes(
    #[case] shape: &[u64],
    #[case] chunks: &[u64],
    #[case] input_len: usize,
    #[values(
        None,
        Some(FilterKind::Shuffle),
        Some(FilterKind::Lzf),
        Some(FilterKind::Fletcher32)
    )]
    filter: Option<FilterKind>,
    #[values(PartialEdgeFiltering::Apply, PartialEdgeFiltering::Skip)] edges: PartialEdgeFiltering,
) {
    let raw = (0..input_len)
        .map(|byte| u8::try_from(byte).unwrap())
        .collect::<Vec<_>>();
    let fill = FillPattern::new(
        FillTime::IfSet,
        Some(&[241, 242]),
        support::nonzero_usize(2),
    );
    let ctx = support::basic_chunk_context(chunks, 2);
    let mut options = ChunkOptions {
        partial_edge_filtering: Some(edges),
        ..ChunkOptions::default()
    };
    if let Some(filter) = filter {
        options.set_filter(filter);
    }
    let pipeline = options.build_pipeline(&ctx, fill).unwrap();
    let mut scratch = FilterScratch::new();
    let expected =
        chunked_write::split_into_chunks(&raw, shape, chunks, support::nonzero_usize(2), fill)
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(index, logical)| {
                let mut remaining = index.to_u64();
                let mut partial = false;
                for (&dimension, &chunk) in shape.iter().zip(chunks).rev() {
                    let count = dimension.div_ceil(chunk);
                    let offset = (remaining % count) * chunk;
                    remaining /= count;
                    partial |= chunk > dimension - offset;
                }
                match &pipeline {
                    Some(pipeline) if edges == PartialEdgeFiltering::Apply || !partial => {
                        filters::compress_chunk_with(&mut scratch, &logical, pipeline, ctx).unwrap()
                    }
                    _ => logical,
                }
            })
            .collect::<Vec<_>>();
    let actual = chunked_write::compress_chunks(
        file_writer::WIDTHS,
        &raw,
        shape,
        ctx,
        &options,
        None,
        fill,
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )
    .unwrap();
    assert_eq!(
        actual
            .chunks()
            .iter()
            .map(EncodedChunk::bytes)
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(actual.has_filters(), pipeline.is_some());
    assert_eq!(
        actual
            .chunks()
            .iter()
            .map(EncodedChunk::filter_mask)
            .collect::<Vec<_>>(),
        vec![0; expected.len()]
    );
    assert_eq!(
        actual.slot_of_chunk(),
        (0..expected.len().to_u64()).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::empty(&[0, 4], StorageAllocation::Allocated)]
#[case::unallocated(&[7, 5], StorageAllocation::Unallocated)]
fn filtered_datasets_without_chunks_skip_gathering(
    #[case] shape: &[u64],
    #[case] allocation: StorageAllocation,
) {
    let mut options = ChunkOptions::default();
    options.set_filter(FilterKind::Shuffle);
    let set = chunked_write::compress_chunks(
        file_writer::WIDTHS,
        &[],
        shape,
        support::basic_chunk_context(&[2, 2], 2),
        &options,
        None,
        FillPattern::UNKNOWN,
        FillTime::IfSet,
        allocation,
    )
    .unwrap();
    assert!(set.chunks().is_empty());
    assert!(set.has_filters());
    assert!(set.slot_of_chunk().is_empty());
}

// The fill value is 7, while splitting an empty input would materialize zero-filled chunks.
#[test]
fn an_unallocated_dataset_encodes_no_chunk_bytes() {
    let shape = [1000u64];
    let chunk = [100u64];
    let fill = [7u8, 0, 0, 0];
    let elem = NonZeroUsize::new(4).unwrap();

    let set = chunked_write::compress_chunks(
        file_writer::WIDTHS,
        &[],
        &shape,
        support::basic_chunk_context(&chunk, 4),
        &ChunkOptions::default(),
        None,
        FillPattern::new(FillTime::IfSet, Some(&fill), elem),
        FillTime::IfSet,
        StorageAllocation::Unallocated,
    )
    .expect("an unallocated set");
    assert_eq!(set.chunks().len(), 0, "no chunk was encoded");
    assert_eq!(
        chunked_write::chunked_data_len(&set).unwrap(),
        0,
        "and the dataset occupies no data region"
    );

    let assembled = chunked_write::assemble_chunked_at(&set, RelativeAddress::new(0x1000)).unwrap();
    assert!(assembled.data_bytes.is_empty(), "nothing to write out");
    // The undefined address represents unallocated storage in the layout message.
    assert!(
        assembled
            .layout_message
            .windows(8)
            .any(|w| w == u64::MAX.to_le_bytes()),
        "the layout message must carry the undefined address: {:?}",
        assembled.layout_message
    );

    // The same geometry with its storage allocated is the grid this avoids.
    let raw = vec![0u8; 1000 * 4];
    let dense = chunked_write::compress_chunks(
        file_writer::WIDTHS,
        &raw,
        &shape,
        support::basic_chunk_context(&chunk, 4),
        &ChunkOptions::default(),
        None,
        FillPattern::new(FillTime::IfSet, Some(&fill), elem),
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )
    .expect("a dense set");
    assert_eq!(dense.chunks().len(), 10);
    assert!(chunked_write::chunked_data_len(&dense).unwrap() >= 4000);
}

#[test]
fn split_1d_single_chunk() {
    let data = support::f64_to_bytes(&[1.0, 2.0, 3.0]);
    let result = chunked_write::split_into_chunks(
        &data,
        &[3],
        &[3],
        support::nonzero_usize(8),
        FillPattern::ZERO,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(support::bytes_to_f64(&result[0]), vec![1.0, 2.0, 3.0]);
}

#[test]
fn split_1d_multiple_chunks() {
    let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let data = support::f64_to_bytes(&values);
    let result = chunked_write::split_into_chunks(
        &data,
        &[10],
        &[4],
        support::nonzero_usize(8),
        FillPattern::ZERO,
    )
    .unwrap();
    assert_eq!(result.len(), 3); // ceil(10/4) = 3
    // Chunk `i` starts at element `4 * i`.
    assert_eq!(support::bytes_to_f64(&result[0]), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(support::bytes_to_f64(&result[1]), vec![4.0, 5.0, 6.0, 7.0]);
    // Last chunk: 2 valid + 2 padding zeros
    assert_eq!(support::bytes_to_f64(&result[2]), vec![8.0, 9.0, 0.0, 0.0]);
}

#[test]
fn split_2d_chunks() {
    // 4x4 dataset, 2x2 chunks -> 4 chunks
    let values: Vec<f64> = (0..16).map(|i| i as f64).collect();
    let data = support::f64_to_bytes(&values);
    let result = chunked_write::split_into_chunks(
        &data,
        &[4, 4],
        &[2, 2],
        support::nonzero_usize(8),
        FillPattern::ZERO,
    )
    .unwrap();
    assert_eq!(result.len(), 4);
    // Row-major chunk (0, 0): elements [0, 1, 4, 5].
    assert_eq!(support::bytes_to_f64(&result[0]), vec![0.0, 1.0, 4.0, 5.0]);
    // chunk (0,2): elements [2,3,6,7]
    assert_eq!(support::bytes_to_f64(&result[1]), vec![2.0, 3.0, 6.0, 7.0]);
    // chunk (2,0): elements [8,9,12,13]
    assert_eq!(
        support::bytes_to_f64(&result[2]),
        vec![8.0, 9.0, 12.0, 13.0]
    );
    // chunk (2,2): elements [10,11,14,15]
    assert_eq!(
        support::bytes_to_f64(&result[3]),
        vec![10.0, 11.0, 14.0, 15.0]
    );
}

#[test]
fn compressed_chunk_set_preserves_compact_size() {
    #[cfg(target_pointer_width = "64")]
    assert_eq!(core::mem::size_of::<CompressedChunkSet>(), 120);
}

#[test]
fn compressed_chunk_set_binds_prepared_payload_to_widths_and_index() {
    let mut options = ChunkOptions {
        chunk_dims: Some(vec![4]),
        ..ChunkOptions::default()
    };
    options.set_filter(FilterKind::Fletcher32);
    let raw: Vec<u8> = (0_i32..6).flat_map(i32::to_le_bytes).collect();
    let ctx = support::basic_chunk_context(&[4], 4);
    let index = PlannedChunkIndex::plan(
        file_writer::WIDTHS,
        &[6],
        &[4],
        ctx.element_size,
        Some(&[MaxExtent::Unlimited]),
        options.has_filters(StorageAllocation::Allocated),
        StorageAllocation::Allocated,
    )
    .unwrap();
    let payload = options
        .encode_payload(
            ctx,
            &[6],
            FillPattern::ZERO,
            FillTime::IfSet,
            StorageAllocation::Allocated,
            &raw,
        )
        .unwrap();
    let set = CompressedChunkSet::from_prepared(index, payload).unwrap();
    assert!(matches!(set.kind(), ChunkIndexKind::ExtensibleArray));
    assert_eq!(set.chunks().len(), 2);
    assert_eq!(set.slot_of_chunk(), [0, 1]);
    assert_eq!(set.slot_span(), 2);
}

#[test]
fn chunk_options_encode_payload_preserves_retained_unallocated_pipeline_without_chunks() {
    let pipeline = FilterPipeline::new(
        FILTER_PIPELINE_VERSION_TWO,
        vec![FilterDescription {
            filter_id: FILTER_SHUFFLE,
            name: None,
            flags: 0,
            client_data: Vec::new(),
        }],
    )
    .unwrap();
    let (_, retained) = RetainedFilterPipeline::from_resolved(ResolvedBody::Shared(
        OwnedBody::exact_object(pipeline.to_bytes()),
    ))
    .unwrap();
    let expected = retained.as_bytes().to_vec();
    let options = ChunkOptions {
        chunk_dims: Some(vec![4]),
        unallocated_pipeline: Some(retained),
        ..ChunkOptions::default()
    };
    let parts = options
        .encode_payload(
            support::basic_chunk_context(&[4], 4),
            &[6],
            FillPattern::ZERO,
            FillTime::IfSet,
            StorageAllocation::Unallocated,
            &[],
        )
        .unwrap()
        .into_parts();
    assert!(parts.chunks.is_empty());
    assert_eq!(parts.chunk_bytes, 16);
    assert_eq!(parts.pipeline_message.as_deref(), Some(expected.as_slice()));
}
