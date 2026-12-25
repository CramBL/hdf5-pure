use alloc::format;

use hdf5_pure_core::FillTime;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_format::__private as format_private;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use rstest::rstest;

use super::super::ChunkArrayKind;
use super::super::ChunkIndexKind;
use super::super::ChunkOptions;
use super::super::FilterKind;
use super::super::MAX_UNUSED_INDEX_BYTES;
use super::super::StorageAllocation;
use super::support;
use crate::chunked_write;
use crate::error::FormatError;

// The same geometry distinguishes allocated fill chunks from absent storage.
#[test]
fn an_unallocated_dataset_plans_no_chunks_over_the_shape_it_declares() {
    let shape = [1000u64];
    let chunk = [100u64];

    let (kind, slots, span) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &shape,
        &chunk,
        None,
        400,
        false,
        StorageAllocation::Allocated,
    )
    .expect("a dense fixed-shape plan");
    assert!(matches!(kind, ChunkIndexKind::FixedArray));
    assert_eq!(slots.len(), 10, "ten chunks cover the shape");
    assert_eq!(span, 10);

    let (kind, slots, span) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &shape,
        &chunk,
        None,
        400,
        false,
        StorageAllocation::Unallocated,
    )
    .expect("an unallocated plan");
    assert!(
        matches!(
            kind,
            ChunkIndexKind::Unallocated(ChunkArrayKind::FixedArray)
        ),
        "a fixed-shape dataset that stores nothing carries the undefined \
         address, not an index over an empty grid: {kind:?}"
    );
    assert!(slots.is_empty(), "no chunk has a slot");
    assert_eq!(span, 0, "and the index spans none");

    // A nonempty unlimited dataspace has an allocated empty index.
    let (kind, slots, _) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &shape,
        &chunk,
        Some(&[MaxExtent::unlimited()]),
        400,
        false,
        StorageAllocation::Unallocated,
    )
    .expect("an unallocated resizable plan");
    assert!(matches!(kind, ChunkIndexKind::ExtensibleArray), "{kind:?}");
    assert!(slots.is_empty());
}

#[rstest]
#[case::explicit_empty(StorageAllocation::Unallocated, &[0], &[4], Some(&[MaxExtent::unlimited()][..]), true)]
#[case::rotated_empty(StorageAllocation::Unallocated, &[3, 0], &[2, 4], Some(&[MaxExtent::fixed(3).unwrap(), MaxExtent::unlimited()][..]), true)]
#[case::ordinary_empty(StorageAllocation::Allocated, &[0], &[4], Some(&[MaxExtent::unlimited()][..]), false)]
#[case::nonempty_schema(StorageAllocation::Unallocated, &[7], &[4], Some(&[MaxExtent::unlimited()][..]), false)]
#[case::fixed_schema(StorageAllocation::Unallocated, &[0], &[4], None, true)]
fn chunk_index_storage_matches_the_requested_allocation(
    #[case] allocation: StorageAllocation,
    #[case] shape: &[u64],
    #[case] chunks: &[u64],
    #[case] maxshape: Option<&[MaxExtent]>,
    #[case] deferred: bool,
    #[values(false, true)] filtered: bool,
) {
    let mut options = ChunkOptions::default();
    if filtered {
        options.set_filter(FilterKind::Fletcher32);
    }
    let set = chunked_write::compress_chunks(
        chunked_write::DEFAULT_WIDTHS,
        &[],
        shape,
        support::basic_chunk_context(chunks, 4),
        &options,
        maxshape,
        FillPattern::ZERO,
        FillTime::IfSet,
        allocation,
    )
    .unwrap();
    assert!(set.chunks().is_empty());
    let length = chunked_write::chunked_data_len(&set).unwrap();
    let plan = chunked_write::plan_chunked_at(&set, RelativeAddress::new(512)).unwrap();
    assert_eq!(length, plan.data_len);
    assert_eq!(plan.index.len() as u64, length);
    let layout_message = plan.layout.to_bytes();
    let layout = DataLayout::decode_frame(&layout_message, chunked_write::DEFAULT_WIDTHS)
        .unwrap()
        .into_layout();
    let DataLayout::Chunked { index, .. } = layout else {
        panic!("expected chunked storage, got {layout:?}");
    };
    if deferred {
        assert_eq!(length, 0);
        assert!(set.empty_index().is_none());
        assert!(plan.index.is_empty());
        assert_eq!(&layout_message[layout_message.len() - 8..], &[u8::MAX; 8]);
    } else {
        assert!(length > 0);
        assert!(set.empty_index().is_some());
    }
    match index {
        ChunkIndexLayout::ExtensibleArray { address, .. } => {
            assert!(maxshape.is_some());
            assert_eq!(address, (!deferred).then_some(RelativeAddress::new(512)));
        }
        ChunkIndexLayout::FixedArray { address, .. } => {
            assert!(maxshape.is_none());
            assert_eq!(address, None);
        }
        other @ (ChunkIndexLayout::BTreeV1 { .. }
        | ChunkIndexLayout::SingleChunk { .. }
        | ChunkIndexLayout::Implicit { .. }
        | ChunkIndexLayout::BTreeV2 { .. }) => panic!("unexpected index {other:?}"),
    }
}

#[test]
fn a_dense_index_has_no_unused_byte_bound() {
    // A dense index is never bounded, however large: every slot holds a
    // chunk, so none of its bytes describe nothing.
    let many = (MAX_UNUSED_INDEX_BYTES / 8 + 1) as usize;
    let (kind, slots, span) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &[many as u64],
        &[1],
        None,
        8,
        false,
        StorageAllocation::Allocated,
    )
    .expect("a dense index is not bounded");
    assert!(matches!(kind, ChunkIndexKind::FixedArray));
    assert!(slots.iter().copied().eq(0..many as u64));
    assert_eq!(span, many as u64);
}

// Exercise the byte bound through index planning without serializing a file.
// With offsets of 8 bytes, `H5D__farray_idx_create` in `H5Dfarray.c`, HDF5 2.2.0,
// stores 15 bytes per filtered element for version 4 chunks of 4096 bytes:
// 8 address bytes, 3 size bytes, and 4 filter mask bytes.
#[rstest]
#[case::unfiltered(false, 8)]
#[case::filtered(true, 15)]
fn the_index_bound_counts_unused_bytes_rather_than_slots(
    #[case] has_filters: bool,
    #[case] elem: u64,
) {
    // Filtered entries are wider, so the same unused-byte bound permits fewer slots.
    let chunk_bytes = 4096;
    let widest = MAX_UNUSED_INDEX_BYTES / elem + 1;
    let (kind, slots, span) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &[1],
        &[1],
        Some(&[MaxExtent::fixed(widest).unwrap()]),
        chunk_bytes,
        has_filters,
        StorageAllocation::Allocated,
    )
    .unwrap();
    assert!(matches!(kind, ChunkIndexKind::FixedArray));
    assert_eq!(slots, [0]);
    assert_eq!(span, widest);
    let err = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &[1],
        &[1],
        Some(&[MaxExtent::fixed(widest + 1).unwrap()]),
        chunk_bytes,
        has_filters,
        StorageAllocation::Allocated,
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::ChunkedReadError(format!(
            "this shape and maximum shape need a chunk index holding {} elements for 1 chunk(s), so {} bytes of it describe no chunk, past the {} this writer will emit. The unused elements come from the maximum shape exceeding the shape in a dimension other than the one the dataset grows along\nHINT: chunk those dimensions more coarsely, or declare no maximum for them",
            widest + 1,
            widest * elem,
            MAX_UNUSED_INDEX_BYTES,
        ))
    );
}

#[test]
fn growth_along_the_indexed_dimension_leaves_no_unused_slots() {
    // Room to grow along the dimension the dataset grows in costs no unused
    // slots however far it reaches, so it stays accepted.
    let (kind, slots, span) = chunked_write::plan_index_slots(
        chunked_write::DEFAULT_WIDTHS,
        &[8, 8],
        &[4, 4],
        Some(&[MaxExtent::unlimited(), MaxExtent::fixed(8).unwrap()]),
        64,
        false,
        StorageAllocation::Allocated,
    )
    .expect("growth along the indexed dimension leaves no gaps");
    assert!(matches!(kind, ChunkIndexKind::ExtensibleArray));
    assert_eq!(slots, [0, 1, 2, 3]);
    assert_eq!(span, 4);
}

#[test]
fn an_extensible_array_rejects_a_chunk_past_the_slots_it_can_address() {
    let capacity = format_private::extensible_array_capacity();
    assert_eq!(
        capacity, 8_589_934_580,
        "the C library's default creation parameters address this many slots"
    );

    // Two chunks a stride apart: the second sits at slot `stride`.
    let at = |stride: u64| {
        chunked_write::plan_index_slots(
            chunked_write::DEFAULT_WIDTHS,
            &[2, 1],
            &[1, 1],
            Some(&[MaxExtent::unlimited(), MaxExtent::fixed(stride).unwrap()]),
            4,
            false,
            StorageAllocation::Allocated,
        )
    };
    let encoded_capacity = 4_295_229_428;
    let (kind, slots, span) =
        at(encoded_capacity - 1).expect("the final block offset fits its field");
    assert!(matches!(kind, ChunkIndexKind::ExtensibleArray));
    assert_eq!(slots, [0, encoded_capacity - 1]);
    assert_eq!(span, encoded_capacity);
    assert_eq!(
        at(capacity - 1).unwrap_err(),
        FormatError::InvalidExtensibleArrayGeometry
    );
    let err = at(capacity).unwrap_err();
    assert_eq!(
        err,
        FormatError::ChunkedReadError(format!(
            "this shape and maximum shape number a chunk at element {capacity} of the chunk index, past the {capacity} an extensible array can address; the chunk would be dropped\nHINT: chunk the dimensions the dataset does not grow along more coarsely, or give them a smaller maximum"
        ))
    );
}
