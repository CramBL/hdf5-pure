use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
use hdf5_pure_format::__private::DataLayout;
use rstest::rstest;

use super::super::ChunkArrayKind;
use super::super::ChunkMeta;
use super::super::ChunkProvider;
use super::super::VerbatimChunks;
use super::support;
use crate::chunked_write;
use crate::error::FormatError;

#[rstest]
#[case::single(&[1], None, &[0], 0, None)]
#[case::fixed(&[4], None, &[0, 1, 2, 3], 4, Some(ChunkArrayKind::FixedArray))]
#[case::fixed_sparse(&[2, 2], Some(&[MaxExtent::fixed(2).unwrap(), MaxExtent::fixed(8).unwrap()][..]), &[0, 1, 8, 9], 16, Some(ChunkArrayKind::FixedArray))]
#[case::extensible(&[4], Some(&[MaxExtent::unlimited()][..]), &[0, 1, 2, 3], 4, Some(ChunkArrayKind::ExtensibleArray))]
#[case::rotated(&[2, 2], Some(&[MaxExtent::fixed(8).unwrap(), MaxExtent::unlimited()][..]), &[0, 8, 1, 9], 10, Some(ChunkArrayKind::ExtensibleArray))]
fn prepared_verbatim_chunks_retain_records_and_shared_array_geometry(
    #[case] shape: &[u64],
    #[case] maxshape: Option<&[MaxExtent]>,
    #[case] occupied: &[u64],
    #[case] span: u64,
    #[case] array: Option<ChunkArrayKind>,
    #[values(false, true)] filtered: bool,
) {
    let dimensions = vec![1; shape.len()];
    let meta = vec![
        ChunkMeta {
            compressed_size: 8,
            filter_mask: u32::from(filtered)
        };
        occupied.len()
    ];
    let mut prepared = VerbatimChunks::new(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        shape,
        &dimensions,
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        filtered.then_some(&[][..]),
        RelativeAddress::ZERO,
        maxshape,
    )
    .unwrap();
    assert_eq!(
        prepared.payload_len(),
        u64::try_from(meta.len()).unwrap() * 8
    );
    assert_eq!(prepared.slot_of_chunk, occupied);
    assert_eq!(prepared.index_slots, span);
    let records = prepared.records.as_ptr();
    let capacity = prepared.records.capacity();
    prepared
        .assign_data_address(RelativeAddress::new(1 << 40))
        .unwrap();
    assert_eq!(prepared.records.as_ptr(), records);
    assert_eq!(prepared.records.capacity(), capacity);
    for (position, record) in prepared.records.iter().enumerate() {
        assert_eq!(
            record.address.get(),
            (1 << 40) + u64::try_from(position).unwrap() * 8
        );
        assert_eq!(record.stored_size, 8);
        assert_eq!(record.filter_mask, u32::from(filtered));
    }
    match (array, prepared.array_geometry()) {
        (None, None) => {}
        (Some(expected), Some(geometry)) => {
            match (expected, geometry.kind) {
                (ChunkArrayKind::FixedArray, ChunkArrayKind::FixedArray)
                | (ChunkArrayKind::ExtensibleArray, ChunkArrayKind::ExtensibleArray) => {}
                actual => panic!("unexpected array kinds: {actual:?}"),
            }
            let mut sorted = occupied.to_vec();
            sorted.sort_unstable();
            assert_eq!(geometry.occupied.as_ref(), sorted);
            assert_eq!(geometry.slots, span);
            assert_eq!(geometry.chunk_bytes, 8);
            assert_eq!(geometry.filtered, filtered);
            assert_eq!(
                matches!(geometry.occupied, Cow::Borrowed(_)),
                occupied.windows(2).all(|pair| pair[0] <= pair[1])
            );
        }
        _ => panic!("unexpected array geometry"),
    }
    let message = prepared
        .build_layout(RelativeAddress::new(8_192))
        .unwrap()
        .to_bytes();
    let DataLayout::Chunked {
        chunk_dimensions: dims,
        index,
        ..
    } = DataLayout::decode_frame(&message, chunked_write::DEFAULT_WIDTHS)
        .unwrap()
        .into_layout()
    else {
        panic!("expected a chunked layout");
    };
    let mut expected_dimensions = vec![1; shape.len()];
    expected_dimensions.push(8);
    assert_eq!(dims, expected_dimensions);
    match (array, index) {
        (None, ChunkIndexLayout::SingleChunk { address, .. }) => {
            assert_eq!(address.unwrap().get(), 1 << 40)
        }
        (Some(ChunkArrayKind::FixedArray), ChunkIndexLayout::FixedArray { address, .. })
        | (
            Some(ChunkArrayKind::ExtensibleArray),
            ChunkIndexLayout::ExtensibleArray { address, .. },
        ) => assert_eq!(address.unwrap().get(), 8_192),
        actual => panic!("unexpected chunk index: {actual:?}"),
    }
}

#[rstest]
#[case::last_valid(u64::MAX - 32, false)]
#[case::overflow(u64::MAX - 31, true)]
fn assigning_verbatim_addresses_preserves_records_on_overflow(
    #[case] address: u64,
    #[case] overflow: bool,
) {
    let meta = vec![
        ChunkMeta {
            compressed_size: 8,
            filter_mask: 0
        };
        4
    ];
    let mut prepared = VerbatimChunks::new(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[4],
        &[1],
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        None,
        RelativeAddress::new(512),
        None,
    )
    .unwrap();
    let before = prepared.records.clone();
    if overflow {
        let error = prepared
            .assign_data_address(RelativeAddress::new(address))
            .unwrap_err();
        assert_eq!(
            error,
            FormatError::OffsetOverflow {
                offset: address,
                length: 32
            }
        );
        assert_eq!(prepared.records, before);
        assert_eq!(prepared.data_address.get(), 512);
    } else {
        prepared
            .assign_data_address(RelativeAddress::new(address))
            .unwrap();
        assert_eq!(prepared.records.last().unwrap().address.get(), u64::MAX - 8);
        assert_eq!(prepared.data_address.get(), address);
    }
}

#[rstest]
#[case::above_four_gibibytes(1 << 40, false)]
#[case::last_valid(u64::MAX - 16, false)]
#[case::overflow(u64::MAX - 15, true)]
fn payload_descriptor_relocation_preserves_records_and_capacity(
    #[case] address: u64,
    #[case] overflow: bool,
) {
    let prepared = VerbatimChunks::new(
        chunked_write::DEFAULT_WIDTHS,
        &[
            ChunkMeta {
                compressed_size: 7,
                filter_mask: 1,
            },
            ChunkMeta {
                compressed_size: 9,
                filter_mask: 2,
            },
        ],
        &[2, 1],
        &[1, 1],
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        Some(&[]),
        RelativeAddress::new(512),
        Some(&[MaxExtent::fixed(2).unwrap(), MaxExtent::fixed(8).unwrap()]),
    )
    .unwrap();
    let mut payload = prepared.into_payload();
    let before = payload.records.clone();
    let records = payload.records.as_ptr();
    let capacity = payload.records.capacity();
    let slots = payload.slot_of_chunk.clone();
    let result = payload.assign_data_address(RelativeAddress::new(address));
    if overflow {
        assert_eq!(
            result.unwrap_err(),
            FormatError::OffsetOverflow {
                offset: address,
                length: 16
            }
        );
        assert_eq!(payload.records, before);
    } else {
        result.unwrap();
        let mut expected = before;
        expected[0].address = RelativeAddress::new(address);
        expected[1].address = RelativeAddress::new(address + 7);
        assert_eq!(payload.records, expected);
    }
    assert_eq!(payload.records.as_ptr(), records);
    assert_eq!(payload.records.capacity(), capacity);
    assert_eq!(payload.slot_of_chunk, slots);
    assert_eq!(payload.slot_of_chunk, [0, 8]);
    assert_eq!(payload.index_slots, 16);
    assert_eq!(payload.len(), 16);
}

#[rstest]
#[case::largest(u64::from(u32::MAX), false)]
#[case::too_wide(u64::from(u32::MAX) + 1, true)]
fn verbatim_preparation_checks_stored_dimension_widths(
    #[case] dimension: u64,
    #[case] too_wide: bool,
) {
    let meta = [ChunkMeta {
        compressed_size: dimension,
        filter_mask: 0,
    }];
    let result = VerbatimChunks::new(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[1],
        &[dimension],
        support::nonzero_usize(1),
        ChunkedLayoutFlags::NONE,
        None,
        RelativeAddress::ZERO,
        None,
    );
    if too_wide {
        let Err(error) = result else {
            panic!("expected a stored dimension width error");
        };
        assert_eq!(
            error,
            FormatError::ValueTooLargeForRepresentation {
                value: dimension,
                target: "32 bits"
            }
        );
    } else {
        let prepared = result.unwrap();
        assert_eq!(prepared.payload_len(), dimension);
        let message = prepared
            .build_layout(RelativeAddress::new(512))
            .unwrap()
            .to_bytes();
        let DataLayout::Chunked {
            chunk_dimensions, ..
        } = DataLayout::decode_frame(&message, chunked_write::DEFAULT_WIDTHS)
            .unwrap()
            .into_layout()
        else {
            panic!("expected a chunked layout");
        };
        assert_eq!(chunk_dimensions, [dimension, 1]);
    }
}

#[test]
fn verbatim_preparation_rejects_payload_length_overflow() {
    let meta = [
        ChunkMeta {
            compressed_size: u64::MAX,
            filter_mask: 0,
        },
        ChunkMeta {
            compressed_size: 1,
            filter_mask: 0,
        },
    ];
    let Err(error) = VerbatimChunks::new(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[2],
        &[1],
        support::nonzero_usize(1),
        ChunkedLayoutFlags::NONE,
        None,
        RelativeAddress::ZERO,
        None,
    ) else {
        panic!("expected payload length overflow");
    };
    assert_eq!(
        error,
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
}

#[test]
fn a_verbatim_plan_reserves_only_the_chunks_and_the_index() {
    let meta: Vec<ChunkMeta> = [37u64, 111, 5]
        .into_iter()
        .map(|compressed_size| ChunkMeta {
            compressed_size,
            filter_mask: 0,
        })
        .collect();
    let layout = chunked_write::plan_chunked_data_verbatim(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[21],
        &[7],
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        Some(&[]),
        RelativeAddress::new(0x1000),
        None,
    )
    .unwrap();

    let planned: Vec<u64> = layout.plan.chunks.iter().map(|c| c.stored_size).collect();
    assert_eq!(planned, vec![37, 111, 5]);

    // Compare the planned length with bytes written by an independent chunk provider.
    struct SizedChunks<'a>(&'a [u64]);
    impl ChunkProvider for SizedChunks<'_> {
        fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
            out.resize(self.0[index] as usize, 0xAB);
            Ok(())
        }
    }
    let sizes: Vec<u64> = meta.iter().map(|m| m.compressed_size).collect();
    let mut emitted: Vec<u8> = Vec::new();
    chunked_write::emit_chunked_data_verbatim(&mut emitted, &layout.plan, &SizedChunks(&sizes))
        .unwrap();
    assert_eq!(emitted.len() as u64, layout.plan.total_len);
    let chunk_bytes: u64 = sizes.iter().sum();
    assert!(
        layout.plan.total_len > chunk_bytes,
        "three chunks take a fixed array, so the region is longer than its chunk bytes"
    );

    // Check each index signature at its planned offset as well as the total length.
    for (label, shape, maxshape, chunk_sizes, signature) in [
        (
            "fixed array",
            &[21u64][..],
            None,
            &[37u64, 111, 5][..],
            Some(&b"FAHD"[..]),
        ),
        (
            "extensible array",
            &[21u64][..],
            Some(&[MaxExtent::unlimited()][..]),
            &[37u64, 111, 5][..],
            Some(&b"EAHD"[..]),
        ),
        // A single fixed chunk uses the single-chunk layout, which stores the
        // address in the layout message with no index bytes.
        ("single chunk", &[7u64][..], None, &[37u64][..], None),
    ] {
        let meta: Vec<ChunkMeta> = chunk_sizes
            .iter()
            .map(|&compressed_size| ChunkMeta {
                compressed_size,
                filter_mask: 0,
            })
            .collect();
        let layout = chunked_write::plan_chunked_data_verbatim(
            chunked_write::DEFAULT_WIDTHS,
            &meta,
            shape,
            &[7],
            support::nonzero_usize(8),
            ChunkedLayoutFlags::NONE,
            Some(&[]),
            RelativeAddress::new(0x1000),
            maxshape,
        )
        .unwrap();
        let mut emitted: Vec<u8> = Vec::new();
        chunked_write::emit_chunked_data_verbatim(
            &mut emitted,
            &layout.plan,
            &SizedChunks(chunk_sizes),
        )
        .unwrap();

        let chunk_bytes: usize = chunk_sizes.iter().sum::<u64>() as usize;
        assert_eq!(
            emitted.len() as u64,
            layout.plan.total_len,
            "{label}: the emit must fill the planned region"
        );
        match signature {
            Some(sig) => assert_eq!(
                &emitted[chunk_bytes..chunk_bytes + 4],
                sig,
                "{label}: the index must begin where the last chunk ends"
            ),
            None => assert_eq!(
                emitted.len(),
                chunk_bytes,
                "{label}: nothing may follow the chunk bytes"
            ),
        }
    }
}

#[test]
fn a_verbatim_plan_with_no_chunks_is_rejected() {
    let result = chunked_write::plan_chunked_data_verbatim(
        chunked_write::DEFAULT_WIDTHS,
        &[],
        &[21],
        &[7],
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        None,
        RelativeAddress::new(0x1000),
        None,
    );
    let Err(err) = result else {
        panic!("expected a verbatim plan without chunks to be rejected");
    };
    assert_eq!(
        err,
        FormatError::ChunkedReadError(
            "a verbatim chunked dataset requires at least one chunk".into()
        )
    );
}

#[test]
fn a_verbatim_chunk_too_large_for_its_index_field_fails() {
    let meta = [37, 70_000, 5].map(|compressed_size| ChunkMeta {
        compressed_size,
        filter_mask: 0,
    });
    let err = chunked_write::plan_chunked_data_verbatim(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[6],
        &[2],
        support::nonzero_usize(1),
        ChunkedLayoutFlags::NONE,
        Some(&[]),
        RelativeAddress::new(0x1000),
        None,
    )
    .err()
    .unwrap();
    let FormatError::ChunkedReadError(message) = &err else {
        panic!("expected ChunkedReadError, got {err:?}");
    };
    assert_eq!(
        message,
        "chunk 1 of a verbatim chunked dataset stores 70000 bytes, more than the chunk index \
         records for a filtered chunk of 2 bytes"
    );
}

#[rstest]
#[case::fixed_array(&[21], None, 3)]
#[case::extensible_array(&[21], Some(&[MaxExtent::unlimited()][..]), 3)]
#[case::single_chunk(&[7], None, 1)]
fn a_verbatim_plan_stores_the_partial_edge_chunk_flag_it_is_given(
    #[case] shape: &[u64],
    #[case] maxshape: Option<&[MaxExtent]>,
    #[case] chunks: usize,
    #[values(false, true)] stored_raw: bool,
    #[values(None, Some(&[][..]))] pipeline_message: Option<&[u8]>,
) {
    let flags = if stored_raw {
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS)
    } else {
        ChunkedLayoutFlags::NONE
    };
    let meta = vec![
        ChunkMeta {
            compressed_size: 56,
            filter_mask: 0,
        };
        chunks
    ];
    let layout = chunked_write::plan_chunked_data_verbatim(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        shape,
        &[7],
        support::nonzero_usize(8),
        flags,
        pipeline_message,
        RelativeAddress::new(0x1000),
        maxshape,
    )
    .unwrap();
    let DataLayout::Chunked { flags, .. } =
        DataLayout::decode_frame(&layout.layout.to_bytes(), chunked_write::DEFAULT_WIDTHS)
            .unwrap()
            .into_layout()
    else {
        panic!("a verbatim plan stores a chunked layout");
    };
    assert_eq!(flags.partial_edge_chunks_stored_unfiltered(), stored_raw);
}

#[rstest]
#[case::chunk(u64::MAX, vec![1], 1)]
#[case::index(u64::MAX - 16, vec![8, 8], 2)]
fn verbatim_placement_rejects_address_overflow(
    #[case] start: u64,
    #[case] sizes: Vec<u64>,
    #[case] elements: u64,
) {
    let meta: Vec<_> = sizes
        .into_iter()
        .map(|compressed_size| ChunkMeta {
            compressed_size,
            filter_mask: 0,
        })
        .collect();
    let error = chunked_write::plan_chunked_data_verbatim(
        chunked_write::DEFAULT_WIDTHS,
        &meta,
        &[elements],
        &[1],
        support::nonzero_usize(8),
        ChunkedLayoutFlags::NONE,
        None,
        RelativeAddress::new(start),
        None,
    )
    .map(|_| ())
    .unwrap_err();
    let (offset, length) = if elements == 1 {
        (u64::MAX, 1)
    } else {
        (u64::MAX - 16, 78)
    };
    assert_eq!(error, FormatError::OffsetOverflow { offset, length });
}
