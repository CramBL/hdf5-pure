use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private::FillPattern;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_filter::__private::{FILTER_DEFLATE, FILTER_SHUFFLE};
use hdf5_pure_format::__private::ChunkedLayoutFlags;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::DecodeFrame as _;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_io::__private::ByteWriter;
use hdf5_pure_io::__private::EmissionError;
use rstest::rstest;

use super::super::ChunkMeta;
use super::super::ChunkOptions;
use super::super::ChunkProvider;
use super::super::FilterKind;
use super::super::PartialEdgeFiltering;
use super::super::StorageAllocation;
use super::support;
use crate::chunked_write;
use crate::error::FormatError;

#[rstest]
#[case::empty(5, 5, 0)]
#[case::gap(5, 7, 2)]
#[case::limit(u64::MAX - 1, u64::MAX, 1)]
fn writer_padding_measures_physical_distances(
    #[case] position: u64,
    #[case] end: u64,
    #[case] expected: u64,
) {
    let writer = PositionedWriter {
        position,
        ..PositionedWriter::default()
    };
    assert_eq!(
        writer.remaining_to(PhysicalAddress::new(end)).unwrap(),
        ByteLength::new(expected)
    );
    assert!(writer.writes.is_empty());
}

#[test]
fn writer_padding_rejects_an_end_before_its_position() {
    let writer = PositionedWriter {
        position: 5,
        ..PositionedWriter::default()
    };
    assert_eq!(
        writer.remaining_to(PhysicalAddress::new(4)).unwrap_err(),
        FormatError::Internal("output padding ends before the writer position".into())
    );
    assert_eq!(writer.position, 5);
    assert!(writer.writes.is_empty());
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::single_chunk(&[64], &[64], None, [16, 28], 17)]
#[case::multiple_chunks(&[128], &[32], None, [17, 17], 17)]
#[case::unlimited_axis(&[128], &[32], Some(&[MaxExtent::unlimited()][..]), [21, 21], 21)]
#[case::partial_edge(&[2, 3], &[2, 2], None, [18, 18], 18)]
fn header_lengths_and_filter_parameters_match_geometry(
    #[case] shape: &[u64],
    #[case] chunk_dims: &[u64],
    #[case] maxshape: Option<&[MaxExtent]>,
    #[case] allocated_lengths: [usize; 2],
    #[case] unallocated_length: usize,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] varied: bool,
    #[values(StorageAllocation::Allocated, StorageAllocation::Unallocated)]
    allocation: StorageAllocation,
) {
    let mut options = ChunkOptions::default();
    if filtered {
        options.set_filter(FilterKind::Shuffle);
        options.set_filter(FilterKind::Deflate(DeflateLevel::Six));
    }
    let ctx = support::basic_chunk_context(chunk_dims, 8);
    let header = chunked_write::measure_chunked_header(
        chunked_write::DEFAULT_WIDTHS,
        &options,
        shape,
        ctx,
        maxshape,
        FillPattern::ZERO,
        allocation,
    )
    .unwrap();
    let count = shape.iter().product::<u64>().to_usize().unwrap() * 8;
    let raw: Vec<_> = (0..count)
        .map(|index| {
            if varied {
                u8::try_from(index % 251).unwrap()
            } else {
                0
            }
        })
        .collect();
    let chunks = chunked_write::compress_chunks(
        chunked_write::DEFAULT_WIDTHS,
        &raw,
        shape,
        ctx,
        &options,
        maxshape,
        FillPattern::ZERO,
        FillTime::IfSet,
        allocation,
    )
    .unwrap();
    let measured =
        chunked_write::measure_chunked_at(&chunks, RelativeAddress::new(0x1234)).unwrap();
    assert_eq!(
        header.layout.encoded_size(),
        match allocation {
            StorageAllocation::Allocated => allocated_lengths[usize::from(filtered)],
            StorageAllocation::Unallocated => unallocated_length,
        }
    );
    assert_eq!(
        header.pipeline_message.as_ref().map(|message| {
            FilterPipeline::decode_frame(message, ())
                .unwrap()
                .into_filters()
                .into_iter()
                .map(|filter| (filter.filter_id, filter.client_data))
                .collect::<Vec<_>>()
        }),
        filtered.then_some(vec![(FILTER_SHUFFLE, vec![8]), (FILTER_DEFLATE, vec![6])])
    );
    assert_eq!(header.layout.encoded_size(), measured.layout.encoded_size());
    assert_eq!(header.pipeline_message, measured.pipeline_message);
}

#[test]
fn measuring_a_chunked_region_agrees_with_assembling_it() {
    /// Dataset shape, chunk shape, and maximum dimensions.
    type Case = (&'static [u64], &'static [u64], Option<&'static [MaxExtent]>);

    // Chunk counts chosen for the kind each selects: one chunk is
    // `SingleChunk`, a fixed shape with many is `FixedArray`, and an
    // unlimited maxshape is `ExtensibleArray`.
    let cases: [Case; 4] = [
        (&[512], &[512], None),
        (&[4096], &[512], None),
        (&[4096], &[64], None),
        (&[4096], &[512], Some(const { &[MaxExtent::unlimited()] })),
    ];

    for (shape, chunk_dims, maxshape) in cases {
        let elems: usize = shape.iter().product::<u64>().to_usize().unwrap();
        let raw = support::f64_to_bytes(&(0..elems).map(|i| i as f64).collect::<Vec<f64>>());
        let ctx = support::basic_chunk_context(chunk_dims, 8);
        let set = chunked_write::compress_chunks(
            chunked_write::DEFAULT_WIDTHS,
            &raw,
            shape,
            ctx,
            &ChunkOptions::default(),
            maxshape,
            FillPattern::ZERO,
            FillTime::IfSet,
            StorageAllocation::Allocated,
        )
        .unwrap();

        for base in [0u64, 0x1000, 0x1234_5678].map(RelativeAddress::new) {
            let measured = chunked_write::measure_chunked_at(&set, base).unwrap();
            let assembled = chunked_write::assemble_chunked_at(&set, base).unwrap();
            assert_eq!(
                measured.data_len,
                assembled.data_bytes.len() as u64,
                "measured and assembled lengths differ for shape {shape:?} in \
                 chunks {chunk_dims:?} at {:#x}",
                base.get()
            );
            assert_eq!(
                measured.layout.to_bytes(),
                assembled.layout_message,
                "measured and assembled layout messages differ for shape \
                 {shape:?} in chunks {chunk_dims:?} at {:#x}",
                base.get()
            );
        }
    }
}

// Seven f64 elements occupy 56 bytes, exposing padding between chunks or before the index.
#[test]
fn chunks_are_stored_back_to_back() {
    let values: Vec<f64> = (0..21).map(f64::from).collect();
    let raw = support::f64_to_bytes(&values);
    let options = ChunkOptions {
        chunk_dims: Some(vec![7]),
        ..Default::default()
    };
    let dims = [7u64];
    let ctx = support::basic_chunk_context(&dims, 8);
    let result = chunked_write::build_chunked_data_at_ext(
        &raw,
        &[21],
        ctx,
        &options,
        RelativeAddress::new(0x1000),
        None,
        FillPattern::ZERO,
    )
    .unwrap();

    // Unfiltered chunks are stored verbatim, so the data region opens with
    // the raw bytes in order.
    assert_eq!(
        &result.data_bytes[..raw.len()],
        &raw[..],
        "the three chunks must concatenate with nothing between them"
    );
    // Check the index signature immediately after the last chunk.
    assert_eq!(
        &result.data_bytes[raw.len()..raw.len() + 4],
        b"FAHD",
        "the chunk index must begin where the last chunk ends"
    );
}

// Compare reserved and assembled lengths across index kinds, with and without filtering.
#[test]
fn chunked_data_len_matches_what_assemble_produces() {
    for &(elements, chunk) in &[
        (1u64, 8u64), // a single chunk: no index
        (21, 7),      // three chunks: a fixed array
        (8_192, 4),   // enough chunks to page the fixed array
    ] {
        let deflate_modes: &[bool] = if cfg!(any(feature = "deflate", feature = "fast-deflate")) {
            &[false, true]
        } else {
            &[false]
        };
        for &deflate in deflate_modes {
            for &unlimited in &[false, true] {
                let values: Vec<f64> = (0..elements).map(|i| i as f64).collect();
                let raw = support::f64_to_bytes(&values);
                let options = if deflate {
                    support::chunked(&[chunk], &[FilterKind::Deflate(DeflateLevel::Six)])
                } else {
                    support::chunked(&[chunk], &[])
                };
                let dims = [chunk];
                let maxshape = unlimited.then_some([MaxExtent::unlimited()]);
                let set = chunked_write::compress_chunks(
                    chunked_write::DEFAULT_WIDTHS,
                    &raw,
                    &[elements],
                    support::basic_chunk_context(&dims, 8),
                    &options,
                    maxshape.as_ref().map(<[MaxExtent; 1]>::as_slice),
                    FillPattern::ZERO,
                    FillTime::IfSet,
                    StorageAllocation::Allocated,
                )
                .unwrap();

                let planned = chunked_write::chunked_data_len(&set).unwrap();
                let assembled =
                    chunked_write::assemble_chunked_at(&set, RelativeAddress::new(0x10_0000))
                        .unwrap();
                assert_eq!(
                    planned,
                    assembled.data_bytes.len() as u64,
                    "planned region must match the assembled one at elements={elements}, \
                     chunk={chunk}, deflate={deflate}, unlimited={unlimited}"
                );
            }
        }
    }
}

#[rstest]
#[case::single_plain_allocated(&[64], &[64], None, false, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0)]
#[case::single_filtered_allocated(&[64], &[64], None, true, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0x1234_5678)]
#[case::single_filtered_unallocated(&[64], &[64], None, true, PartialEdgeFiltering::Skip, StorageAllocation::Unallocated, 0x1234_5678)]
#[case::fixed_plain_allocated(&[256], &[32], None, false, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0x1234_5678)]
#[case::fixed_filtered_allocated(&[256], &[32], None, true, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0)]
#[case::fixed_plain_unallocated(&[256], &[32], None, false, PartialEdgeFiltering::Apply, StorageAllocation::Unallocated, 0)]
#[case::fixed_paged_plain_allocated(&[8_256], &[1], None, false, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0x1234_5678)]
#[case::fixed_paged_filtered_allocated(&[8_256], &[1], None, true, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0)]
#[case::extensible_plain_allocated(&[256], &[32], Some(&[MaxExtent::unlimited()][..]), false, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0)]
#[case::extensible_filtered_allocated(&[256], &[32], Some(&[MaxExtent::unlimited()][..]), true, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0x1234_5678)]
#[case::extensible_filtered_unallocated(&[256], &[32], Some(&[MaxExtent::unlimited()][..]), true, PartialEdgeFiltering::Apply, StorageAllocation::Unallocated, 0)]
#[case::extensible_blocks_plain_allocated(&[2_048], &[8], Some(&[MaxExtent::unlimited()][..]), false, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0x1234_5678)]
#[case::extensible_blocks_filtered_allocated(&[2_048], &[8], Some(&[MaxExtent::unlimited()][..]), true, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0)]
#[case::partial_plain_apply_allocated(&[3, 5], &[2, 3], None, false, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0)]
#[case::partial_filtered_skip_allocated(&[3, 5], &[2, 3], None, true, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0x1234_5678)]
#[case::maximum_grid_plain_skip_allocated(&[3, 5], &[2, 3], Some(&[MaxExtent::fixed(8).unwrap(), MaxExtent::fixed(12).unwrap()][..]), false, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0x1234_5678)]
#[case::maximum_grid_filtered_apply_allocated(&[3, 5], &[2, 3], Some(&[MaxExtent::fixed(8).unwrap(), MaxExtent::fixed(12).unwrap()][..]), true, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0)]
#[case::empty_plain_allocated(&[0], &[8], Some(&[MaxExtent::unlimited()][..]), false, PartialEdgeFiltering::Skip, StorageAllocation::Allocated, 0)]
#[case::empty_filtered_allocated(&[0], &[8], Some(&[MaxExtent::unlimited()][..]), true, PartialEdgeFiltering::Apply, StorageAllocation::Allocated, 0x1234_5678)]
#[case::empty_plain_unallocated(&[0], &[8], Some(&[MaxExtent::unlimited()][..]), false, PartialEdgeFiltering::Skip, StorageAllocation::Unallocated, 0x1234_5678)]
fn direct_emission_uses_retained_chunks_and_matches_assembly(
    #[case] shape: &[u64],
    #[case] chunk_dims: &[u64],
    #[case] maxshape: Option<&[MaxExtent]>,
    #[case] filtered: bool,
    #[case] edges: PartialEdgeFiltering,
    #[case] allocation: StorageAllocation,
    #[case] address: u64,
) {
    let mut options = support::chunked(chunk_dims, &[]);
    if filtered {
        options.set_filter(FilterKind::Shuffle);
        options.set_filter(FilterKind::Fletcher32);
    }
    options.partial_edge_filtering = Some(edges);
    let raw: Vec<_> = (0..shape.iter().product::<u64>())
        .flat_map(u64::to_le_bytes)
        .collect();
    let set = chunked_write::compress_chunks(
        chunked_write::DEFAULT_WIDTHS,
        &raw,
        shape,
        support::basic_chunk_context(chunk_dims, 8),
        &options,
        maxshape,
        FillPattern::ZERO,
        FillTime::IfSet,
        allocation,
    )
    .unwrap();
    let address = RelativeAddress::new(address);
    let measured = chunked_write::measure_chunked_at(&set, address).unwrap();
    let plan = chunked_write::plan_chunked_at(&set, address).unwrap();
    let assembled = chunked_write::assemble_chunked_at(&set, address).unwrap();
    let mut writer = ChunkSlices::default();
    chunked_write::emit_chunked_data(&mut writer, &plan).unwrap();
    assert_eq!(writer.bytes, assembled.data_bytes);
    assert_eq!(measured.data_len, plan.data_len);
    assert_eq!(plan.data_len, writer.position().get());
    assert_eq!(plan.layout.to_bytes(), assembled.layout_message);
    assert_eq!(plan.layout, measured.layout);
    assert_eq!(plan.pipeline_message, assembled.pipeline_message);
    assert_eq!(plan.pipeline_message, measured.pipeline_message);
    let expected: Vec<_> = set
        .chunks()
        .iter()
        .map(|chunk| (chunk.bytes().as_ptr(), chunk.bytes().len()))
        .chain(core::iter::once((plan.index.as_ptr(), plan.index.len())))
        .collect();
    assert_eq!(writer.slices, expected);
}

#[rstest]
#[case::payload(false)]
#[case::index(true)]
fn chunk_planning_rejects_region_address_overflow(#[case] indexed: bool) {
    let chunk_dims = if indexed { &[8][..] } else { &[16][..] };
    let set = chunked_write::compress_chunks(
        chunked_write::DEFAULT_WIDTHS,
        &[0; 16],
        &[16],
        support::basic_chunk_context(chunk_dims, 1),
        &ChunkOptions::default(),
        None,
        FillPattern::ZERO,
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )
    .unwrap();
    let total = chunked_write::chunked_data_len(&set).unwrap();
    let address = RelativeAddress::new(u64::MAX - total + 1);
    let expected = FormatError::OffsetOverflow {
        offset: if indexed {
            address.get() + 16
        } else {
            address.get()
        },
        length: if indexed { total - 16 } else { 16 },
    };
    assert_eq!(
        chunked_write::measure_chunked_at(&set, address)
            .err()
            .unwrap(),
        expected
    );
    assert_eq!(
        chunked_write::plan_chunked_at(&set, address).err().unwrap(),
        expected
    );
    assert_eq!(
        chunked_write::assemble_chunked_at(&set, address)
            .err()
            .unwrap(),
        expected
    );
}

#[rstest]
#[case::first_chunk(0)]
#[case::second_chunk(1)]
#[case::index(2)]
fn chunk_emission_stops_at_the_writer_error(
    #[case] fail_at: usize,
    #[values(false, true)] verbatim: bool,
) {
    let set = chunked_write::compress_chunks(
        chunked_write::DEFAULT_WIDTHS,
        &[0; 16],
        &[16],
        support::basic_chunk_context(&[8], 1),
        &ChunkOptions::default(),
        None,
        FillPattern::ZERO,
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )
    .unwrap();
    let plan = chunked_write::plan_chunked_at(&set, RelativeAddress::new(64)).unwrap();
    let mut writer = FailingChunkWriter {
        accepted: 0,
        fail_at,
    };
    let error = if verbatim {
        let layout = chunked_write::plan_chunked_data_verbatim(
            chunked_write::DEFAULT_WIDTHS,
            &core::array::from_fn::<_, 2, _>(|_| ChunkMeta {
                compressed_size: 8,
                filter_mask: 0,
            }),
            &[16],
            &[8],
            support::nonzero_usize(1),
            ChunkedLayoutFlags::NONE,
            None,
            RelativeAddress::new(64),
            None,
        )
        .unwrap();
        chunked_write::emit_chunked_data_verbatim(&mut writer, &layout.plan, &EightByteChunks)
            .unwrap_err()
    } else {
        chunked_write::emit_chunked_data(&mut writer, &plan).unwrap_err()
    };
    assert_eq!(
        error,
        EmissionError::Writer(ChunkWriterFailure::Write(fail_at))
    );
    assert_eq!(writer.accepted, fail_at);
}

#[derive(Default)]
struct PositionedWriter {
    position: u64,
    writes: Vec<usize>,
}

impl ByteWriter for PositionedWriter {
    type Error = FormatError;

    fn put(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        self.put_zeros(bytes.len())
    }

    fn put_zeros(&mut self, length: usize) -> Result<(), FormatError> {
        let position = self.position().checked_add(length as u64)?;
        self.writes.push(length);
        self.position = position.get();
        Ok(())
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.position)
    }
}

#[derive(Default)]
struct ChunkSlices {
    slices: Vec<(*const u8, usize)>,
    bytes: Vec<u8>,
}

impl ByteWriter for ChunkSlices {
    type Error = FormatError;

    fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.slices.push((bytes.as_ptr(), bytes.len()));
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn put_zeros(&mut self, _: usize) -> Result<(), FormatError> {
        Err(FormatError::Internal("unexpected chunk padding".into()))
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.bytes.len() as u64)
    }
}

struct EightByteChunks;

impl ChunkProvider for EightByteChunks {
    fn chunk_bytes(&self, _: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
        out.extend_from_slice(&[0; 8]);
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
enum ChunkWriterFailure {
    Padding,
    Write(usize),
}

struct FailingChunkWriter {
    accepted: usize,
    fail_at: usize,
}

impl ByteWriter for FailingChunkWriter {
    type Error = ChunkWriterFailure;

    fn put(&mut self, _: &[u8]) -> Result<(), Self::Error> {
        if self.accepted == self.fail_at {
            return Err(ChunkWriterFailure::Write(self.fail_at));
        }
        self.accepted += 1;
        Ok(())
    }

    fn put_zeros(&mut self, _: usize) -> Result<(), Self::Error> {
        Err(ChunkWriterFailure::Padding)
    }

    fn position(&self) -> PhysicalAddress {
        PhysicalAddress::new(0)
    }
}
