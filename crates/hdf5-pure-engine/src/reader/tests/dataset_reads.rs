use core::ops::Bound;

use ::test_util;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::StringPadding;
use hdf5_pure_data::__private::{FillPattern, RawReadSpec};
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use rstest::rstest;

use super::super::*;
use crate::FileBuilder;
use crate::source;
use crate::source::BytesSource;

/// Updates chunk 0's checksum and returns the checksummed header range.
fn refresh_v2_header_checksum(bytes: &mut [u8], header_addr: usize) -> Range<usize> {
    assert_eq!(&bytes[header_addr..header_addr + 4], b"OHDR");
    let flags = bytes[header_addr + 5];
    let mut pos = header_addr + 6;
    if flags & 0x20 != 0 {
        pos += 16;
    }
    if flags & 0x10 != 0 {
        pos += 4;
    }
    let width = 1usize << (flags & 0x03);
    let chunk0 = (0..width).fold(0usize, |acc, i| {
        acc | ((bytes[pos + i] as usize) << (8 * i))
    });
    pos += width;
    let chunk0_end = pos + chunk0;
    test_util::checksum::restamp(
        bytes,
        header_addr,
        chunk0_end + test_util::checksum::CHECKSUM - header_addr,
    );
    header_addr..chunk0_end
}

// Dataset sizes straddle the typed reader's window threshold.
#[test]
fn a_layout_size_disagreeing_with_the_dataspace_is_refused_at_every_dataset_size() {
    for n in [1000usize, 200_000] {
        let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mut b = FileBuilder::new();
        b.create_dataset("t")
            .with_data::<f64>(&data)
            .with_shape(&[n as u64]);
        let mut bytes = b.finish().unwrap();
        // Taken before the edit: an edited header fails its checksum, and the
        // address is needed to recompute it.
        let header_addr = {
            let file = File::from_bytes(bytes.clone()).unwrap();
            file.dataset("t").unwrap().header_address().unwrap() as usize
        };

        // The stored byte size occurs exactly once inside the checksummed header.
        let declared = (n * 8) as u64;
        let needle = declared.to_le_bytes();
        let at: Vec<usize> = bytes
            .windows(8)
            .enumerate()
            .filter(|(_, w)| *w == needle)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            at.len(),
            1,
            "the stored size {declared} was not uniquely locatable in a {n}-element file: {at:?}"
        );
        bytes[at[0]..at[0] + 8].copy_from_slice(&(declared * 2).to_le_bytes());

        let chunk0 = refresh_v2_header_checksum(&mut bytes, header_addr);
        assert!(
            chunk0.contains(&at[0]),
            "the patched size is outside the header chunk whose checksum was refreshed"
        );

        let file = File::from_bytes(bytes).unwrap();
        let ds = file.dataset("t").unwrap();
        for (what, err) in [
            ("read_raw", ds.read_raw().unwrap_err()),
            ("read_raw_rows", ds.read_raw_rows(0..1).unwrap_err()),
            ("read_raw_region", ds.read_raw_region((0..1,)).unwrap_err()),
            (
                "empty read_raw_region",
                ds.read_raw_region((n as u64..n as u64,)).unwrap_err(),
            ),
            (
                "empty read_raw_rows",
                ds.read_raw_rows(n as u64..n as u64).unwrap_err(),
            ),
            ("read::<f64>", ds.read::<f64>().unwrap_err()),
            ("read_rows::<f64>", ds.read_rows::<f64>(0..1).unwrap_err()),
            ("read::<i32>", ds.read::<i32>().unwrap_err()),
        ] {
            let Error::Format(FormatError::LogicalDataSizeMismatch { expected, actual }) = &err
            else {
                panic!("{what} over {n} elements: expected LogicalDataSizeMismatch, got {err:?}");
            };
            assert_eq!(
                *expected,
                (n * 8) as u64,
                "{what} reported the wrong expected size"
            );
            assert_eq!(
                *actual,
                (n * 16) as u64,
                "{what} reported the wrong stored size"
            );
        }
    }
}

#[rstest::rstest]
#[case::unallocated_contiguous(DataLayout::Contiguous { address: None, size: 0 }, None)]
#[case::virtual_layout(DataLayout::Virtual, Some(FormatError::UnsupportedVirtualLayout))]
fn empty_region_reads_preserve_layout_errors(
    #[case] layout: DataLayout,
    #[case] expected: Option<FormatError>,
) {
    let dataspace = Dataspace::simple(vec![0], None).unwrap();
    let datatype = Datatype::u8();
    let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
    let region = ReadRegion::parse(&spec, &[0], &[0]).unwrap();
    let result = read_region_framed(
        &source::zero_base_source(&BytesSource::new(&[])),
        &region,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &ChunkCache::new(),
        CachePass::LRU,
    );
    match expected {
        Some(error) => assert_eq!(result.unwrap_err(), error),
        None => assert_eq!(result.unwrap(), Vec::<u8>::new()),
    }
}

#[test]
fn compact_regions_read_selected_columns() {
    let layout = DataLayout::Compact {
        data: (0..16).collect(),
    };
    let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
    let datatype = Datatype::u8();
    let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
    let region = ReadRegion::parse(&spec, &[1, 2], &[2, 2]).unwrap();
    assert_eq!(
        read_region_framed(
            &source::zero_base_source(&BytesSource::new(&[])),
            &region,
            FormatWidths::from_sizes(8, 8).unwrap(),
            &ChunkCache::new(),
            CachePass::LRU,
        )
        .unwrap(),
        [6, 7, 10, 11]
    );
}

#[rstest]
#[case::two(OffsetWidth::Two, 10)]
#[case::four(OffsetWidth::Four, 12)]
#[case::eight(OffsetWidth::Eight, 16)]
fn embedded_variable_length_reader_uses_the_file_address_width(
    #[case] width: OffsetWidth,
    #[case] descriptor_size: usize,
) {
    let mut builder = FileBuilder::new();
    builder.with_offset_width(width);
    builder
        .create_dataset("values")
        .with_vlen_strings(&["a", "bc"]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    let slots =
        hdf5_pure_format::__private::embedded_vlen_slots(&dataset.datatype().unwrap(), width)
            .unwrap()
            .unwrap();
    let read = dataset
        .read_embedded_vlen_bytes(&slots, ElementCount::new(2), VlenStringReadOptions::new())
        .unwrap();
    assert_eq!(read.raw.len(), 2 * descriptor_size);
    assert_eq!(read.offsets, [0, descriptor_size]);
    assert_eq!(
        read.objects,
        [
            data::VlByteObject::Bytes(b"a".to_vec()),
            data::VlByteObject::Bytes(b"bc".to_vec()),
        ]
    );
}

#[test]
fn embedded_variable_length_reader_rejects_a_plan_for_another_width() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_vlen_strings(&["a"]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    let slots = hdf5_pure_format::__private::embedded_vlen_slots(
        &dataset.datatype().unwrap(),
        OffsetWidth::Two,
    )
    .unwrap()
    .unwrap();
    let error = dataset
        .read_embedded_vlen_bytes(&slots, ElementCount::new(1), VlenStringReadOptions::new())
        .err()
        .unwrap();
    let Error::Format(FormatError::Internal(reason)) = error else {
        panic!("expected Internal, got {error:?}");
    };
    assert_eq!(
        reason,
        "embedded variable-length descriptor width differs from the file's offset width"
    );
}

#[test]
fn a_typed_read_windows_in_whole_chunk_bands() {
    const BUDGET: u64 = TYPED_READ_WINDOW_BYTES;
    let ds1 = |dims: &[u64]| Dataspace::simple(dims.to_vec(), None).unwrap();
    let contiguous = DataLayout::Contiguous {
        address: Some(RelativeAddress::new(0)),
        size: 0,
    };
    let chunked = |band: u32| DataLayout::Chunked {
        flags: ChunkedLayoutFlags::NONE,
        chunk_dimensions: vec![u64::from(band), 8],
        index: ChunkIndexLayout::BTreeV1 {
            address: Some(RelativeAddress::new(0)),
        },
    };
    let elem = NonZeroUsize::new(8).unwrap();

    // Contiguous reads divide the byte budget by row width.
    assert_eq!(
        typed_window_rows(&contiguous, &ds1(&[1 << 20]), elem)
            .unwrap()
            .get(),
        BUDGET / 8
    );

    assert_eq!(
        typed_window_rows(&chunked(512), &ds1(&[1 << 20]), elem)
            .unwrap()
            .get(),
        BUDGET / 8
    );
    let rows = typed_window_rows(&chunked(300), &ds1(&[1 << 20]), elem)
        .unwrap()
        .get();
    assert_eq!(rows % 300, 0, "a window must end on a chunk band");
    assert!(
        rows <= BUDGET / 8 && rows > BUDGET / 8 - 300,
        "a window must be the largest whole number of bands within the \
         budget, not a smaller one: {rows} rows against {} in budget",
        BUDGET / 8
    );

    // One band over budget: the window is that band, since a narrower one
    // would decode it twice.
    assert_eq!(
        typed_window_rows(&chunked(1 << 20), &ds1(&[1 << 21]), elem)
            .unwrap()
            .get(),
        1 << 20
    );

    // Rows wider than the whole budget: one row, which is the least a window
    // can be and still make progress.
    assert_eq!(
        typed_window_rows(&contiguous, &ds1(&[4, 1 << 20]), elem)
            .unwrap()
            .get(),
        1
    );

    // A scalar has one logical row, including with chunked layout metadata.
    let scalar = Dataspace::scalar();
    assert!(typed_window_rows(&chunked(8), &scalar, elem).unwrap().get() >= 1);

    // A zero inner dimension makes a row zero bytes wide, and the dataset
    // has no elements at all: one window covers it, and nothing divides by
    // zero on the way there.
    assert_eq!(
        typed_window_rows(&contiguous, &ds1(&[4, 0]), elem)
            .unwrap()
            .get(),
        u64::MAX
    );
}

// Whole and row-window typed reads use the same width limit.
#[test]
fn a_wide_dataset_is_refused_by_the_typed_readers() {
    let dt = Datatype::FixedPoint(
        FixedPointType::new(16, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap(),
    );
    let mut b = FileBuilder::new();
    b.create_dataset("wide")
        .with_raw_data(dt.clone(), vec![0xFF; 32], 2);
    let file = File::from_bytes(b.finish().unwrap()).unwrap();
    let ds = file.dataset("wide").unwrap();

    assert_eq!(
        ds.datatype().unwrap(),
        dt,
        "the datatype still reads: it is the values that have no answer"
    );
    assert!(matches!(
        ds.read::<u64>(),
        Err(Error::Format(FormatError::NumericElementTooWide {
            size: 16
        }))
    ));
    assert!(matches!(
        ds.read_rows::<u64>(0..1),
        Err(Error::Format(FormatError::NumericElementTooWide {
            size: 16
        }))
    ));
    // Raw reads preserve the full 32-byte payload.
    assert_eq!(ds.read_raw().unwrap().len(), 32);
}

#[test]
fn single_window_row_selection_after_first_row_returns_stored_bytes() {
    const ROW_ELEMENTS: u64 = TYPED_READ_WINDOW_BYTES / (2 * size_of::<u64>() as u64);
    const FILL_VALUE: u64 = 0x0123_4567_89ab_cdef;

    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage(Datatype::u64(), &[5, ROW_ELEMENTS])
        .with_fill_value(FILL_VALUE);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();

    let read = dataset
        .with_reader(|reader| {
            reader.read_selection_decoded::<u64, NumericDecoder<u64>>(RegionRequest::Rows {
                start: Bound::Included(1),
                end: Bound::Excluded(3),
            })
        })
        .unwrap();
    let ElementRead::Stored { bytes, datatype } = read else {
        panic!("expected stored bytes for a single-window row selection");
    };
    assert_eq!(datatype.datatype(), &Datatype::u64());
    assert_eq!(bytes.len(), (2 * ROW_ELEMENTS) as usize * size_of::<u64>());
    let (chunks, remainder) = bytes.as_chunks::<{ size_of::<u64>() }>();
    assert!(remainder.is_empty());
    assert!(
        chunks
            .iter()
            .all(|&chunk| chunk == FILL_VALUE.to_le_bytes())
    );
}

#[test]
fn multi_window_row_selection_decodes_with_exact_capacity() {
    const ROW_ELEMENTS: u64 = TYPED_READ_WINDOW_BYTES / (2 * size_of::<u64>() as u64);
    const FILL_VALUE: u64 = 0x0123_4567_89ab_cdef;

    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage(Datatype::u64(), &[5, ROW_ELEMENTS])
        .with_fill_value(FILL_VALUE);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();

    let read = dataset
        .with_reader(|reader| {
            reader.read_selection_decoded::<u64, NumericDecoder<u64>>(RegionRequest::Rows {
                start: Bound::Included(2),
                end: Bound::Excluded(5),
            })
        })
        .unwrap();
    let expected_values = (3 * ROW_ELEMENTS) as usize;
    let ElementRead::Decoded(values) = read else {
        panic!("expected decoded values for a multi-window row selection");
    };
    assert_eq!(values.len(), expected_values);
    assert_eq!(values.capacity(), expected_values);
    assert!(values.iter().all(|&value| value == FILL_VALUE));
}

#[test]
fn multi_window_row_selection_with_different_decoded_width_returns_stored_bytes() {
    let element_size = VariableLengthDescriptor::serialized_size(OffsetWidth::Eight) as u64;
    let row_elements = TYPED_READ_WINDOW_BYTES / (2 * element_size);
    let datatype = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));

    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage(datatype.clone(), &[5, row_elements]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();

    let read = dataset
        .with_reader(|reader| {
            reader.read_selection_decoded::<u64, NumericDecoder<u64>>(RegionRequest::Rows {
                start: Bound::Included(1),
                end: Bound::Excluded(4),
            })
        })
        .unwrap();
    let ElementRead::Stored {
        bytes,
        datatype: stored_datatype,
    } = read
    else {
        panic!("expected stored bytes when decoded width differs from stored element size");
    };
    assert_eq!(stored_datatype.datatype(), &datatype);
    assert_eq!(bytes.len(), (3 * row_elements * element_size) as usize);
    assert!(bytes.iter().all(|&byte| byte == 0));
}
