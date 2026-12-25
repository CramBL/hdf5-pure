use std::io::Cursor;

use hdf5_pure::Datatype;
use hdf5_pure::DatatypeByteOrder;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FillTime;
use hdf5_pure::FixedPointType;
use hdf5_pure::FormatError;
use hdf5_pure::Hyperslab;
use hdf5_pure::ReadSeekSource;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FillValueMessage;
use rstest::rstest;
use test_util::allocation;
use test_util::btree::v1 as btree_v1;
use test_util::data_layout;
use test_util::dataspace;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2::Header;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

#[rstest]
#[case::lzf_buffered(
    "h5py/lzf/i64_multichunk.h5",
    863,
    "v",
    128 * 16_777_224,
    1_024,
    200,
    true,
    OpenMode::Buffered
)]
#[case::lzf_source(
    "h5py/lzf/i64_multichunk.h5",
    863,
    "v",
    128 * 16_777_224,
    1_024,
    200,
    true,
    OpenMode::StreamingSource
)]
#[case::lzf_file(
    "h5py/lzf/i64_multichunk.h5",
    863,
    "v",
    128 * 16_777_224,
    1_024,
    200,
    true,
    OpenMode::StreamingFile
)]
#[case::deflate_buffered(
    "c/1.8/v1_superblock.h5",
    4_259,
    "chunked",
    100 * 16_777_220,
    400,
    500,
    false,
    OpenMode::Buffered
)]
#[case::deflate_source(
    "c/1.8/v1_superblock.h5",
    4_259,
    "chunked",
    100 * 16_777_220,
    400,
    500,
    false,
    OpenMode::StreamingSource
)]
#[case::deflate_file(
    "c/1.8/v1_superblock.h5",
    4_259,
    "chunked",
    100 * 16_777_220,
    400,
    500,
    false,
    OpenMode::StreamingFile
)]
fn damaged_datatype_size_on_filtered_chunked_fixtures_fails_before_output_allocation(
    #[case] fixture: &str,
    #[case] damage_offset: usize,
    #[case] dataset_name: &str,
    #[case] expected_chunk_bytes: usize,
    #[case] actual_chunk_bytes: usize,
    #[case] region_count: u64,
    #[case] is_i64: bool,
    #[case] mode: OpenMode,
    #[values(
        ChunkedReadKind::Whole,
        ChunkedReadKind::Region,
        ChunkedReadKind::StridedRegion,
        ChunkedReadKind::Rows,
        ChunkedReadKind::Typed
    )]
    read_kind: ChunkedReadKind,
) {
    assert_allocator_active("damaged_filtered_fixture_control");
    let mut bytes = std::fs::read(test_util::data(fixture)).unwrap();
    // Flip bit 0 of byte 3 of the 32-bit little-endian datatype size field (+16,777,216 bytes).
    bytes[damage_offset] ^= 1;
    let directory = tempfile::tempdir().unwrap();
    let file = open_bytes(bytes, mode, &directory);
    let dataset = file.dataset(dataset_name).unwrap();

    let (result, measured) =
        allocation::measure("damaged_filtered_chunked_read", || match read_kind {
            ChunkedReadKind::Whole => dataset.read_raw().map(|_| ()),
            ChunkedReadKind::Region => dataset.read_raw_region((0..region_count,)).map(|_| ()),
            ChunkedReadKind::StridedRegion => dataset
                .read_raw_region(Hyperslab::new((0..region_count,)).with_stride(&[2]))
                .map(|_| ()),
            ChunkedReadKind::Rows => dataset.read_raw_rows(0..region_count).map(|_| ()),
            ChunkedReadKind::Typed if is_i64 => dataset.read::<i64>().map(|_| ()),
            ChunkedReadKind::Typed => dataset.read::<i32>().map(|_| ()),
        });

    let Err(Error::Format(FormatError::DataSizeMismatch { expected, actual })) = result else {
        panic!("expected DataSizeMismatch, got {result:?}");
    };
    assert_eq!(expected, expected_chunk_bytes);
    assert_eq!(actual, actual_chunk_bytes);
    assert!(
        measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{measured}"
    );
    assert!(measured.bytes < MAX_FAILURE_ALLOCATION_BYTES, "{measured}");

    drop(dataset);
    drop(file);
}

#[rstest]
#[case::dense_buffered(true, OpenMode::Buffered)]
#[case::dense_source(true, OpenMode::StreamingSource)]
#[case::sparse_buffered(false, OpenMode::Buffered)]
#[case::sparse_source(false, OpenMode::StreamingSource)]
fn damaged_datatype_size_on_unfiltered_dense_and_sparse_chunked_fails_before_output_allocation(
    #[case] dense: bool,
    #[case] mode: OpenMode,
    #[values(
        ChunkedReadKind::Whole,
        ChunkedReadKind::Region,
        ChunkedReadKind::StridedRegion,
        ChunkedReadKind::Rows,
        ChunkedReadKind::Typed
    )]
    read_kind: ChunkedReadKind,
) {
    assert_allocator_active("damaged_unfiltered_chunked_control");
    let element_size = 16_777_220u32;
    let chunk_offsets: &[u64] = if dense { &[0, 100, 200] } else { &[0] };
    let bytes = build_unfiltered_chunked_image(element_size, 300, 100, chunk_offsets, Some(17));
    let directory = tempfile::tempdir().unwrap();
    let file = open_bytes(bytes, mode, &directory);
    let dataset = file.dataset("d").unwrap();

    let (result, measured) =
        allocation::measure("damaged_unfiltered_chunked_read", || match read_kind {
            ChunkedReadKind::Whole => dataset.read_raw().map(|_| ()),
            ChunkedReadKind::Region => dataset.read_raw_region((0..200,)).map(|_| ()),
            ChunkedReadKind::StridedRegion => dataset
                .read_raw_region(Hyperslab::new((0..200,)).with_stride(&[2]))
                .map(|_| ()),
            ChunkedReadKind::Rows => dataset.read_raw_rows(0..200).map(|_| ()),
            ChunkedReadKind::Typed => dataset.read::<i32>().map(|_| ()),
        });

    let Err(Error::Format(FormatError::DataSizeMismatch { expected, actual })) = result else {
        panic!("expected DataSizeMismatch, got {result:?}");
    };
    assert_eq!(expected, 100 * usize::try_from(element_size).unwrap());
    assert_eq!(actual, 400);
    assert!(
        measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{measured}"
    );
    assert!(measured.bytes < MAX_FAILURE_ALLOCATION_BYTES, "{measured}");

    drop(dataset);
    drop(file);
}

#[rstest]
#[case::buffered(OpenMode::Buffered)]
#[case::source(OpenMode::StreamingSource)]
fn damaged_oversized_contiguous_and_compact_reads_fail_before_output_allocation(
    #[case] mode: OpenMode,
) {
    assert_allocator_active("damaged_contiguous_compact_control");
    let element_size = 16_777_220u32;
    let directory = tempfile::tempdir().unwrap();

    let compact = build_dataset_image(element_size, 4, &data_layout::compact(&[0u8; 16]));
    let file = open_bytes(compact, mode, &directory);
    let dataset = file.dataset("d").unwrap();
    let ((compact_whole, compact_region), measured) =
        allocation::measure("damaged_compact_read", || {
            (dataset.read_raw(), dataset.read_raw_region((0..2,)))
        });
    for call in [compact_whole, compact_region] {
        let Err(Error::Format(FormatError::LogicalDataSizeMismatch { expected, actual })) = call
        else {
            panic!("expected LogicalDataSizeMismatch, got {call:?}");
        };
        assert_eq!(expected, 4 * u64::from(element_size));
        assert_eq!(actual, 16);
    }
    assert!(
        measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{measured}"
    );
    assert!(measured.bytes < MAX_FAILURE_ALLOCATION_BYTES, "{measured}");
    drop(dataset);
    drop(file);

    let mismatched_contiguous =
        build_dataset_image(element_size, 1_000, &data_layout::contiguous(256, 4_000));
    let file = open_bytes(mismatched_contiguous, mode, &directory);
    let dataset = file.dataset("d").unwrap();
    let (result, measured) = allocation::measure("damaged_contiguous_mismatch", || {
        (dataset.read_raw(), dataset.read_raw_region((0..500,)))
    });
    for call in [result.0, result.1] {
        let Err(Error::Format(FormatError::LogicalDataSizeMismatch { expected, actual })) = call
        else {
            panic!("expected LogicalDataSizeMismatch, got {call:?}");
        };
        assert_eq!(expected, 1_000 * u64::from(element_size));
        assert_eq!(actual, 4_000);
    }
    assert!(
        measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{measured}"
    );
    drop(dataset);
    drop(file);

    let eof_contiguous = build_dataset_image(
        element_size,
        1_000,
        &data_layout::contiguous(256, 1_000 * u64::from(element_size)),
    );
    let available = eof_contiguous.len() as u64;
    let file = open_bytes(eof_contiguous, mode, &directory);
    let dataset = file.dataset("d").unwrap();
    let (whole_result, whole_measured) =
        allocation::measure("damaged_contiguous_eof_whole", || dataset.read_raw());
    let Err(Error::Format(FormatError::UnexpectedSourceEof {
        expected,
        available: seen,
    })) = whole_result
    else {
        panic!("expected UnexpectedSourceEof, got {whole_result:?}");
    };
    assert_eq!(expected, 256 + 1_000 * u64::from(element_size));
    assert_eq!(seen, available);
    assert!(
        whole_measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{whole_measured}"
    );

    let (region_result, region_measured) =
        allocation::measure("damaged_contiguous_eof_region", || {
            dataset.read_raw_region((0..500,))
        });
    let Err(Error::Format(FormatError::UnexpectedSourceEof {
        expected,
        available: seen,
    })) = region_result
    else {
        panic!("expected UnexpectedSourceEof, got {region_result:?}");
    };
    assert_eq!(expected, 256 + 500 * u64::from(element_size));
    assert_eq!(seen, available);
    assert!(
        region_measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{region_measured}"
    );
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::contiguous_unallocated(UnallocatableLayout::ContiguousUnallocated)]
#[case::chunked_unallocated(UnallocatableLayout::ChunkedUnallocated)]
#[case::chunked_empty_btree(UnallocatableLayout::ChunkedEmptyBTree)]
#[case::chunked_single_valid_chunk(UnallocatableLayout::ChunkedSingleValidChunk)]
fn unallocatable_unbacked_and_sparse_datasets_return_allocation_failed(
    #[case] kind: UnallocatableLayout,
    #[values(OpenMode::Buffered, OpenMode::StreamingSource)] mode: OpenMode,
) {
    assert_allocator_active("huge_unbacked_control");
    let total_elements = isize::MAX as u64 + 1;
    let region_elements = 1u64 << 58;
    let bytes = match kind {
        UnallocatableLayout::ContiguousUnallocated => build_dataset_image(
            1,
            total_elements,
            &data_layout::contiguous(UNDEFINED_ADDRESS, 0),
        ),
        UnallocatableLayout::ChunkedUnallocated => build_dataset_image(
            1,
            total_elements,
            &data_layout::chunked(UNDEFINED_ADDRESS, &[1_024], 1),
        ),
        UnallocatableLayout::ChunkedEmptyBTree => {
            build_unfiltered_chunked_image(1, total_elements, 1_024, &[], None)
        }
        UnallocatableLayout::ChunkedSingleValidChunk => {
            build_unfiltered_chunked_image(1, total_elements, 1_024, &[0], None)
        }
    };
    let directory = tempfile::tempdir().unwrap();
    let file = open_bytes(bytes, mode, &directory);
    let dataset = file.dataset("d").unwrap();

    let (whole_result, whole_measured) =
        allocation::measure("huge_unbacked_whole", || dataset.read_raw());
    let Err(Error::Format(FormatError::AllocationFailed { values, .. })) = whole_result else {
        panic!("expected AllocationFailed, got {whole_result:?}");
    };
    assert_eq!(values, usize::try_from(total_elements).unwrap());
    assert!(
        whole_measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{whole_measured}"
    );

    let (region_result, region_measured) = allocation::measure("huge_unbacked_region", || {
        dataset.read_raw_region((0..region_elements,))
    });
    let Err(Error::Format(FormatError::AllocationFailed { values, .. })) = region_result else {
        panic!("expected AllocationFailed, got {region_result:?}");
    };
    assert_eq!(values, usize::try_from(region_elements).unwrap());
    assert!(
        region_measured.peak_bytes < MAX_FAILURE_ALLOCATION_BYTES,
        "{region_measured}"
    );

    drop(dataset);
    drop(file);
}

fn build_dataset_image(element_size: u32, extent: u64, layout: &[u8]) -> Vec<u8> {
    let superblock = || {
        Superblock::new(Widths::EIGHT)
            .version(SUPERBLOCK_VERSION)
            .root_header_address(ROOT_HEADER_ADDRESS)
    };
    let mut image = Image::new();
    image.place(0, &superblock().build());
    image.place(usize::try_from(ROOT_HEADER_ADDRESS).unwrap(), &[0; 256]);
    let datatype = make_fixed_point_datatype(element_size);
    let header = Header::new()
        .message(Message::new(
            MessageType::DATATYPE,
            &format::serialize_datatype(&datatype).unwrap(),
        ))
        .message(Message::new(
            MessageType::DATASPACE,
            &dataspace::v2(
                1,
                dataspace::Flags::NONE,
                dataspace::Kind::SIMPLE,
                &[extent],
                None,
            ),
        ))
        .message(Message::new(MessageType::DATA_LAYOUT, layout));
    let dataset = u64::try_from(image.append(&header.build())).unwrap();
    image.place(
        usize::try_from(ROOT_HEADER_ADDRESS).unwrap(),
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset).build(Widths::EIGHT),
            ))
            .build(),
    );
    let eof = u64::try_from(image.as_bytes().len()).unwrap();
    image.place(0, &superblock().eof_address(eof).build());
    image.build()
}

fn build_unfiltered_chunked_image(
    element_size: u32,
    extent: u64,
    chunk_dim: u64,
    chunk_offsets: &[u64],
    fill: Option<i32>,
) -> Vec<u8> {
    let superblock = || {
        Superblock::new(Widths::EIGHT)
            .version(SUPERBLOCK_VERSION)
            .root_header_address(ROOT_HEADER_ADDRESS)
    };
    let mut image = Image::new();
    image.place(0, &superblock().build());
    image.place(usize::try_from(ROOT_HEADER_ADDRESS).unwrap(), &[0; 256]);

    let mut keys = Vec::with_capacity(chunk_offsets.len() + 1);
    let mut children = Vec::with_capacity(chunk_offsets.len());
    let stored_element_size = if element_size == 1 { 1 } else { 4 };
    let stored_chunk = vec![7u8; usize::try_from(chunk_dim).unwrap() * stored_element_size];
    for &offset in chunk_offsets {
        let addr = u64::try_from(image.append(&stored_chunk)).unwrap();
        keys.push(btree_v1::chunk_key(
            u32::try_from(stored_chunk.len()).unwrap(),
            0,
            &[offset, 0],
        ));
        children.push(addr);
    }
    let trailing = chunk_offsets.last().map_or(0, |&last| last + chunk_dim);
    keys.push(btree_v1::chunk_key(0, 0, &[trailing, 0]));
    let index_addr = u64::try_from(image.append(&btree_v1::node(
        btree_v1::NodeType::CHUNK,
        0,
        &keys,
        &children,
        Widths::EIGHT,
    )))
    .unwrap();

    let datatype = make_fixed_point_datatype(element_size);
    let mut header = Header::new()
        .message(Message::new(
            MessageType::DATATYPE,
            &format::serialize_datatype(&datatype).unwrap(),
        ))
        .message(Message::new(
            MessageType::DATASPACE,
            &dataspace::v2(
                1,
                dataspace::Flags::NONE,
                dataspace::Kind::SIMPLE,
                &[extent],
                None,
            ),
        ))
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::chunked(
                index_addr,
                &[u32::try_from(chunk_dim).unwrap()],
                if element_size == 1 { 1 } else { 4 },
            ),
        ));
    if let Some(fill) = fill {
        header = header.message(Message::new(
            MessageType::FILL_VALUE,
            &FillValueMessage::new(FillTime::IfSet, Some(fill.to_le_bytes().to_vec()))
                .serialize()
                .unwrap(),
        ));
    }
    let dataset = u64::try_from(image.append(&header.build())).unwrap();
    image.place(
        usize::try_from(ROOT_HEADER_ADDRESS).unwrap(),
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset).build(Widths::EIGHT),
            ))
            .build(),
    );
    let eof = u64::try_from(image.as_bytes().len()).unwrap();
    image.place(0, &superblock().eof_address(eof).build());
    image.build()
}

fn make_fixed_point_datatype(element_size: u32) -> Datatype {
    let precision = if element_size == 1 { 8 } else { 32 };
    Datatype::FixedPoint(
        FixedPointType::new(
            element_size,
            DatatypeByteOrder::LittleEndian,
            element_size != 1,
            0,
            precision,
        )
        .unwrap(),
    )
}

#[derive(Clone, Copy)]
enum OpenMode {
    Buffered,
    StreamingFile,
    StreamingSource,
}

#[derive(Clone, Copy)]
enum ChunkedReadKind {
    Region,
    Rows,
    StridedRegion,
    Typed,
    Whole,
}

#[derive(Clone, Copy)]
enum UnallocatableLayout {
    ChunkedEmptyBTree,
    ChunkedSingleValidChunk,
    ChunkedUnallocated,
    ContiguousUnallocated,
}

fn open_bytes(bytes: Vec<u8>, mode: OpenMode, directory: &tempfile::TempDir) -> File {
    match mode {
        OpenMode::Buffered => File::from_bytes(bytes).unwrap(),
        OpenMode::StreamingSource => {
            File::from_source(ReadSeekSource::new(Cursor::new(bytes)).unwrap()).unwrap()
        }
        OpenMode::StreamingFile => {
            let path = directory.path().join("damaged.h5");
            std::fs::write(&path, &bytes).unwrap();
            File::open(&path).unwrap()
        }
    }
}

fn assert_allocator_active(label: &str) {
    let (probe, positive) = allocation::measure(label, || core::hint::black_box(vec![0u8; 4_096]));
    assert!(positive.blocks > 0, "{positive}");
    assert!(positive.bytes >= 4_096, "{positive}");
    assert!(positive.peak_bytes >= 4_096, "{positive}");
    drop(probe);
}

const MAX_FAILURE_ALLOCATION_BYTES: u64 = 4 * 1024 * 1024;
const UNDEFINED_ADDRESS: u64 = u64::MAX;
const ROOT_HEADER_ADDRESS: u64 = 48;
const SUPERBLOCK_VERSION: u8 = 3;
