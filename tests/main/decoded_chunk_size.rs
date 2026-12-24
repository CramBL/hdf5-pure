use std::io::Cursor;

use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FillTime;
use hdf5_pure::FormatError;
use hdf5_pure::ReadSeekSource;
use hdf5_pure_filter::__private::FILTER_SHUFFLE;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::FillValueMessage;
use rstest::rstest;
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
use test_util_hdf5::reader::ReadBackend;

#[test]
fn a_present_short_chunk_returns_a_size_mismatch() {
    let file = File::from_bytes(chunk_file(Some(&7_i32.to_le_bytes()), 2, false, 0)).unwrap();
    let read = file.dataset("d").unwrap().read::<i32>();
    let Err(Error::Format(FormatError::DataSizeMismatch { expected, actual })) = read else {
        panic!("expected DataSizeMismatch, got {read:?}");
    };
    assert_eq!((expected, actual), (8, 4));
}

#[rstest]
#[case::bytes(Backend::File(ReadBackend::Bytes))]
#[case::cursor(Backend::Cursor)]
#[case::streaming(Backend::File(ReadBackend::Streaming))]
fn malformed_chunks_are_rejected_before_cache_admission(
    #[values(vec![7; 4], vec![7; 12])] stored: Vec<u8>,
    #[case] backend: Backend,
    #[values(Read::Whole, Read::Rows, Read::Region)] read: Read,
    #[values(false, true)] skipped: bool,
) {
    let image = chunk_file(Some(&stored), 2, skipped, 17);
    match backend {
        Backend::Cursor => assert_rejected_before_cache_admission(
            &File::from_source(ReadSeekSource::new(Cursor::new(image)).unwrap()).unwrap(),
            &stored,
            read,
        ),
        Backend::File(backend) => assert_rejected_before_cache_admission(
            &backend.open_image(image).unwrap(),
            &stored,
            read,
        ),
    }
}

fn assert_rejected_before_cache_admission(file: &File, stored: &[u8], read: Read) {
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.chunks().unwrap()[0].storage_size(),
        u64::try_from(stored.len()).unwrap()
    );
    let result = || match read {
        Read::Whole => dataset.read::<i32>(),
        Read::Rows => dataset.read_rows::<i32>(0..1),
        Read::Region => dataset.read_region::<i32>((0..1,)),
    };
    let expected = FormatError::DataSizeMismatch {
        expected: 8,
        actual: stored.len(),
    };
    let error = result().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
    assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 0);
    assert_eq!(dataset.chunk_cache_stats().cached_bytes(), 0);
    let misses = dataset.chunk_cache_stats().misses();
    let error = result().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
    assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 0);
    assert_eq!(dataset.chunk_cache_stats().cached_bytes(), 0);
    assert_eq!(dataset.chunk_cache_stats().hits(), 0);
    assert!(dataset.chunk_cache_stats().misses() > misses);
}

#[rstest]
#[case::complete_chunk(Some(vec![7_i32, 8]), 2, vec![7, 8])]
#[case::truncated_edge(Some(vec![7_i32, 8]), 1, vec![7])]
#[case::missing_final_element(Some(vec![7_i32, 8]), 3, vec![7, 8, 17])]
#[case::absent_chunk(None, 2, vec![17, 17])]
fn complete_edge_chunks_and_absent_chunks_retain_their_values(
    #[case] stored: Option<Vec<i32>>,
    #[case] extent: u64,
    #[case] expected: Vec<i32>,
    #[values(false, true)] skipped: bool,
) {
    let stored = stored.map(|values| {
        values
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    });
    let file = File::from_bytes(chunk_file(stored.as_deref(), extent, skipped, 17)).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let before = dataset.chunk_cache_stats();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read_rows::<i32>(0..extent).unwrap(), expected);
    assert_eq!(dataset.read_region::<i32>((0..extent,)).unwrap(), expected);
    assert_eq!(
        dataset.chunk_cache_stats().cached_chunks(),
        usize::from(stored.is_some())
    );
    assert_eq!(
        dataset.chunk_cache_stats().cached_bytes(),
        if stored.is_some() { 8 } else { 0 }
    );
    if stored.is_some() {
        assert!(dataset.chunk_cache_stats().hits() > before.hits());
    }
}

#[rstest]
#[case::lzf_buffered(
    "h5py/lzf/i64_multichunk.h5",
    863,
    "v",
    16_777_224,
    128,
    1_024,
    300,
    200,
    false
)]
#[case::lzf_streaming(
    "h5py/lzf/i64_multichunk.h5",
    863,
    "v",
    16_777_224,
    128,
    1_024,
    300,
    200,
    true
)]
#[case::deflate_buffered(
    "c/1.8/v1_superblock.h5",
    4_259,
    "chunked",
    16_777_220,
    100,
    400,
    1_000,
    500,
    false
)]
#[case::deflate_streaming(
    "c/1.8/v1_superblock.h5",
    4_259,
    "chunked",
    16_777_220,
    100,
    400,
    1_000,
    500,
    true
)]
fn damaged_datatype_size_field_in_chunked_fixture_is_rejected(
    #[case] fixture: &str,
    #[case] damage_offset: usize,
    #[case] dataset_name: &str,
    #[case] damaged_element_size: u64,
    #[case] chunk_elements: u64,
    #[case] actual_chunk_bytes: usize,
    #[case] total_elements: u64,
    #[case] region_count: u64,
    #[case] streaming: bool,
) {
    let mut bytes = std::fs::read(test_util::data(fixture)).unwrap();
    // Flip bit 0 of byte 3 of the 32-bit little-endian datatype size field (+16,777,216 bytes).
    bytes[damage_offset] ^= 1;
    let file = if streaming {
        File::from_source(ReadSeekSource::new(Cursor::new(bytes)).unwrap()).unwrap()
    } else {
        File::from_bytes(bytes).unwrap()
    };
    let dataset = file.dataset(dataset_name).unwrap();

    #[cfg(target_pointer_width = "64")]
    {
        let _ = total_elements;
        let expected_chunk_bytes = usize::try_from(chunk_elements * damaged_element_size).unwrap();
        for result in [
            dataset.read_raw(),
            dataset.read_raw_region((0..region_count,)),
            dataset.read_raw_rows(0..region_count),
        ] {
            let Err(Error::Format(FormatError::DataSizeMismatch { expected, actual })) = result
            else {
                panic!("expected DataSizeMismatch, got {result:?}");
            };
            assert_eq!(expected, expected_chunk_bytes);
            assert_eq!(actual, actual_chunk_bytes);
        }
    }

    #[cfg(target_pointer_width = "32")]
    {
        let _ = (chunk_elements, actual_chunk_bytes);
        let declared_total_bytes = total_elements * damaged_element_size;
        let whole = dataset.read_raw();
        let Err(Error::Format(FormatError::ValueTooLargeForPlatform { value, target })) = whole
        else {
            panic!("expected ValueTooLargeForPlatform on 32-bit whole read, got {whole:?}");
        };
        assert_eq!(value, declared_total_bytes);
        assert_eq!(target, "the address space");

        let declared_region_bytes = region_count * damaged_element_size;
        let expected_region_target = if declared_region_bytes > u64::from(u32::MAX) {
            "the address space"
        } else {
            "a single allocation"
        };
        for result in [
            dataset.read_raw_region((0..region_count,)),
            dataset.read_raw_rows(0..region_count),
        ] {
            let Err(Error::Format(FormatError::ValueTooLargeForPlatform { value, target })) =
                result
            else {
                panic!("expected ValueTooLargeForPlatform on 32-bit region read, got {result:?}");
            };
            assert_eq!(value, declared_region_bytes);
            assert_eq!(target, expected_region_target);
        }
    }
}

#[derive(Clone, Copy)]
enum Backend {
    Cursor,
    File(ReadBackend),
}

#[derive(Clone, Copy)]
enum Read {
    Region,
    Rows,
    Whole,
}

fn chunk_file(stored: Option<&[u8]>, extent: u64, skipped: bool, fill: i32) -> Vec<u8> {
    let superblock = || {
        Superblock::new(Widths::EIGHT)
            .version(SUPERBLOCK_VERSION)
            .root_header_address(ROOT_HEADER_ADDRESS)
    };
    let mut image = Image::new();
    image.place(0, &superblock().build());
    image.place(usize::try_from(ROOT_HEADER_ADDRESS).unwrap(), &[0; 256]);
    let index = stored.map_or(UNDEFINED_ADDRESS, |stored| {
        let chunk = u64::try_from(image.append(stored)).unwrap();
        u64::try_from(image.append(&btree_v1::node(
            btree_v1::NodeType::CHUNK,
            0,
            &[
                btree_v1::chunk_key(
                    u32::try_from(stored.len()).unwrap(),
                    if skipped { SHUFFLE_FILTER_MASK } else { 0 },
                    &[0, 0],
                ),
                btree_v1::chunk_key(0, 0, &[2, 0]),
            ],
            &[chunk],
            Widths::EIGHT,
        )))
        .unwrap()
    });
    let mut header = Header::new()
        .message(Message::new(
            MessageType::DATATYPE,
            &format::serialize_datatype(&Datatype::i32()).unwrap(),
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
            &data_layout::chunked(index, &[2], 4),
        ));
    if skipped {
        let mut pipeline =
            test_util::filter_pipeline::Pipeline::new(test_util::filter_pipeline::Version::Two);
        pipeline.push(FILTER_SHUFFLE, None, 0, &[4]).unwrap();
        header = header.message(Message::new(
            MessageType::FILTER_PIPELINE,
            &pipeline.build(),
        ));
    }
    if fill != 0 {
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

const ROOT_HEADER_ADDRESS: u64 = 48;
// "Format Signature and Superblock" in format specification, version 4.0,
// defines superblock version 3.
const SUPERBLOCK_VERSION: u8 = 3;
// "Appendix A: Definitions" in format specification, version 4.0, defines an
// undefined address as all bits set.
const UNDEFINED_ADDRESS: u64 = u64::MAX;
// "Version 1 B-trees" in format specification, version 4.0, defines the filter mask
// of a raw data chunk key, with one bit per pipeline entry, starting at bit zero.
const SHUFFLE_FILTER_MASK: u32 = 1;
