use alloc::string::ToString as _;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use hdf5_pure_core::__private::{
    FileRange, FileRegion, MetadataBytesExt as _, PipelineFilterMask, ReadAt,
};
use hdf5_pure_core::{
    BaseAddress, FilterId, FormatError, LengthWidth, MetadataBytes, OffsetWidth, PhysicalAddress,
    RelativeAddress,
};
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_filter::__private::FILTER_FLETCHER32;
use hdf5_pure_filter::__private::{FILTER_DEFLATE, FILTER_LZF, FILTER_SHUFFLE};
use hdf5_pure_format::__private::{
    AccessMode, FilterDescription, FilterPipeline, FormatWidths, FractalHeapBlock,
    FractalHeapBlockFilters, FractalHeapBlockLayout, FractalHeapFiltering, FractalHeapHeader,
    FractalHeapHeaderFrame, FractalHeapIdKind, FractalHeapIdLayout, FractalHeapIdView, Narrow as _,
};
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::{
    FractalHeapHugeObjectId, FractalHeapHugeObjectLayout, HugeIndirectKeyEncoding,
};
use rstest::rstest;
use test_util::checksum;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use test_util::conformance::FrameSpec;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame};
use test_util::fractal_heap;
use test_util::image::Image;
use test_util::widths::Widths;
use test_util_io::{CountingReadAt, NonResidentBytes, ObservedReadAt, OriginReadAt};

use super::decode;
use super::*;
use crate::address::{AddressMap, ImageBounds, ImageFormat};
use crate::filter_test_data as test_data;
use crate::view::{PhysicalBytes, PhysicalView, StoredBytes, StoredView};

#[derive(Clone, Copy)]
enum ReadBackend {
    Buffered,
    Streaming,
}

fn stored_view<R: ReadAt<PhysicalAddress>>(reader: R, addresses: AddressMap) -> StoredView<R> {
    PhysicalView::with_format(reader, ImageFormat::new(FORMAT_WIDTHS, addresses)).stored()
}

fn zero_base_source<R: ReadAt<PhysicalAddress>>(reader: R) -> StoredView<R> {
    stored_view(reader, AddressMap::from_effective_base(BaseAddress::ZERO))
}

fn zero_base_bytes(bytes: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(bytes, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

// "The Data Storage - Filter Pipeline Message", format specification version 4.0, defines
// pipeline version 2.
const PIPELINE_VERSION_TWO: u8 = 2;
const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

#[rstest]
#[case::plain(0, 0)]
#[case::userblock(512, 512)]
#[case::relocated(512, 1024)]
#[case::relocated_back(512, 0)]
fn source_header_reads_use_the_effective_physical_base(
    #[case] encoded_base: u64,
    #[case] effective_base: u64,
    #[values(0, 3)] root_rows: u16,
    #[values(0, 2)] huge_objects: u64,
    #[values(false, true)] resident: bool,
    #[values(0, 37)] origin: u64,
) {
    let mut header = FractalHeapHeader::parse_at(
        &fractal_heap::Header::new(256).build(Widths::EIGHT),
        0,
        FORMAT_WIDTHS,
    )
    .unwrap();
    header.current_rows_in_root_indirect_block = root_rows;
    header.huge_objects_count = huge_objects;
    header.huge_objects_size = huge_objects * 1024;
    let bytes = header
        .serialize(OffsetWidth::Eight, LengthWidth::Eight)
        .unwrap();
    let header_address = 13;
    let mut image = vec![0xFF; usize::try_from(effective_base + header_address).unwrap()];
    image.extend_from_slice(&bytes);
    let source = ObservedReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&image).with_owned_metadata(),
        Ok(PhysicalAddress::new(origin)),
    ));
    let addresses = ImageBounds::reconcile(
        BaseAddress::new(encoded_base),
        encoded_base + header_address + bytes.len() as u64,
        effective_base,
    )
    .unwrap()
    .address_map();
    let stored = stored_view(&source, addresses);
    let resident_bytes = PhysicalBytes::new(&image, addresses).stored().unwrap();
    let source_view = if resident {
        HeapSource::resident(resident_bytes)
    } else {
        HeapSource::new(&stored)
    };
    let (actual, range) = read_header_and_range_from_source(
        &source_view,
        RelativeAddress::new(header_address),
        FORMAT_WIDTHS,
    )
    .unwrap();
    assert_eq!(actual, header);
    assert_eq!(range.length(), bytes.len().to_u64());
    assert_eq!(
        range.start().get(),
        effective_base + header_address + if resident { 0 } else { origin }
    );
    if resident {
        assert_eq!(source.into_reads(), vec![]);
        return;
    }
    assert_eq!(
        source.into_reads(),
        vec![
            (
                effective_base + header_address,
                FractalHeapHeaderFrame::PREFIX_LEN
            ),
            (effective_base + header_address, bytes.len())
        ]
    );
}

#[test]
fn a_source_short_read_remains_a_source_error() {
    let bytes = fractal_heap::Header::new(256).build(Widths::EIGHT);
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    ChecksummedFrame::new(&bytes).check_truncated_prefixes(
        |prefix| {
            let source = NonResidentBytes::new(prefix);
            let stored = stored_view(&source, addresses);
            read_header_and_range_from_source(
                &HeapSource::new(&stored),
                RelativeAddress::ZERO,
                FORMAT_WIDTHS,
            )
        },
        |available, err| {
            let expected = if available < FractalHeapHeaderFrame::PREFIX_LEN {
                FractalHeapHeaderFrame::PREFIX_LEN
            } else {
                bytes.len()
            };
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected: expected.to_u64(),
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
}

#[rstest]
fn source_header_reads_reject_invalid_framing(
    #[values(ChecksumUpdate::Preserve, ChecksumUpdate::Restamp)] update: ChecksumUpdate,
) {
    let bytes = fractal_heap::Header::new(256).build(Widths::EIGHT);
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let frame = ChecksummedFrame::new(&bytes);
    let read = |image: &[u8]| {
        let source = NonResidentBytes::new(image);
        let stored = stored_view(&source, addresses);
        read_header_and_range_from_source(
            &HeapSource::new(&stored),
            RelativeAddress::ZERO,
            FORMAT_WIDTHS,
        )
    };
    frame.check_bad_signature(0, b"XXXX", update, |mutated| {
        assert_eq!(
            read(mutated).unwrap_err(),
            FormatError::InvalidFractalHeapSignature
        );
    });
    frame.check_bad_versions(4, [1, 2], update, |version, mutated| {
        assert_eq!(
            read(mutated).unwrap_err(),
            FormatError::InvalidFractalHeapVersion(version)
        );
    });
    frame.check_bad_checksum(|mutated, corrupted| {
        assert_eq!(
            read(mutated).unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    });
}

#[test]
fn tiny_objects_do_not_require_a_representable_physical_origin() {
    let header = FractalHeapHeader::parse_at(
        &fractal_heap::Header::new(256).build(Widths::EIGHT),
        0,
        FORMAT_WIDTHS,
    )
    .unwrap();
    let source = OriginReadAt::new(
        NonResidentBytes::new(&[]).with_owned_metadata(),
        Ok(PhysicalAddress::new(u64::MAX)),
    );
    let stored = stored_view(
        &source,
        AddressMap::from_effective_base(BaseAddress::new(512)),
    );
    let id = FractalHeapIdLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight);
    assert_eq!(
        HeapObjectReader::new(
            HeapSource::new(&stored),
            header,
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(
            id.parse(&[TINY_ID_FIRST_BYTE | 2, b'a', b'b', b'c', 0, 0, 0])
                .unwrap()
        )
        .unwrap(),
        b"abc",
    );
}

#[test]
fn a_missing_managed_block_precedes_physical_origin_overflow() {
    let header = FractalHeapHeader::parse_at(
        &fractal_heap::Header::new(u64::MAX).build(Widths::EIGHT),
        0,
        FORMAT_WIDTHS,
    )
    .unwrap();
    let source = CountingReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&[]).with_owned_metadata(),
        Ok(PhysicalAddress::new(u64::MAX)),
    ));
    let stored = stored_view(
        &source,
        AddressMap::from_effective_base(BaseAddress::new(512)),
    );
    assert_eq!(
        HeapObjectReader::new(
            HeapSource::new(&stored),
            header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(parse_id(&header, &[0, 15, 0, 3, 0, 0, 0]))
        .unwrap_err(),
        FormatError::MissingFractalHeapBlock {
            heap_offset: 15,
            object_length: 3
        },
    );
    assert_eq!(source.read_count(), 0);
}

#[rstest]
#[case::zero_base(0, 0)]
#[case::userblock(512, 512)]
#[case::forward_relocated(0, 512)]
#[case::backward_relocated(512, 0)]
fn checksummed_object_reads_follow_the_access_mode(
    #[case] encoded_base: u64,
    #[case] base: u64,
    #[values(AccessMode::ReadOnly, AccessMode::ReadWrite)] mode: AccessMode,
    #[values(0, 37)] origin: u64,
    #[values(false, true)] resident: bool,
) {
    let mut image = fractal_heap::heap_with_one_object(b"abc", Widths::EIGHT);
    let mut header = FractalHeapHeader::parse_at(&image, 0, FORMAT_WIDTHS).unwrap();
    header.flags = hdf5_pure_format::__private::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED;
    let at = header.root_block_address.get() as usize;
    image.resize(at + 128, 0);
    image[at + 19..at + 22].copy_from_slice(b"abc");
    checksum::restamp_embedded(&mut image[at..at + 128], 15);
    let mut relocated = vec![0; base.to_usize().unwrap()];
    relocated.extend_from_slice(&image);
    let source = ObservedReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&relocated).with_owned_metadata(),
        Ok(PhysicalAddress::new(origin)),
    ));
    let id = [0, 19, 0, 3, 0, 0, 0];
    let addresses = ImageBounds::reconcile(
        BaseAddress::new(encoded_base),
        encoded_base + image.len().to_u64(),
        base,
    )
    .unwrap()
    .address_map();
    let stored = stored_view(&source, addresses);
    let bytes = PhysicalBytes::new(&relocated, addresses).stored().unwrap();
    let source_view = if resident {
        HeapSource::resident(bytes)
    } else {
        HeapSource::new(&stored)
    };
    let mut reader = HeapObjectReader::new(
        source_view,
        header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    );
    assert_eq!(reader.read(parse_id(&header, &id)).unwrap(), b"abc");
    assert_eq!(reader.read(parse_id(&header, &id)).unwrap(), b"abc");
    let at = base + at.to_u64();
    assert_eq!(
        source.into_reads(),
        if resident {
            vec![]
        } else if mode == AccessMode::ReadWrite {
            vec![(at, 128)]
        } else {
            vec![(at, 19), (at + 19, 3), (at, 19), (at + 19, 3)]
        }
    );
}

#[test]
fn short_source_reads_and_short_supplied_object_prefixes_are_distinct() {
    let image = fractal_heap::heap_with_one_object(b"abc", Widths::EIGHT);
    let header = FractalHeapHeader::parse_at(&image, 0, FORMAT_WIDTHS).unwrap();
    let blocks = FractalHeapBlockLayout::new(
        &header,
        OffsetWidth::Eight,
        LengthWidth::Eight,
        RelativeAddress::ZERO,
    )
    .unwrap();
    let FractalHeapBlock::Direct(block) = blocks.root().unwrap().unwrap() else {
        panic!("expected direct root")
    };
    let reference = block
        .at(AddressMap::from_effective_base(BaseAddress::ZERO)
            .to_physical(block.address())
            .unwrap())
        .unwrap();
    let range = reference.object_prefix_range().unwrap();
    let supplied = FileRange::new(range.start(), range.length() - 1).unwrap();
    let bytes = &image[range.start().get() as usize..supplied.end().get() as usize];
    assert_eq!(
        reference
            .parse_object(FileRegion::new(supplied, bytes).unwrap(), 15, 3)
            .unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: range.start().get(),
            required_length: range.length(),
            provided_start: supplied.start().get(),
            provided_length: supplied.length()
        }
    );
    let source = NonResidentBytes::new(&image[..supplied.end().get() as usize]);
    let id = [0, 15, 0, 3, 0, 0, 0];
    let stored = zero_base_source(&source);
    assert_eq!(
        HeapObjectReader::new(
            HeapSource::new(&stored),
            header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS
        )
        .read(parse_id(&header, &id))
        .unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: range.end().get(),
            available: supplied.end().get()
        }
    );
}

#[rstest]
#[case::tiny(vec![TINY_ID_FIRST_BYTE | 2, b'a', b'b', b'c', 0, 0, 0, 0], false, b"abc")]
#[case::eighteen_byte_tiny([vec![TINY_ID_FIRST_BYTE | 2, b'a', b'b', b'c'], vec![0; 14]].concat(), false, b"abc")]
#[case::filtered_tiny(vec![TINY_ID_FIRST_BYTE | 2, b'a', b'b', b'c', 0, 0, 0, 0], true, b"abc")]
#[case::inline_huge(vec![HUGE_ID_FIRST_BYTE, 0x20, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], false, b"abc")]
#[case::issue_485([vec![0x20, 0x03, 0xAA, 0xBB, 0xCC, 0xDD], vec![0; 12]].concat(), false, &[0x03])]
fn a_parsed_inline_id_resolves_its_object(
    #[case] bytes: Vec<u8>,
    #[case] filtered: bool,
    #[case] expected: &[u8],
    #[values(false, true)] streaming: bool,
) {
    let mut header = FractalHeapHeader::parse_at(
        &fractal_heap::Header::new(256).build(Widths::EIGHT),
        0,
        FORMAT_WIDTHS,
    )
    .unwrap();
    header.heap_id_length = u16::try_from(bytes.len()).unwrap();
    header.btree_huge_objects_address = RelativeAddress::new(0x800);
    if filtered {
        header.filtering = FractalHeapFiltering::Filtered {
            root_direct_block_size: 91,
            root_filter_mask: 0,
            pipeline: FilterPipeline::new(
                PIPELINE_VERSION_TWO,
                vec![FilterDescription {
                    filter_id: FILTER_DEFLATE,
                    name: None,
                    flags: 0,
                    client_data: vec![6],
                }],
            )
            .unwrap(),
        };
    }
    let id = parse_id(&header, &bytes);
    let mut image = vec![0; 64];
    image[0x20..0x23].copy_from_slice(b"abc");
    let source = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let stored = stored_view(&source, addresses);
    let resident = PhysicalBytes::new(&image, addresses).stored().unwrap();
    let object = if streaming {
        HeapObjectReader::new(
            HeapSource::new(&stored),
            header,
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(id)
    } else {
        HeapObjectReader::new(
            HeapSource::resident(resident),
            header,
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(id)
    }
    .unwrap();
    assert_eq!(object, expected);
    if matches!(id.kind(), FractalHeapIdKind::Tiny { .. }) {
        assert_eq!(source.read_count(), 0);
    }
}

#[test]
fn read_managed_object_from_direct_block() {
    let file_data = fractal_heap::heap_with_one_object(b"Hello, World!", Widths::EIGHT);
    let hdr = FractalHeapHeader::parse_at(&file_data, 0, FORMAT_WIDTHS).unwrap();

    // `fractal_heap::heap_with_one_object` places the payload right after the 15-byte direct-block
    // header (signature 4, version 1, heap address 8, block offset 2).
    let dblock_header_size = 5 + 8 + (hdr.max_heap_size as usize).div_ceil(8); // 15
    let offset: u64 = dblock_header_size as u64;
    let length: u64 = 13;
    let payload = offset | (length << hdr.max_heap_size);
    let mut id = vec![0u8; 7];
    id[0] = 0x00;
    for i in 0..6 {
        id[1 + i] = ((payload >> (i * 8)) & 0xFF) as u8;
    }

    let obj = HeapObjectReader::new(
        HeapSource::resident(zero_base_bytes(&file_data)),
        hdr.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .read(parse_id(&hdr, &id))
    .unwrap();
    assert_eq!(&obj, b"Hello, World!");
}

#[rstest]
#[case::missing_root(false)]
#[case::missing_child(true)]
fn a_managed_object_without_a_block_reports_its_heap_coordinates(
    #[case] indirect: bool,
    #[values(false, true)] streaming: bool,
) {
    let mut heap = FilteredHeap::new(
        true,
        FilterPipeline::new(PIPELINE_VERSION_TWO, Vec::new()).unwrap(),
        |_block| {},
    );
    if !indirect {
        heap.header.root_block_address = RelativeAddress::undefined(OffsetWidth::Eight);
        heap.header.current_rows_in_root_indirect_block = 0;
    }
    let source = NonResidentBytes::new(&heap.image);
    let stored = zero_base_source(&source);
    let source = if streaming {
        HeapSource::new(&stored)
    } else {
        HeapSource::resident(zero_base_bytes(&heap.image))
    };
    let id = [0, 15, 0, 3, 0, 0, 0];
    let error = HeapObjectReader::new(
        source,
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .read(parse_id(&heap.header, &id))
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::MissingFractalHeapBlock {
            heap_offset: 15,
            object_length: 3
        }
    );
    assert_eq!(
        error.to_string(),
        "no allocated fractal heap block contains object at heap offset 15 with length 3"
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::direct_root(false)]
#[case::indirect_root(true)]
fn filtered_managed_objects_are_read_from_their_decoded_block(
    #[case] indirect: bool,
    #[values(0, 512)] base: u64,
    #[values(0, 37)] origin: u64,
    #[values(AccessMode::ReadOnly, AccessMode::ReadWrite)] mode: AccessMode,
    #[values(
        test_data::deflate_pipeline(),
        test_data::filter_pipeline(vec![
            test_data::shuffle(1),
            test_data::deflate_pipeline().filters()[0].clone(),
        ])
    )]
    pipeline: FilterPipeline,
) {
    let heap = FilteredHeap::new(indirect, pipeline, |_block| {});
    let mut relocated = vec![0; base.to_usize().unwrap()];
    relocated.extend_from_slice(&heap.image);
    let source = ObservedReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&relocated).with_owned_metadata(),
        Ok(PhysicalAddress::new(origin)),
    ));
    let id = heap.object_id();
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let stored = stored_view(&source, addresses);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    );
    assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"abc");
    assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"abc");
    let block = (base + FILTERED_BLOCK_AT, heap.encoded_len);
    let root = (base + FILTERED_ROOT_AT, heap.indirect_len);
    // The reader reuses the decoded block on the second read and reads only the root indirect
    // block again.
    assert_eq!(
        source.into_reads(),
        if indirect {
            vec![root, block, root]
        } else {
            vec![block]
        }
    );
    assert_eq!(
        HeapObjectReader::new(
            HeapSource::resident(PhysicalBytes::new(&relocated, addresses).stored().unwrap()),
            heap.header.clone(),
            RelativeAddress::ZERO,
            mode,
            FORMAT_WIDTHS,
        )
        .read(parse_id(&heap.header, &id))
        .unwrap(),
        b"abc"
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::read_only(AccessMode::ReadOnly, false)]
#[case::read_write(AccessMode::ReadWrite, true)]
fn a_decoded_block_checksum_is_validated_for_read_write_access(
    #[case] mode: AccessMode,
    #[case] validated: bool,
) {
    let mut corrupted = None;
    let heap = FilteredHeap::new(true, test_data::deflate_pipeline(), |block| {
        corrupted = Some(checksum::corrupt_embedded(
            block,
            fractal_heap::DIRECT_BLOCK_CHECKSUM_AT,
            |bytes| *bytes.last_mut().unwrap() ^= 1,
        ));
    });
    let corrupted = corrupted.unwrap();
    let id = heap.object_id();
    let result = heap.reader(mode).read(parse_id(&heap.header, &id));
    if validated {
        assert_eq!(
            result.unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    } else {
        assert_eq!(result.unwrap(), b"abc");
    }
}

#[rstest]
#[case::unknown_filter(
    FilterDescription {
        filter_id: test_data::FILTER_BZIP2,
        name: None,
        flags: 0,
        client_data: vec![],
    },
    test_data::FILTER_BZIP2
)]
#[case::wide_shuffle(test_data::shuffle(4), FILTER_SHUFFLE)]
fn a_filtered_block_without_a_decoder_is_rejected(
    #[case] filter: FilterDescription,
    #[case] unsupported: u16,
) {
    let mut heap = FilteredHeap::new(false, test_data::filter_pipeline(vec![]), |_block| {});
    let FractalHeapFiltering::Filtered { pipeline, .. } = &mut heap.header.filtering else {
        panic!("the fixture heap is filtered");
    };
    *pipeline = test_data::filter_pipeline(vec![filter]);
    let id = heap.object_id();
    assert_eq!(
        heap.reader(AccessMode::ReadOnly)
            .read(parse_id(&heap.header, &id))
            .unwrap_err(),
        FormatError::UnsupportedFilter {
            id: FilterId::try_from(unsupported).unwrap(),
            name: None,
        }
    );
}

#[test]
fn a_block_that_skips_a_wide_shuffle_is_read() {
    let mut heap = FilteredHeap::new(false, test_data::filter_pipeline(vec![]), |_block| {});
    let FractalHeapFiltering::Filtered {
        pipeline,
        root_filter_mask,
        ..
    } = &mut heap.header.filtering
    else {
        panic!("the fixture heap is filtered");
    };
    *pipeline = test_data::filter_pipeline(vec![test_data::shuffle(4)]);
    *root_filter_mask = 1;
    let id = heap.object_id();
    assert_eq!(
        heap.reader(AccessMode::ReadOnly)
            .read(parse_id(&heap.header, &id))
            .unwrap(),
        b"abc"
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn a_filtered_block_that_decodes_to_another_size_is_rejected() {
    let mut heap = FilteredHeap::new(false, test_data::deflate_pipeline(), |_block| {});
    let decoded = vec![0; 127];
    let encoded = test_data::encode_block(&decoded, &test_data::deflate_pipeline());
    let at = usize::try_from(FILTERED_BLOCK_AT).unwrap();
    heap.image[at..at + encoded.len()].copy_from_slice(&encoded);
    let FractalHeapFiltering::Filtered {
        root_direct_block_size,
        ..
    } = &mut heap.header.filtering
    else {
        panic!("the fixture heap is filtered");
    };
    *root_direct_block_size = u64::try_from(encoded.len()).unwrap();
    let id = heap.object_id();
    assert_eq!(
        heap.reader(AccessMode::ReadOnly)
            .read(parse_id(&heap.header, &id))
            .unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 128,
            actual: 127
        }
    );
}

/// A heap whose one checksummed direct block holds `abc` and is encoded through a pipeline:
/// the root block, or the second child of a root indirect block.
struct FilteredHeap {
    header: FractalHeapHeader,
    image: Vec<u8>,
    block_offset: u64,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    encoded_len: usize,
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    indirect_len: usize,
}

impl FilteredHeap {
    /// Encodes the block through `pipeline`, after applying `damage` to its decoded bytes.
    fn new(indirect: bool, pipeline: FilterPipeline, damage: impl FnOnce(&mut [u8])) -> Self {
        let block_offset = if indirect { FILTERED_BLOCK_SIZE } else { 0 };
        let mut block = fractal_heap::DIRECT_BLOCK_SIGNATURE.to_vec();
        block.push(fractal_heap::BLOCK_VERSION);
        block.extend_from_slice(&0u64.to_le_bytes());
        block.extend_from_slice(&u16::try_from(block_offset).unwrap().to_le_bytes());
        block.extend_from_slice(&[0; 4]);
        block.extend_from_slice(b"abc");
        block.resize(usize::try_from(FILTERED_BLOCK_SIZE).unwrap(), 0);
        checksum::restamp_embedded(&mut block, fractal_heap::DIRECT_BLOCK_CHECKSUM_AT);
        damage(&mut block);
        let encoded = test_data::encode_block(&block, &pipeline);
        let encoded_len = encoded.len();
        let mut image = vec![0; 0x400];
        let at = usize::try_from(FILTERED_BLOCK_AT).unwrap();
        image[at..at + encoded_len].copy_from_slice(&encoded);
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        let mut indirect_len = 0;
        if indirect {
            let mut root = fractal_heap::INDIRECT_BLOCK_SIGNATURE.to_vec();
            root.push(fractal_heap::BLOCK_VERSION);
            root.extend_from_slice(&0u64.to_le_bytes());
            root.extend_from_slice(&0u16.to_le_bytes());
            for column in 0..4 {
                let (address, size) = if column == 1 {
                    (FILTERED_BLOCK_AT, u64::try_from(encoded_len).unwrap())
                } else {
                    (u64::MAX, 0)
                };
                root.extend_from_slice(&address.to_le_bytes());
                root.extend_from_slice(&size.to_le_bytes());
                root.extend_from_slice(&0u32.to_le_bytes());
            }
            checksum::append(&mut root);
            let root_len = root.len();
            #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
            {
                indirect_len = root_len;
            }
            let at = usize::try_from(FILTERED_ROOT_AT).unwrap();
            image[at..at + root_len].copy_from_slice(&root);
        }
        let header = FractalHeapHeader {
            flags: hdf5_pure_format::__private::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED,
            root_block_address: RelativeAddress::new(if indirect {
                FILTERED_ROOT_AT
            } else {
                FILTERED_BLOCK_AT
            }),
            current_rows_in_root_indirect_block: u16::from(indirect),
            filtering: FractalHeapFiltering::Filtered {
                root_direct_block_size: if indirect {
                    0
                } else {
                    u64::try_from(encoded_len).unwrap()
                },
                root_filter_mask: 0,
                pipeline,
            },
            ..FractalHeapHeader::parse_at(
                &fractal_heap::Header::new(0).build(Widths::EIGHT),
                0,
                FORMAT_WIDTHS,
            )
            .unwrap()
        };
        Self {
            header,
            image,
            block_offset,
            #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
            encoded_len,
            #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
            indirect_len,
        }
    }

    fn object_id(&self) -> Vec<u8> {
        let mut id = vec![0];
        let object_at =
            self.block_offset + u64::try_from(fractal_heap::DIRECT_BLOCK_DATA_AT).unwrap();
        id.extend_from_slice(&u16::try_from(object_at).unwrap().to_le_bytes());
        id.extend_from_slice(&[3, 0, 0, 0]);
        id
    }

    fn reader(&self, mode: AccessMode) -> HeapObjectReader<'_> {
        HeapObjectReader::new(
            HeapSource::resident(zero_base_bytes(&self.image)),
            self.header.clone(),
            RelativeAddress::ZERO,
            mode,
            FORMAT_WIDTHS,
        )
    }
}

#[rstest]
#[case::deflate(test_data::deflate_pipeline(), 0)]
#[case::checksum_then_deflate(test_data::filter_pipeline(vec![huge_fletcher(), test_data::deflate_pipeline().filters()[0].clone()]), 0)]
#[case::deflate_then_checksum(test_data::filter_pipeline(vec![test_data::deflate_pipeline().filters()[0].clone(), huge_fletcher()]), 0)]
#[case::skipped_unknown(test_data::filter_pipeline(vec![huge_unknown(), test_data::deflate_pipeline().filters()[0].clone()]), 1)]
#[case::skipped_wide_shuffle(test_data::filter_pipeline(vec![test_data::shuffle(4), test_data::deflate_pipeline().filters()[0].clone()]), 1)]
#[case::all_skipped(test_data::filter_pipeline(vec![huge_unknown(), test_data::shuffle(4)]), 3)]
#[case::empty(test_data::filter_pipeline(vec![]), 0)]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn filtered_huge_objects_read_exact_decoded_bytes(
    #[case] pipeline: FilterPipeline,
    #[case] mask: u32,
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(0, 512)] base: u64,
) {
    let heap = HugeHeap::new(direct, Some(HugeFilters::new(pipeline, mask)), base);
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED).unwrap(),
        heap.decoded
    );
    let layout = FractalHeapHugeObjectLayout::new(
        &heap.header,
        FORMAT_WIDTHS,
        BaseAddress::new(base),
        HugeIndirectKeyEncoding::Libhdf5,
    )
    .unwrap();
    let reference = match layout.parse_id(&heap.id).unwrap() {
        FractalHeapHugeObjectId::Direct(reference) => reference,
        FractalHeapHugeObjectId::Indirect(lookup) => {
            let tracker = layout.parse_tracker(heap.region()).unwrap();
            let record = tracker.parse_record(&heap.record).unwrap();
            layout.resolve(&lookup, &record).unwrap()
        }
    };
    let filters = reference.filters().unwrap();
    let bytes = decode::decode_heap_payload(
        reference.parse(heap.region()).unwrap(),
        filters.pipeline,
        filters.mask,
        reference.decoded_size(),
    )
    .unwrap();
    assert_eq!(
        layout
            .associate_decoded(&reference, &bytes)
            .unwrap()
            .bytes(),
        heap.decoded
    );
}

#[rstest]
fn unfiltered_huge_objects_keep_both_id_representations(
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(0, 512)] base: u64,
) {
    let heap = HugeHeap::new(direct, None, base);
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED).unwrap(),
        heap.decoded
    );
}

#[rstest]
#[case::unknown(huge_unknown(), test_data::FILTER_BZIP2)]
#[case::wide_shuffle(test_data::shuffle(4), FILTER_SHUFFLE)]
fn filtered_huge_objects_reject_unsupported_active_filters(
    #[case] filter: FilterDescription,
    #[case] expected: u16,
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::filter_pipeline(vec![]), 0)),
        0,
    );
    let FractalHeapFiltering::Filtered { pipeline, .. } = &mut heap.header.filtering else {
        panic!("expected filtered heap")
    };
    *pipeline = test_data::filter_pipeline(vec![filter]);
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED)
            .unwrap_err(),
        FormatError::UnsupportedFilter {
            id: FilterId::try_from(expected).unwrap(),
            name: None,
        }
    );
}

#[rstest]
#[case::short(-1)]
#[case::shorter(-2)]
#[case::much_shorter(-300)]
#[case::long(1)]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn filtered_huge_objects_reject_incorrect_decoded_sizes(
    #[case] delta: i64,
    #[values(false, true)] checksum_before_deflate: bool,
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let pipeline = if checksum_before_deflate {
        test_data::filter_pipeline(vec![
            huge_fletcher(),
            test_data::deflate_pipeline().filters()[0].clone(),
        ])
    } else {
        test_data::deflate_pipeline()
    };
    let mut heap = HugeHeap::new(direct, Some(HugeFilters::new(pipeline, 0)), 0);
    let expected = heap
        .decoded
        .len()
        .to_u64()
        .checked_add_signed(delta)
        .unwrap();
    heap.set_sizes(heap.encoded_size, expected);
    let error = if delta < 0 {
        let output_limit = expected
            + if checksum_before_deflate {
                size_of::<u32>().to_u64()
            } else {
                0
            };
        FormatError::DecodedSizeLimitExceeded {
            expected_decoded_size: expected,
            filter_id: FILTER_DEFLATE,
            output_limit,
            minimum_output_size: output_limit + 1,
        }
    } else {
        FormatError::DecodedSizeMismatch {
            expected,
            actual: heap.decoded.len().to_u64(),
        }
    };
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED)
            .unwrap_err(),
        error
    );
}

#[rstest]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn filtered_huge_objects_reject_malformed_compressed_input(
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::deflate_pipeline(), 0)),
        0,
    );
    heap.image[HUGE_PAYLOAD_AT as usize..].fill(b'x');
    let error = heap
        .read(backend, HugeObjectReadLimits::UNLIMITED)
        .unwrap_err();
    let FormatError::FilterError(message) = error else {
        panic!("expected FilterError, got {error:?}")
    };
    assert!(
        test_data::DEFLATE_HEADER_ERRORS.contains(&message.as_str()),
        "{message}"
    );
}

#[rstest]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn huge_source_truncation_differs_from_a_missing_parser_region(
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::deflate_pipeline(), 0)),
        0,
    );
    let start = HUGE_PAYLOAD_AT.to_usize().unwrap();
    let end = start + heap.encoded_size.to_usize().unwrap();
    let layout = FractalHeapHugeObjectLayout::new(
        &heap.header,
        FORMAT_WIDTHS,
        BaseAddress::ZERO,
        HugeIndirectKeyEncoding::Libhdf5,
    )
    .unwrap();
    let frame = FrameSpec::subframe(&heap.image, start..end);
    frame.check_truncated_prefixes(
        |prefix| heap.read_from(prefix, backend, HugeObjectReadLimits::UNLIMITED),
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedSourceEof {
                    expected: HUGE_PAYLOAD_AT + heap.encoded_size,
                    available: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
    frame.check_truncated_prefixes(
        |prefix| {
            let region = HugeHeap::region_of(prefix);
            let reference = match layout.parse_id(&heap.id).unwrap() {
                FractalHeapHugeObjectId::Direct(reference) => reference,
                FractalHeapHugeObjectId::Indirect(lookup) => {
                    let tracker = layout.parse_tracker(region).unwrap();
                    layout
                        .resolve(&lookup, &tracker.parse_record(&heap.record).unwrap())
                        .unwrap()
                }
            };
            reference.parse(region)
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::InsufficientRegion {
                    required_start: HUGE_PAYLOAD_AT,
                    required_length: heap.encoded_size,
                    provided_start: 0,
                    provided_length: available.to_u64(),
                },
                "prefix length {available}"
            );
        },
    );
}

#[rstest]
#[case::encoded_budget(Some(false), None, None)]
#[case::decoded_budget(Some(true), None, None)]
#[case::encoded_host_max(None, Some(isize::MAX as u64), None)]
#[case::decoded_host_max(None, None, Some(isize::MAX as u64))]
#[case::encoded_host_overflow(None, Some(isize::MAX as u64 + 1), None)]
#[case::decoded_host_overflow(None, None, Some(isize::MAX as u64 + 1))]
fn huge_object_budgets_apply_before_payload_reads(
    #[case] budget: Option<bool>,
    #[case] encoded_size: Option<u64>,
    #[case] decoded_size: Option<u64>,
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::filter_pipeline(vec![]), 0)),
        0,
    );
    let FractalHeapFiltering::Filtered { pipeline, .. } = &mut heap.header.filtering else {
        panic!("expected filtered heap")
    };
    *pipeline = test_data::filter_pipeline(vec![huge_unknown()]);
    let encoded = encoded_size.unwrap_or(heap.encoded_size);
    let decoded = decoded_size.unwrap_or(heap.decoded.len().to_u64());
    heap.set_sizes(encoded, decoded);
    heap.header.huge_objects_size = decoded;
    let limits = match budget {
        Some(false) => HugeObjectReadLimits {
            encoded_bytes: 0,
            ..HugeObjectReadLimits::UNLIMITED
        },
        Some(true) => HugeObjectReadLimits {
            decoded_bytes: 0,
            ..HugeObjectReadLimits::UNLIMITED
        },
        None => HugeObjectReadLimits::UNLIMITED,
    };
    let source = HugeExtentSource {
        bytes: &heap.image,
        reads: RefCell::new(Vec::new()),
    };
    let stored = zero_base_source(&source);
    let input = if matches!(backend, ReadBackend::Streaming) {
        HeapSource::new(&stored)
    } else {
        HeapSource::resident(zero_base_bytes(&heap.image))
    };
    let result = HeapObjectReader::with_huge_limits(
        input,
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
        limits,
    )
    .read(parse_id(&heap.header, &heap.id));
    let expected = if let Some(decoded_budget) = budget {
        FormatError::ResourceLimit {
            limit: 0,
            required: if decoded_budget { decoded } else { encoded },
        }
    } else if encoded > isize::MAX as u64 || decoded > isize::MAX as u64 {
        FormatError::ValueTooLargeForPlatform {
            value: if encoded > isize::MAX as u64 {
                encoded
            } else {
                decoded
            },
            target: "isize",
        }
    } else if matches!(backend, ReadBackend::Streaming) {
        FormatError::Source("test payload range requested".into())
    } else if encoded_size.is_some() {
        FormatError::UnexpectedSourceEof {
            expected: HUGE_PAYLOAD_AT + encoded,
            available: heap.image.len().to_u64(),
        }
    } else {
        FormatError::UnsupportedFilter {
            id: FilterId::try_from(test_data::FILTER_BZIP2).unwrap(),
            name: None,
        }
    };
    assert_eq!(result.unwrap_err(), expected);
    let payload_read = source
        .reads
        .borrow()
        .iter()
        .any(|&(address, _)| address == HUGE_PAYLOAD_AT);
    assert_eq!(
        payload_read,
        matches!(backend, ReadBackend::Streaming)
            && budget.is_none()
            && isize::try_from(encoded).is_ok()
            && isize::try_from(decoded).is_ok()
    );
}

struct HugeExtentSource<'a> {
    bytes: &'a [u8],
    reads: RefCell<Vec<(u64, usize)>>,
}

impl ReadAt<PhysicalAddress> for HugeExtentSource<'_> {
    fn len(&self) -> u64 {
        u64::MAX
    }

    fn read_into(&self, address: PhysicalAddress, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.reads.borrow_mut().push((address.get(), bytes.len()));
        if address.get() == HUGE_PAYLOAD_AT {
            return Err(FormatError::Source("test payload range requested".into()));
        }
        self.bytes.read_into(address, bytes)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.reads.borrow_mut().push((address.get(), length));
        if address.get() == HUGE_PAYLOAD_AT {
            return Err(FormatError::Source("test payload range requested".into()));
        }
        self.bytes.read_metadata_bytes(address, length)
    }
}

#[rstest]
#[case::records(HugeObjectReadLimits { index_records: 0, ..HugeObjectReadLimits::UNLIMITED }, 1)]
#[case::nodes(HugeObjectReadLimits { index_nodes: 0, ..HugeObjectReadLimits::UNLIMITED }, 1)]
#[case::metadata(HugeObjectReadLimits { metadata_bytes: 0, ..HugeObjectReadLimits::UNLIMITED }, 38)]
fn huge_index_budgets_stop_traversal(
    #[case] limits: HugeObjectReadLimits,
    #[case] required: u64,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = HugeHeap::new(false, None, 0);
    assert_eq!(
        heap.read(backend, limits).unwrap_err(),
        FormatError::ResourceLimit { limit: 0, required }
    );
}

#[rstest]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn huge_index_is_cached_and_payload_reads_use_encoded_extents(#[values(0, 512)] base: u64) {
    let heap = HugeHeap::new(
        false,
        Some(HugeFilters::new(test_data::deflate_pipeline(), 0)),
        base,
    );
    let source = ObservedReadAt::new(NonResidentBytes::new(&heap.image).with_owned_metadata());
    let stored = stored_view(
        &source,
        AddressMap::from_effective_base(BaseAddress::new(base)),
    );
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &heap.id)).unwrap(),
        heap.decoded
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &heap.id)).unwrap(),
        heap.decoded
    );
    assert_eq!(source.reads_at(base + HUGE_TRACKER_AT), 1);
    assert_eq!(source.reads_at(base + HUGE_NODE_AT), 1);
    let reads = source.into_reads();
    assert_eq!(
        reads
            .iter()
            .filter(|&&(address, _)| address == base + HUGE_PAYLOAD_AT)
            .copied()
            .collect::<Vec<_>>(),
        vec![(base + HUGE_PAYLOAD_AT, heap.encoded_size as usize); 2]
    );
    let metadata_bytes = reads
        .iter()
        .filter(|&&(address, _)| address != base + HUGE_PAYLOAD_AT)
        .map(|&(_, length)| length)
        .sum::<usize>();
    assert!((1..=128).contains(&metadata_bytes), "{reads:?}");
}

#[rstest]
#[case::missing(2, false, FormatError::HugeObjectNotFound(2))]
#[case::duplicate(1, true, FormatError::InvalidFractalHeapGeometry)]
fn huge_index_rejects_missing_and_duplicate_keys(
    #[case] key: u8,
    #[case] duplicate: bool,
    #[case] expected: FormatError,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(false, None, 0);
    heap.id[1] = key;
    if duplicate {
        heap.write_tracker(&[heap.record.clone(), heap.record.clone()]);
    }
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED)
            .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::wrong_type(hdf5_pure_format::__private::BTREE_V2_FILTERED_HUGE_OBJECT, 36)]
#[case::short(hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT, 16)]
#[case::long(hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT, 25)]
fn huge_index_checks_type_and_exact_record_size(
    #[case] tree_type: u8,
    #[case] size: u16,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(false, None, 0);
    let header =
        test_util::btree::v2::Header::new(tree_type, size, HUGE_NODE_AT, 1).build(Widths::EIGHT);
    heap.image[HUGE_TRACKER_AT as usize..HUGE_TRACKER_AT as usize + header.len()]
        .copy_from_slice(&header);
    assert_eq!(
        heap.read(backend, HugeObjectReadLimits::UNLIMITED)
            .unwrap_err(),
        FormatError::UnexpectedHugeObjectBTree {
            tree_type,
            record_size: usize::from(size),
            required: 24
        }
    );
}

#[rstest]
fn huge_index_metadata_checksums_remain_required(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = HugeHeap::new(false, None, 0);
    let node_start = HUGE_NODE_AT.to_usize().unwrap();
    let node_end = node_start + HUGE_NODE_PREFIX_LEN + heap.record.len() + checksum::CHECKSUM;
    ChecksummedFrame::subframe(&heap.image, node_start..node_end).check_bad_checksum(
        |mutated, corrupted| {
            assert_eq!(
                heap.read_from(mutated, backend, HugeObjectReadLimits::UNLIMITED)
                    .unwrap_err(),
                FormatError::ChecksumMismatch {
                    expected: corrupted.stored,
                    computed: corrupted.computed,
                }
            );
        },
    );
}

#[rstest]
#[case::unfiltered_resident(false, false)]
#[case::unfiltered_source(false, true)]
#[case::filtered_resident(true, false)]
#[case::filtered_source(true, true)]
fn huge_index_caches_belong_to_the_bound_sources(#[case] filtered: bool, #[case] streaming: bool) {
    let filters = || filtered.then(|| HugeFilters::new(test_data::filter_pipeline(vec![]), 0));
    let first = HugeHeap::new(false, filters(), 0);
    let mut second = HugeHeap::new(false, filters(), 0);
    let payload_at = second.image.len().to_u64();
    second.decoded.fill(b'z');
    second.image.extend_from_slice(&second.decoded);
    second.record[..8].copy_from_slice(&payload_at.to_le_bytes());
    second.write_tracker(&[second.record.clone()]);
    let first_source =
        ObservedReadAt::new(NonResidentBytes::new(&first.image).with_owned_metadata());
    let second_source =
        ObservedReadAt::new(NonResidentBytes::new(&second.image).with_owned_metadata());
    let first_stored = zero_base_source(&first_source);
    let second_stored = zero_base_source(&second_source);
    let input = |resident, stored| {
        if streaming {
            HeapSource::new(stored)
        } else {
            HeapSource::resident(resident)
        }
    };
    let mut first_reader = HeapObjectReader::new(
        input(zero_base_bytes(&first.image), &first_stored),
        first.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    );
    let mut second_reader = HeapObjectReader::new(
        input(zero_base_bytes(&second.image), &second_stored),
        second.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    );
    let first_id = parse_id(&first.header, &first.id);
    let second_id = parse_id(&second.header, &second.id);
    assert_eq!(first_reader.read(first_id).unwrap(), first.decoded);
    assert_eq!(second_reader.read(second_id).unwrap(), second.decoded);
    assert_eq!(first_reader.read(first_id).unwrap(), first.decoded);
    assert_eq!(second_reader.read(second_id).unwrap(), second.decoded);
    assert_eq!(
        first_source.reads_at(HUGE_TRACKER_AT),
        usize::from(streaming)
    );
    assert_eq!(
        second_source.reads_at(HUGE_TRACKER_AT),
        usize::from(streaming)
    );
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn resident_huge_lookups_reuse_the_index_allocation() {
    use test_util::allocation;

    const LOOKUPS: u64 = 8;
    let heap = HugeHeap::new(false, None, 0);
    let id = parse_id(&heap.header, &heap.id);
    let open = || {
        HeapObjectReader::new(
            HeapSource::resident(zero_base_bytes(&heap.image)),
            heap.header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
    };
    let mut reader = open();
    assert_eq!(reader.read(id).unwrap(), heap.decoded);
    let ((), cached) = allocation::measure("resident_cached_huge_lookups", || {
        for _ in 0..LOOKUPS {
            assert_eq!(reader.read(id).unwrap(), heap.decoded);
        }
    });
    let ((), fresh) = allocation::measure("resident_fresh_huge_lookups", || {
        for _ in 0..LOOKUPS {
            assert_eq!(open().read(id).unwrap(), heap.decoded);
        }
    });
    let payload = heap.decoded.len() as u64 * LOOKUPS;
    let budget = payload + 256;
    assert!((payload..=budget).contains(&cached.bytes), "{cached}");
    assert!(fresh.bytes > budget, "{fresh}");
}

#[rstest]
#[case::read(HugeObjectReadLimits::UNLIMITED, false)]
#[case::cycle(HugeObjectReadLimits::UNLIMITED, true)]
#[case::node_budget(HugeObjectReadLimits { index_nodes: 1, ..HugeObjectReadLimits::UNLIMITED }, false)]
fn huge_index_traversal_validates_internal_nodes(
    #[case] limits: HugeObjectReadLimits,
    #[case] cycle: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    use hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT;
    let mut heap = HugeHeap::new(false, None, 0);
    let record = |key: u64| {
        let mut bytes = heap.record.clone();
        bytes[16..24].copy_from_slice(&key.to_le_bytes());
        bytes
    };
    let header = test_util::btree::v2::Header::new(BTREE_V2_HUGE_OBJECT, 24, HUGE_NODE_AT, 1)
        .node_size(256)
        .depth(1)
        .total_records(3)
        .build(Widths::EIGHT);
    let children = [
        test_util::btree::v2::Child {
            address: if cycle { HUGE_NODE_AT } else { 384 },
            records: 1,
            records_width: 1,
            subtree: None,
        },
        test_util::btree::v2::Child {
            address: 640,
            records: 1,
            records_width: 1,
            subtree: None,
        },
    ];
    let root = test_util::btree::v2::internal(
        BTREE_V2_HUGE_OBJECT,
        &[record(2)],
        &children,
        Widths::EIGHT,
    );
    let first = test_util::btree::v2::leaf(BTREE_V2_HUGE_OBJECT, &[record(1)]);
    let last = test_util::btree::v2::leaf(BTREE_V2_HUGE_OBJECT, &[record(3)]);
    heap.image[HUGE_TRACKER_AT as usize..HUGE_TRACKER_AT as usize + header.len()]
        .copy_from_slice(&header);
    heap.image[HUGE_NODE_AT as usize..HUGE_NODE_AT as usize + root.len()].copy_from_slice(&root);
    heap.image[384..384 + first.len()].copy_from_slice(&first);
    heap.image[640..640 + last.len()].copy_from_slice(&last);
    if cycle {
        assert_eq!(
            heap.read(backend, limits).unwrap_err(),
            FormatError::InvalidBTreeV2Signature
        );
    } else if limits.index_nodes == 1 {
        assert_eq!(
            heap.read(backend, limits).unwrap_err(),
            FormatError::ResourceLimit {
                limit: 1,
                required: 2
            }
        );
    } else {
        assert_eq!(heap.read(backend, limits).unwrap(), heap.decoded);
    }
}

#[rstest]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn huge_compressed_allocation_length_is_not_the_decoded_length(
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let mut heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::deflate_pipeline(), 0)),
        0,
    );
    heap.set_sizes(heap.encoded_size - 1, heap.decoded.len().to_u64());
    let error = heap
        .read(backend, HugeObjectReadLimits::UNLIMITED)
        .unwrap_err();
    let FormatError::FilterError(message) = error else {
        panic!("expected FilterError, got {error:?}")
    };
    assert_eq!(
        message,
        "deflate: stream ended before the chunk was complete"
    );
}

#[rstest]
#[case::exact(0, None)]
#[case::short(-1, Some(12))]
#[case::further_tokens(-7, Some(6))]
#[case::long(1, None)]
fn lzf_huge_objects_keep_size_errors_typed(
    #[case] delta: i64,
    #[case] minimum_output_size: Option<u64>,
    #[values(false, true)] direct: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let pipeline = test_data::filter_pipeline(vec![FilterDescription {
        filter_id: FILTER_LZF,
        name: None,
        flags: 0,
        client_data: vec![],
    }]);
    let mut heap = HugeHeap::new(direct, Some(HugeFilters::new(pipeline, 0)), 0);
    heap.decoded = b"abcdefghijkl".to_vec();
    let encoded = [
        2, b'a', b'b', b'c', 2, b'd', b'e', b'f', 2, b'g', b'h', b'i', 2, b'j', b'k', b'l',
    ];
    heap.image.truncate(HUGE_PAYLOAD_AT as usize);
    heap.image.extend_from_slice(&encoded);
    heap.encoded_size = encoded.len().to_u64();
    heap.header.huge_objects_size = heap.decoded.len().to_u64();
    let expected = heap
        .decoded
        .len()
        .to_u64()
        .checked_add_signed(delta)
        .unwrap();
    heap.set_sizes(heap.encoded_size, expected);
    let result = heap.read(backend, HugeObjectReadLimits::UNLIMITED);
    if delta == 0 {
        assert_eq!(result.unwrap(), heap.decoded);
    } else {
        let error = if let Some(minimum_output_size) = minimum_output_size {
            FormatError::DecodedSizeLimitExceeded {
                expected_decoded_size: expected,
                filter_id: FILTER_LZF,
                output_limit: expected,
                minimum_output_size,
            }
        } else {
            FormatError::DecodedSizeMismatch {
                expected,
                actual: heap.decoded.len().to_u64(),
            }
        };
        assert_eq!(result.unwrap_err(), error);
    }
}

#[rstest]
#[case::zero(0, 0)]
#[case::userblock(512, 512)]
#[case::forward(512, 1024)]
#[case::backward(512, 0)]
fn huge_object_reads_use_relocated_physical_positions(
    #[case] encoded_base: u64,
    #[case] signature: u64,
    #[values(false, true)] direct: bool,
    #[values(0, 37)] origin: u64,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::filter_pipeline(vec![]), 0)),
        signature,
    );
    let addresses = ImageBounds::reconcile(
        BaseAddress::new(encoded_base),
        encoded_base + heap.image.len().to_u64() - signature,
        signature,
    )
    .unwrap()
    .address_map();
    let source = ObservedReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&heap.image).with_owned_metadata(),
        Ok(PhysicalAddress::new(origin)),
    ));
    let stored = stored_view(&source, addresses);
    let result = if matches!(backend, ReadBackend::Streaming) {
        HeapObjectReader::new(
            HeapSource::new(&stored),
            heap.header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(parse_id(&heap.header, &heap.id))
    } else {
        let resident = PhysicalBytes::new(&heap.image, addresses).stored().unwrap();
        HeapObjectReader::new(
            HeapSource::resident(resident),
            heap.header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
        .read(parse_id(&heap.header, &heap.id))
    };
    assert_eq!(result.unwrap(), heap.decoded);
}

#[rstest]
#[cfg(not(any(feature = "deflate", feature = "fast-deflate")))]
fn huge_deflate_objects_require_the_decoder_feature(#[values(false, true)] direct: bool) {
    let mut heap = HugeHeap::new(
        direct,
        Some(HugeFilters::new(test_data::filter_pipeline(vec![]), 0)),
        0,
    );
    let FractalHeapFiltering::Filtered { pipeline, .. } = &mut heap.header.filtering else {
        panic!("expected filtered heap")
    };
    *pipeline = test_data::deflate_pipeline();
    assert_eq!(
        heap.read(ReadBackend::Streaming, HugeObjectReadLimits::UNLIMITED)
            .unwrap_err(),
        FormatError::UnsupportedFilter {
            id: FilterId::Deflate,
            name: None,
        }
    );
}

/// A fixture pipeline with a mask checked against its filter count.
struct HugeFilters {
    pipeline: FilterPipeline,
    mask: PipelineFilterMask,
}

impl HugeFilters {
    fn new(pipeline: FilterPipeline, bits: u32) -> Self {
        let mask = PipelineFilterMask::from_raw_bits(bits, pipeline.filters().len()).unwrap();
        assert_eq!(mask.uninterpreted_bits(), 0);
        Self { pipeline, mask }
    }
}

struct HugeHeap {
    header: FractalHeapHeader,
    image: Vec<u8>,
    id: Vec<u8>,
    record: Vec<u8>,
    decoded: Vec<u8>,
    encoded_size: u64,
    base: u64,
    tree_type: u8,
}

impl HugeHeap {
    fn new(direct: bool, filters: Option<HugeFilters>, base: u64) -> Self {
        let filtered = filters.is_some();
        let decoded = b"filtered huge object bytes".repeat(400);
        let mut header = FractalHeapHeader::parse_at(
            &fractal_heap::Header::new(u64::MAX).build(Widths::EIGHT),
            0,
            FORMAT_WIDTHS,
        )
        .unwrap();
        header.heap_id_length = if direct {
            if filtered { 29 } else { 17 }
        } else {
            8
        };
        header.btree_huge_objects_address = RelativeAddress::new(HUGE_TRACKER_AT);
        header.huge_objects_count = 1;
        header.huge_objects_size = decoded.len().to_u64();
        let (encoded, mask) = if let Some(HugeFilters { pipeline, mask }) = filters {
            let active = test_data::filter_pipeline(
                pipeline
                    .filters()
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !mask.is_skipped(*index).unwrap())
                    .map(|(_, filter)| filter.clone())
                    .collect(),
            );
            let encoded = test_data::encode_block(&decoded, &active);
            header.filtering = FractalHeapFiltering::Filtered {
                root_direct_block_size: 0,
                root_filter_mask: 0,
                pipeline,
            };
            (encoded, mask.recorded_mask().raw_bits())
        } else {
            (decoded.clone(), 0)
        };
        let mut record = Vec::new();
        record.extend_from_slice(&HUGE_PAYLOAD_AT.to_le_bytes());
        record.extend_from_slice(&encoded.len().to_u64().to_le_bytes());
        if filtered {
            record.extend_from_slice(&mask.to_le_bytes());
            record.extend_from_slice(&decoded.len().to_u64().to_le_bytes());
        }
        let mut id = vec![HUGE_ID_FIRST_BYTE];
        if direct {
            id.extend_from_slice(&record);
        } else {
            id.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0]);
            record.extend_from_slice(&1u64.to_le_bytes());
        }
        let mut image = vec![0; (base + HUGE_PAYLOAD_AT) as usize];
        image.extend_from_slice(&encoded);
        let mut fixture = Self {
            header,
            image,
            id,
            record,
            decoded,
            encoded_size: encoded.len().to_u64(),
            base,
            tree_type: match (filtered, direct) {
                (false, false) => hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT,
                (true, false) => hdf5_pure_format::__private::BTREE_V2_FILTERED_HUGE_OBJECT,
                (false, true) => hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT_DIRECT,
                (true, true) => hdf5_pure_format::__private::BTREE_V2_FILTERED_HUGE_OBJECT_DIRECT,
            },
        };
        fixture.write_tracker(&[fixture.record.clone()]);
        fixture
    }

    fn write_tracker(&mut self, records: &[Vec<u8>]) {
        let header = test_util::btree::v2::Header::new(
            self.tree_type,
            u16::try_from(records[0].len()).unwrap(),
            HUGE_NODE_AT,
            records.len() as u16,
        )
        .node_size(256)
        .build(Widths::EIGHT);
        let node = test_util::btree::v2::leaf(self.tree_type, records);
        let at = (self.base + HUGE_TRACKER_AT) as usize;
        self.image[at..at + header.len()].copy_from_slice(&header);
        let at = (self.base + HUGE_NODE_AT) as usize;
        self.image[at..at + node.len()].copy_from_slice(&node);
    }

    fn set_sizes(&mut self, encoded: u64, decoded: u64) {
        self.record[8..16].copy_from_slice(&encoded.to_le_bytes());
        self.record[20..28].copy_from_slice(&decoded.to_le_bytes());
        if self.header.huge_ids_direct_with_widths(FORMAT_WIDTHS) {
            self.id[1..29].copy_from_slice(&self.record);
        }
        let record = self.record.clone();
        self.write_tracker(&[record]);
    }

    fn read(
        &self,
        backend: ReadBackend,
        limits: HugeObjectReadLimits,
    ) -> Result<Vec<u8>, FormatError> {
        self.read_from(&self.image, backend, limits)
    }

    fn read_from(
        &self,
        image: &[u8],
        backend: ReadBackend,
        limits: HugeObjectReadLimits,
    ) -> Result<Vec<u8>, FormatError> {
        let addresses = AddressMap::from_effective_base(BaseAddress::new(self.base));
        let source = NonResidentBytes::new(image);
        let stored = stored_view(&source, addresses);
        let source = if matches!(backend, ReadBackend::Streaming) {
            HeapSource::new(&stored)
        } else {
            let resident = PhysicalBytes::new(image, addresses).stored()?;
            return HeapObjectReader::with_huge_limits(
                HeapSource::resident(resident),
                self.header.clone(),
                RelativeAddress::ZERO,
                AccessMode::ReadOnly,
                FORMAT_WIDTHS,
                limits,
            )
            .read(parse_id(&self.header, &self.id));
        };
        HeapObjectReader::with_huge_limits(
            source,
            self.header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
            limits,
        )
        .read(parse_id(&self.header, &self.id))
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    fn region(&self) -> FileRegion<'_> {
        Self::region_of(&self.image)
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    fn region_of(image: &[u8]) -> FileRegion<'_> {
        FileRegion::new(
            FileRange::new(PhysicalAddress::new(0), image.len().to_u64()).unwrap(),
            image,
        )
        .unwrap()
    }
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn huge_fletcher() -> FilterDescription {
    FilterDescription {
        filter_id: FILTER_FLETCHER32,
        name: None,
        flags: 0,
        client_data: vec![],
    }
}

fn huge_unknown() -> FilterDescription {
    FilterDescription {
        filter_id: test_data::FILTER_BZIP2,
        name: None,
        flags: 0,
        client_data: vec![],
    }
}

/// The signature, version, and type width of a version 2 B-tree node, from "Version 2 B-trees"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
const HUGE_NODE_PREFIX_LEN: usize = 6;
const HUGE_TRACKER_AT: u64 = 64;
const HUGE_NODE_AT: u64 = 128;
const HUGE_PAYLOAD_AT: u64 = 1024;

fn parse_id<'a>(header: &FractalHeapHeader, bytes: &'a [u8]) -> FractalHeapIdView<'a> {
    FractalHeapIdLayout::new(header, OffsetWidth::Eight, LengthWidth::Eight)
        .parse(bytes)
        .unwrap()
}

#[test]
fn direct_block_decoding_uses_metadata_filters_for_lzf_shuffle_and_masks() {
    let payload = b"direct block metadata bytes repeated direct block metadata bytes";
    let encoded = hdf5_pure_filter::__private::compress_lzf(payload);
    let pipeline = test_data::filter_pipeline(vec![
        test_data::shuffle(1),
        FilterDescription {
            filter_id: FILTER_LZF,
            name: None,
            flags: 0,
            client_data: vec![],
        },
    ]);
    assert_eq!(
        decode_direct_block(
            &encoded,
            FractalHeapBlockFilters {
                pipeline: &pipeline,
                mask: 0,
            },
            payload.len().to_u64(),
        )
        .unwrap(),
        payload
    );
    assert_eq!(
        decode_direct_block(
            &encoded,
            FractalHeapBlockFilters {
                pipeline: &pipeline,
                mask: 0,
            },
            (payload.len() + 1).to_u64(),
        )
        .unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: payload.len() + 1,
            actual: payload.len(),
        }
    );

    let wide_shuffle = test_data::filter_pipeline(vec![
        test_data::shuffle(4),
        FilterDescription {
            filter_id: FILTER_LZF,
            name: None,
            flags: 0,
            client_data: vec![],
        },
    ]);
    assert_eq!(
        decode_direct_block(
            &encoded,
            FractalHeapBlockFilters {
                pipeline: &wide_shuffle,
                mask: 0,
            },
            payload.len().to_u64(),
        )
        .unwrap_err(),
        FormatError::UnsupportedFilter {
            id: FilterId::Shuffle,
            name: None,
        }
    );
    assert_eq!(
        decode_direct_block(
            &encoded,
            FractalHeapBlockFilters {
                pipeline: &wide_shuffle,
                mask: 1,
            },
            payload.len().to_u64(),
        )
        .unwrap(),
        payload
    );
}

#[rstest]
fn unfiltered_direct_block_cache_reuses_one_block_read_across_objects(
    #[values(AccessMode::ReadOnly, AccessMode::ReadWrite)] mode: AccessMode,
    #[values(false, true)] checksummed: bool,
) {
    fn assert_static<T: 'static>() {}
    assert_static::<HeapObjectState>();

    let heap = UnfilteredDirectBlockHeap::new(128, checksummed);
    let counting = CountingReadAt::new(ObservedReadAt::new(
        NonResidentBytes::new(&heap.image).with_owned_metadata(),
    ));
    let stored = zero_base_source(&counting);
    let mut state = HeapObjectState::new(
        heap.header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    assert_eq!(state.header(), &heap.header);

    let first_id = heap.managed_id(heap.data_offset, 3);
    let second_id = heap.managed_id(heap.data_offset + 3, 4);
    let third_id = heap.managed_id(heap.data_offset + 7, 5);

    let source = HeapSource::new(&stored);
    assert_eq!(
        state
            .read(&source, parse_id(&heap.header, &first_id))
            .unwrap(),
        b"aaa"
    );
    assert_eq!(
        state
            .read(&source, parse_id(&heap.header, &second_id))
            .unwrap(),
        b"bbbb"
    );
    assert_eq!(
        state
            .read(&source, parse_id(&heap.header, &third_id))
            .unwrap(),
        b"ccccc"
    );

    assert_eq!(counting.read_count(), 2);
    assert_eq!(
        counting.inner().reads(),
        vec![
            (heap.indirect_at, heap.indirect_len),
            (heap.first_block_at, heap.block_size.to_usize().unwrap()),
        ]
    );
}

#[test]
fn unfiltered_direct_block_cache_keeps_multiple_blocks_across_interleaved_reads() {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let counting = CountingReadAt::new(ObservedReadAt::new(
        NonResidentBytes::new(&heap.image).with_owned_metadata(),
    ));
    let stored = zero_base_source(&counting);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    let block0_first = heap.managed_id(heap.data_offset, 3);
    let block0_second = heap.managed_id(heap.data_offset + 3, 4);
    let block1_first = heap.managed_id(heap.block_size + heap.data_offset, 3);
    let block1_second = heap.managed_id(heap.block_size + heap.data_offset + 3, 4);

    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block1_first)).unwrap(),
        b"ddd"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_second)).unwrap(),
        b"bbbb"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block1_second)).unwrap(),
        b"eeee"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );

    let block_size = heap.block_size.to_usize().unwrap();
    assert_eq!(counting.read_count(), 4);
    assert_eq!(
        counting.inner().reads(),
        vec![
            (heap.indirect_at, heap.indirect_len),
            (heap.first_block_at, block_size),
            (heap.indirect_at, heap.indirect_len),
            (heap.second_block_at, block_size),
        ]
    );
}

#[test]
fn unfiltered_direct_block_cache_evicts_least_recently_used_block_over_byte_budget() {
    const BLOCK_SIZE: u64 = 65_536;
    const BLOCK_COUNT: usize = 5;
    const INDIRECT_AT: u64 = 0x100;
    const FIRST_BLOCK_AT: u64 = 0x400;

    let header_fixture = fractal_heap::Header::new(INDIRECT_AT)
        .direct_blocks_checksummed(true)
        .max_managed_object_size(u32::try_from(BLOCK_SIZE).unwrap())
        .managed_space(BLOCK_SIZE * 8)
        .allocated_managed_space(BLOCK_SIZE * BLOCK_COUNT.to_u64())
        .table_width(4)
        .starting_block_size(BLOCK_SIZE)
        .max_direct_block_size(BLOCK_SIZE)
        .max_heap_size(19)
        .starting_root_rows(2)
        .root_indirect_rows(2);
    let header_bytes = header_fixture.build(Widths::EIGHT);
    let header = FractalHeapHeader::parse_at(&header_bytes, 0, FORMAT_WIDTHS).unwrap();

    let indirect = fractal_heap::IndirectBlock::new(&header_fixture, 0)
        .rows(2)
        .children((0..BLOCK_COUNT).map(|slot| Some(FIRST_BLOCK_AT + slot.to_u64() * BLOCK_SIZE)))
        .build(Widths::EIGHT);

    let block_size_usize = BLOCK_SIZE.to_usize().unwrap();
    let data_offset = header_fixture
        .direct_block_prefix_len(Widths::EIGHT)
        .to_u64();
    let mut image = Image::starting_with(&header_bytes);
    image.place(INDIRECT_AT.to_usize().unwrap(), &indirect);

    let payloads: [&[u8; 3]; BLOCK_COUNT] = [b"b00", b"b01", b"b02", b"b03", b"b04"];
    for (slot, payload) in payloads.iter().enumerate() {
        let heap_offset = slot.to_u64() * BLOCK_SIZE;
        let block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
            .block_offset(heap_offset)
            .object(*payload)
            .build(Widths::EIGHT);
        image.place((FIRST_BLOCK_AT + heap_offset).to_usize().unwrap(), &block);
    }
    let image = image.build();

    let counting = CountingReadAt::new(ObservedReadAt::new(
        NonResidentBytes::new(&image).with_owned_metadata(),
    ));
    let stored = zero_base_source(&counting);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    for (slot, expected) in payloads.iter().enumerate().take(4) {
        let id = header_fixture.encode_managed_id(slot.to_u64() * BLOCK_SIZE + data_offset, 3);
        assert_eq!(reader.read(parse_id(&header, &id)).unwrap(), *expected);
    }
    assert_eq!(counting.read_count(), 8);

    let id0 = header_fixture.encode_managed_id(data_offset, 3);
    assert_eq!(reader.read(parse_id(&header, &id0)).unwrap(), b"b00");
    assert_eq!(counting.read_count(), 8);

    let id4 = header_fixture.encode_managed_id(4 * BLOCK_SIZE + data_offset, 3);
    assert_eq!(reader.read(parse_id(&header, &id4)).unwrap(), b"b04");
    assert_eq!(counting.read_count(), 10);

    assert_eq!(reader.read(parse_id(&header, &id0)).unwrap(), b"b00");
    assert_eq!(counting.read_count(), 10);

    let id1 = header_fixture.encode_managed_id(BLOCK_SIZE + data_offset, 3);
    assert_eq!(reader.read(parse_id(&header, &id1)).unwrap(), b"b01");
    assert_eq!(counting.read_count(), 12);
    assert_eq!(
        counting.inner().reads().last().copied(),
        Some((FIRST_BLOCK_AT + BLOCK_SIZE, block_size_usize))
    );
}

#[rstest]
#[case::read_only(AccessMode::ReadOnly)]
#[case::read_write(AccessMode::ReadWrite)]
fn oversize_unfiltered_direct_block_skips_byte_caching(#[case] mode: AccessMode) {
    let (heap, header) = build_checksummed_direct_block_heap(512 * 1024, false);
    let id = heap.encode_managed_id(heap.data_offset(), 3);

    let source = ObservedReadAt::new(NonResidentBytes::new(heap.image()).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    assert_eq!(reader.read(parse_id(&header, &id)).unwrap(), b"xyz");
    assert_eq!(reader.read(parse_id(&header, &id)).unwrap(), b"xyz");

    let block_at = heap.direct_block_address();
    let prefix_len = heap.direct_block_prefix_len();
    let object_at = block_at + heap.data_offset();
    let reads = source.into_reads();
    let expected = match mode {
        AccessMode::ReadOnly => vec![
            (block_at, prefix_len),
            (object_at, 3),
            (block_at, prefix_len),
            (object_at, 3),
        ],
        AccessMode::ReadWrite => {
            let mut expected = vec![(block_at, prefix_len)];
            expected.extend(expected_checksum_window_reads(
                block_at,
                prefix_len,
                heap.direct_block_size(),
            ));
            expected.push((object_at, 3));
            expected.push((object_at, 3));
            expected
        }
    };
    assert_eq!(reads, expected);
    assert!(
        reads
            .iter()
            .all(|&(_, len)| len.to_u64() <= decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES)
    );
}

#[rstest]
#[case::zero_base(0)]
#[case::nonzero_base(512)]
fn oversize_non_resident_checksummed_direct_block_streams_windows_across_bases_and_origins(
    #[case] effective_base: u64,
    #[values(0, 37)] origin: u64,
    #[values(false, true)] cache_blocks: bool,
) {
    let (heap, header) = build_checksummed_direct_block_heap(512 * 1024, true);
    let mut relocated = vec![0; effective_base.to_usize().unwrap()];
    relocated.extend_from_slice(heap.image());
    let source = ObservedReadAt::new(OriginReadAt::new(
        NonResidentBytes::new(&relocated).with_owned_metadata(),
        Ok(PhysicalAddress::new(origin)),
    ));
    let addresses = AddressMap::from_effective_base(BaseAddress::new(effective_base));
    let stored = stored_view(&source, addresses);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    );
    if cache_blocks {
        reader = reader.with_direct_block_cache();
    }

    let first_id = heap.encode_managed_id(heap.data_offset(), 3);
    let tail_offset = heap.direct_block_size() - 4;
    let tail_id = heap.encode_managed_id(tail_offset, 4);
    assert_eq!(reader.read(parse_id(&header, &first_id)).unwrap(), b"xyz");
    assert_eq!(reader.read(parse_id(&header, &tail_id)).unwrap(), b"tail");

    let block_at = effective_base + heap.direct_block_address();
    let mut expected = vec![(
        effective_base + heap.indirect_block_address().unwrap(),
        heap.indirect_block_len(),
    )];
    expected.push((block_at, heap.direct_block_prefix_len()));
    expected.extend(expected_checksum_window_reads(
        block_at,
        heap.direct_block_prefix_len(),
        heap.direct_block_size(),
    ));
    expected.push((block_at + heap.data_offset(), 3));
    expected.push((block_at + tail_offset, 4));
    let reads = source.into_reads();
    assert_eq!(reads, expected);
    assert!(
        reads
            .iter()
            .all(|&(_, len)| len.to_u64() <= decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES)
    );
}

#[test]
fn direct_block_at_cache_budget_limit_reads_full_block_and_caches_bytes() {
    let block_size = decode::MAX_CACHED_DIRECT_BLOCK_BYTES.to_u64();
    let (heap, header) = build_checksummed_direct_block_heap(block_size, false);
    let source = ObservedReadAt::new(NonResidentBytes::new(heap.image()).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    let first_id = heap.encode_managed_id(heap.data_offset(), 3);
    let tail_id = heap.encode_managed_id(heap.direct_block_size() - 4, 4);
    assert_eq!(reader.read(parse_id(&header, &first_id)).unwrap(), b"xyz");
    assert_eq!(reader.read(parse_id(&header, &tail_id)).unwrap(), b"tail");
    assert_eq!(
        source.into_reads(),
        vec![(
            heap.direct_block_address(),
            decode::MAX_CACHED_DIRECT_BLOCK_BYTES
        )]
    );
}

#[rstest]
#[case::stored_checksum(DirectBlockCorruptionRegion::StoredChecksum)]
#[case::first_window_object(DirectBlockCorruptionRegion::FirstWindowObject)]
#[case::first_window_end(DirectBlockCorruptionRegion::FirstWindowEnd)]
#[case::middle_window(DirectBlockCorruptionRegion::MiddleWindow)]
#[case::final_tail_window(DirectBlockCorruptionRegion::FinalTailWindow)]
fn oversize_non_resident_checksummed_direct_block_rejects_corruption_in_every_region(
    #[case] region: DirectBlockCorruptionRegion,
) {
    let (mut heap, header) = build_checksummed_direct_block_heap(512 * 1024, false);
    let window_len = decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES
        .to_usize()
        .unwrap();
    let local_offset = match region {
        DirectBlockCorruptionRegion::FinalTailWindow => {
            heap.direct_block_size().to_usize().unwrap() - 1
        }
        DirectBlockCorruptionRegion::FirstWindowEnd => {
            heap.direct_block_prefix_len() + window_len - 1
        }
        DirectBlockCorruptionRegion::FirstWindowObject => heap.direct_block_prefix_len(),
        DirectBlockCorruptionRegion::MiddleWindow => {
            heap.direct_block_prefix_len() + window_len * 3 + 123
        }
        DirectBlockCorruptionRegion::StoredChecksum => heap.direct_block_checksum_offset(),
    };
    let corrupted = heap.corrupt_direct_block_byte(local_offset);

    let source = ObservedReadAt::new(NonResidentBytes::new(heap.image()).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let id = heap.encode_managed_id(heap.data_offset(), 3);
    let expected_error = FormatError::ChecksumMismatch {
        expected: corrupted.stored,
        computed: corrupted.computed,
    };
    assert_eq!(
        reader.read(parse_id(&header, &id)).unwrap_err(),
        expected_error
    );
    assert_eq!(
        reader.read(parse_id(&header, &id)).unwrap_err(),
        expected_error
    );

    let mut one_attempt = vec![(heap.direct_block_address(), heap.direct_block_prefix_len())];
    one_attempt.extend(expected_checksum_window_reads(
        heap.direct_block_address(),
        heap.direct_block_prefix_len(),
        heap.direct_block_size(),
    ));
    let mut expected_reads = one_attempt.clone();
    expected_reads.extend(one_attempt);
    let reads = source.into_reads();
    assert_eq!(reads, expected_reads);
    assert!(
        reads
            .iter()
            .all(|&(_, len)| len.to_u64() <= decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES)
    );
}

#[test]
fn oversize_non_resident_checksummed_direct_block_rejects_invalid_prefix_and_bounds_before_hashing()
{
    let (mut bad_sig_heap, bad_sig_header) = build_checksummed_direct_block_heap(512 * 1024, false);
    bad_sig_heap.direct_block_bytes_mut()[..4].copy_from_slice(b"XXXX");
    let source =
        ObservedReadAt::new(NonResidentBytes::new(bad_sig_heap.image()).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        bad_sig_header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let valid_id = bad_sig_heap.encode_managed_id(bad_sig_heap.data_offset(), 3);
    assert_eq!(
        reader
            .read(parse_id(&bad_sig_header, &valid_id))
            .unwrap_err(),
        FormatError::InvalidFractalHeapSignature
    );
    assert_eq!(
        source.into_reads(),
        vec![(
            bad_sig_heap.direct_block_address(),
            bad_sig_heap.direct_block_prefix_len()
        )]
    );

    let (bounds_heap, bounds_header) = build_checksummed_direct_block_heap(512 * 1024, false);
    let source =
        ObservedReadAt::new(NonResidentBytes::new(bounds_heap.image()).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        bounds_header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let overlap_id =
        bounds_heap.encode_managed_id(bounds_heap.direct_block_checksum_offset().to_u64(), 3);
    assert_eq!(
        reader
            .read(parse_id(&bounds_header, &overlap_id))
            .unwrap_err(),
        FormatError::InvalidFractalHeapGeometry
    );
    assert_eq!(
        source.into_reads(),
        vec![(
            bounds_heap.direct_block_address(),
            bounds_heap.direct_block_prefix_len()
        )]
    );
}

#[rstest]
#[case::first_window(DirectBlockTruncationWindow::First)]
#[case::middle_window(DirectBlockTruncationWindow::Middle)]
#[case::final_tail_window(DirectBlockTruncationWindow::FinalTail)]
fn oversize_non_resident_checksummed_direct_block_rejects_truncation_past_prefix(
    #[case] truncation: DirectBlockTruncationWindow,
) {
    let (heap, header) = build_checksummed_direct_block_heap(512 * 1024, false);
    let window_len = decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES;
    let kept_bytes = match truncation {
        DirectBlockTruncationWindow::FinalTail => heap.direct_block_size() - 1,
        DirectBlockTruncationWindow::First => heap.data_offset() + 100,
        DirectBlockTruncationWindow::Middle => heap.data_offset() + window_len * 2 + 17,
    };
    let truncated_len = heap.direct_block_address() + kept_bytes;
    let truncated = &heap.image()[..truncated_len.to_usize().unwrap()];

    let windows = expected_checksum_window_reads(
        heap.direct_block_address(),
        heap.direct_block_prefix_len(),
        heap.direct_block_size(),
    );
    let failing_index = windows
        .iter()
        .position(|&(start, len)| start + len.to_u64() > truncated_len)
        .unwrap();
    let failing_window = windows[failing_index];
    let expected_error = FormatError::UnexpectedSourceEof {
        expected: failing_window.0 + failing_window.1.to_u64(),
        available: truncated_len,
    };

    let source = ObservedReadAt::new(NonResidentBytes::new(truncated).with_owned_metadata());
    let stored = zero_base_source(&source);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let id = heap.encode_managed_id(heap.data_offset(), 3);
    assert_eq!(
        reader.read(parse_id(&header, &id)).unwrap_err(),
        expected_error
    );
    assert_eq!(
        reader.read(parse_id(&header, &id)).unwrap_err(),
        expected_error
    );

    let mut one_attempt = vec![(heap.direct_block_address(), heap.direct_block_prefix_len())];
    one_attempt.extend_from_slice(&windows[..=failing_index]);
    let mut expected_reads = one_attempt.clone();
    expected_reads.extend(one_attempt);
    let reads = source.into_reads();
    assert_eq!(reads, expected_reads);
    assert!(
        reads
            .iter()
            .all(|&(_, len)| len.to_u64() <= decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES)
    );
}

#[test]
fn oversize_resident_checksummed_direct_block_validates_in_place_and_rejects_damage() {
    let (heap, header) = build_checksummed_direct_block_heap(512 * 1024, false);
    let first_id = heap.encode_managed_id(heap.data_offset(), 3);
    let tail_id = heap.encode_managed_id(heap.direct_block_size() - 4, 4);
    let first_id_view = parse_id(&header, &first_id);
    let tail_id_view = parse_id(&header, &tail_id);
    let mut reader = HeapObjectReader::new(
        HeapSource::resident(zero_base_bytes(heap.image())),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (first, tail) = {
        let (result, measured) = test_util::allocation::measure_with_control(
            "oversize_resident_checksummed_direct_block",
            64,
            || {
                let first = reader.read(first_id_view).unwrap();
                let tail = reader.read(tail_id_view).unwrap();
                (first, tail)
            },
        );
        assert!(measured.bytes >= 7 && measured.bytes < 4_096, "{measured}");
        assert!(measured.live_bytes >= 7, "{measured}");
        result
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (first, tail) = (
        reader.read(first_id_view).unwrap(),
        reader.read(tail_id_view).unwrap(),
    );
    assert_eq!(first, b"xyz");
    assert_eq!(tail, b"tail");

    for local_offset in [
        heap.direct_block_checksum_offset(),
        heap.direct_block_prefix_len() + 100_000,
        heap.direct_block_size().to_usize().unwrap() - 1,
    ] {
        let (mut damaged, damaged_header) = build_checksummed_direct_block_heap(512 * 1024, false);
        let corrupted = damaged.corrupt_direct_block_byte(local_offset);
        let mut reader = HeapObjectReader::new(
            HeapSource::resident(zero_base_bytes(damaged.image())),
            damaged_header.clone(),
            RelativeAddress::ZERO,
            AccessMode::ReadWrite,
            FORMAT_WIDTHS,
        )
        .with_direct_block_cache();
        assert_eq!(
            reader
                .read(parse_id(&damaged_header, &first_id))
                .unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    }

    let truncated_len = heap.direct_block_address() + heap.direct_block_size() - 1;
    let truncated = &heap.image()[..truncated_len.to_usize().unwrap()];
    let mut reader = HeapObjectReader::new(
        HeapSource::resident(zero_base_bytes(truncated)),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadWrite,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    assert_eq!(
        reader.read(parse_id(&header, &first_id)).unwrap_err(),
        FormatError::InsufficientRegion {
            required_start: heap.direct_block_address(),
            required_length: heap.direct_block_size(),
            provided_start: 0,
            provided_length: truncated_len,
        }
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn oversize_non_resident_checksummed_direct_block_bounds_peak_allocations() {
    let [measured_512k, measured_2m] = [
        (
            512 * 1024u64,
            "oversize_non_resident_checksummed_direct_block_512k",
        ),
        (
            2 * 1024 * 1024u64,
            "oversize_non_resident_checksummed_direct_block_2m",
        ),
    ]
    .map(|(block_size, region)| {
        let (heap, header) = build_checksummed_direct_block_heap(block_size, true);
        let first_id = heap.encode_managed_id(heap.data_offset(), 3);
        let tail_id = heap.encode_managed_id(block_size - 4, 4);
        let first_id_view = parse_id(&header, &first_id);
        let tail_id_view = parse_id(&header, &tail_id);

        let source = NonResidentBytes::new(heap.image()).with_owned_metadata();
        let stored = zero_base_source(&source);
        let mut reader = HeapObjectReader::new(
            HeapSource::new(&stored),
            header,
            RelativeAddress::ZERO,
            AccessMode::ReadWrite,
            FORMAT_WIDTHS,
        )
        .with_direct_block_cache();

        let ((first, tail), measured) =
            test_util::allocation::measure_with_control(region, 64, || {
                let first = reader.read(first_id_view).unwrap();
                let tail = reader.read(tail_id_view).unwrap();
                (first, tail)
            });
        assert_eq!(first, b"xyz");
        assert_eq!(tail, b"tail");
        measured
    });

    let window_limit = 2 * decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES;
    for (block_size, measured) in [
        (512 * 1024u64, measured_512k),
        (2 * 1024 * 1024u64, measured_2m),
    ] {
        assert!(measured.blocks > 0, "{measured}");
        assert!(measured.bytes >= block_size, "{measured}");
        assert!(measured.live_bytes >= 7, "{measured}");
        assert!(measured.peak_bytes < window_limit, "{measured}");
    }
    assert!(
        measured_2m.peak_bytes <= measured_512k.peak_bytes + 4_096,
        "512 KiB: {measured_512k}; 2 MiB: {measured_2m}"
    );
}

#[derive(Clone, Copy)]
enum DirectBlockCorruptionRegion {
    FinalTailWindow,
    FirstWindowEnd,
    FirstWindowObject,
    MiddleWindow,
    StoredChecksum,
}

#[derive(Clone, Copy)]
enum DirectBlockTruncationWindow {
    FinalTail,
    First,
    Middle,
}

fn build_checksummed_direct_block_heap(
    block_size: u64,
    indirect: bool,
) -> (fractal_heap::ChecksummedDirectBlockHeap, FractalHeapHeader) {
    let heap = fractal_heap::ChecksummedDirectBlockHeap::builder(block_size)
        .indirect_root(indirect)
        .object(b"xyz")
        .object_at(block_size.to_usize().unwrap() - 4, b"tail")
        .build(Widths::EIGHT);
    let header = FractalHeapHeader::parse_at(heap.header_bytes(), 0, FORMAT_WIDTHS).unwrap();
    (heap, header)
}

fn expected_checksum_window_reads(
    block_at: u64,
    prefix_len: usize,
    block_size: u64,
) -> Vec<(u64, usize)> {
    let mut reads = Vec::new();
    let end = block_at + block_size;
    let mut start = block_at + prefix_len.to_u64();
    while start < end {
        let len = (end - start).min(decode::DIRECT_BLOCK_CHECKSUM_WINDOW_BYTES);
        reads.push((start, len.to_usize().unwrap()));
        start += len;
    }
    reads
}

#[rstest]
#[case::read_only(AccessMode::ReadOnly, false)]
#[case::read_write(AccessMode::ReadWrite, true)]
fn cached_unfiltered_direct_block_rejects_checksum_corruption_in_read_write_only(
    #[case] mode: AccessMode,
    #[case] rejected: bool,
) {
    let mut heap = UnfilteredDirectBlockHeap::new(128, true);
    let block_start = heap.first_block_at.to_usize().unwrap();
    let block_end = block_start + heap.block_size.to_usize().unwrap();
    let corrupted = checksum::corrupt_embedded(
        &mut heap.image[block_start..block_end],
        fractal_heap::DIRECT_BLOCK_CHECKSUM_AT,
        |block| *block.last_mut().unwrap() ^= 1,
    );

    let counting = CountingReadAt::new(NonResidentBytes::new(&heap.image).with_owned_metadata());
    let stored = zero_base_source(&counting);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let id = heap.managed_id(heap.data_offset, 3);

    if rejected {
        let expected = FormatError::ChecksumMismatch {
            expected: corrupted.stored,
            computed: corrupted.computed,
        };
        assert_eq!(
            reader.read(parse_id(&heap.header, &id)).unwrap_err(),
            expected
        );
        assert_eq!(
            reader.read(parse_id(&heap.header, &id)).unwrap_err(),
            expected
        );
        assert_eq!(counting.read_count(), 4);
    } else {
        assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"aaa");
        assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"aaa");
        assert_eq!(counting.read_count(), 2);
    }
}

#[rstest]
#[case::read_only_truncated_object(AccessMode::ReadOnly, 21)]
#[case::read_write_truncated_tail(AccessMode::ReadWrite, 64)]
fn cached_unfiltered_direct_block_rejects_truncated_blocks(
    #[case] mode: AccessMode,
    #[case] kept_block_bytes: usize,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let truncated_len = heap.first_block_at.to_usize().unwrap() + kept_block_bytes;
    let truncated = &heap.image[..truncated_len];
    let counting = CountingReadAt::new(NonResidentBytes::new(truncated).with_owned_metadata());
    let stored = zero_base_source(&counting);
    let source = match backend {
        ReadBackend::Buffered => HeapSource::resident(zero_base_bytes(truncated)),
        ReadBackend::Streaming => HeapSource::new(&stored),
    };
    let mut reader = HeapObjectReader::new(
        source,
        heap.header.clone(),
        RelativeAddress::ZERO,
        mode,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let id = heap.managed_id(heap.data_offset, 3);
    let (required_start, required_length) = match mode {
        AccessMode::ReadOnly => (heap.first_block_at + heap.data_offset, 3),
        AccessMode::ReadWrite => (heap.first_block_at, heap.block_size),
    };
    let expected = match backend {
        ReadBackend::Buffered => FormatError::InsufficientRegion {
            required_start,
            required_length,
            provided_start: 0,
            provided_length: truncated_len.to_u64(),
        },
        ReadBackend::Streaming => FormatError::UnexpectedSourceEof {
            expected: required_start + required_length,
            available: truncated_len.to_u64(),
        },
    };
    assert_eq!(
        reader.read(parse_id(&heap.header, &id)).unwrap_err(),
        expected
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &id)).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::header_start(0, 3)]
#[case::checksum_overlap(18, 3)]
#[case::past_block_end(126, 3)]
#[case::length_exceeds_block(19, 110)]
fn cached_unfiltered_direct_block_rejects_header_overlap_and_out_of_bounds_offsets(
    #[case] bad_offset: u64,
    #[case] bad_length: u64,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let counting = CountingReadAt::new(NonResidentBytes::new(&heap.image).with_owned_metadata());
    let stored = zero_base_source(&counting);
    let source = match backend {
        ReadBackend::Buffered => HeapSource::resident(zero_base_bytes(&heap.image)),
        ReadBackend::Streaming => HeapSource::new(&stored),
    };
    let mut reader = HeapObjectReader::new(
        source,
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let valid_id = heap.managed_id(heap.data_offset, 3);
    assert_eq!(
        reader.read(parse_id(&heap.header, &valid_id)).unwrap(),
        b"aaa"
    );
    let reads_after_populate = counting.read_count();

    let bad_id = heap.managed_id(bad_offset, bad_length);
    assert_eq!(
        reader.read(parse_id(&heap.header, &bad_id)).unwrap_err(),
        FormatError::InvalidFractalHeapGeometry
    );
    assert_eq!(counting.read_count(), reads_after_populate);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn resident_cached_unfiltered_direct_block_reads_do_not_copy_the_block() {
    use test_util::allocation;

    const BLOCK_SIZE: u64 = 8_192;
    let heap = UnfilteredDirectBlockHeap::new(BLOCK_SIZE, true);
    let ids = [
        heap.managed_id(heap.data_offset, 3),
        heap.managed_id(heap.data_offset + 3, 4),
        heap.managed_id(heap.data_offset + 7, 5),
    ];
    let mut reader = HeapObjectReader::new(
        HeapSource::resident(zero_base_bytes(&heap.image)),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    let ((), measured) = allocation::measure("resident_cached_unfiltered_direct_block", || {
        for _ in 0..8 {
            assert_eq!(
                reader.read(parse_id(&heap.header, &ids[0])).unwrap(),
                b"aaa"
            );
            assert_eq!(
                reader.read(parse_id(&heap.header, &ids[1])).unwrap(),
                b"bbbb"
            );
            assert_eq!(
                reader.read(parse_id(&heap.header, &ids[2])).unwrap(),
                b"ccccc"
            );
        }
    });
    assert!(measured.bytes < BLOCK_SIZE / 2, "{measured}");
}

#[test]
fn unfiltered_direct_block_cache_evicts_least_recently_used_block_over_entry_limit() {
    const BLOCK_SIZE: u64 = 128;
    const BLOCK_COUNT: usize = 65;
    const INDIRECT_AT: u64 = 0x100;
    const FIRST_BLOCK_AT: u64 = 0x600;

    let header_fixture = fractal_heap::Header::new(INDIRECT_AT)
        .direct_blocks_checksummed(true)
        .max_managed_object_size(u32::try_from(BLOCK_SIZE).unwrap())
        .managed_space(BLOCK_SIZE * 128)
        .allocated_managed_space(BLOCK_SIZE * BLOCK_COUNT.to_u64())
        .table_width(64)
        .starting_block_size(BLOCK_SIZE)
        .max_direct_block_size(8_192)
        .max_heap_size(14)
        .starting_root_rows(2)
        .root_indirect_rows(2);
    let header_bytes = header_fixture.build(Widths::EIGHT);
    let header = FractalHeapHeader::parse_at(&header_bytes, 0, FORMAT_WIDTHS).unwrap();

    let indirect = fractal_heap::IndirectBlock::new(&header_fixture, 0)
        .rows(2)
        .children((0..BLOCK_COUNT).map(|slot| Some(FIRST_BLOCK_AT + slot.to_u64() * BLOCK_SIZE)))
        .build(Widths::EIGHT);

    let block_size_usize = BLOCK_SIZE.to_usize().unwrap();
    let data_offset = header_fixture
        .direct_block_prefix_len(Widths::EIGHT)
        .to_u64();
    let mut image = Image::starting_with(&header_bytes);
    image.place(INDIRECT_AT.to_usize().unwrap(), &indirect);

    for slot in 0..BLOCK_COUNT {
        let heap_offset = slot.to_u64() * BLOCK_SIZE;
        let payload = [b'a', u8::try_from(slot).unwrap(), b'z'];
        let block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
            .block_offset(heap_offset)
            .object(&payload)
            .build(Widths::EIGHT);
        image.place((FIRST_BLOCK_AT + heap_offset).to_usize().unwrap(), &block);
    }
    let image = image.build();

    let counting = CountingReadAt::new(ObservedReadAt::new(
        NonResidentBytes::new(&image).with_owned_metadata(),
    ));
    let stored = zero_base_source(&counting);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    for slot in 0..64usize {
        let id = header_fixture.encode_managed_id(slot.to_u64() * BLOCK_SIZE + data_offset, 3);
        assert_eq!(
            reader.read(parse_id(&header, &id)).unwrap(),
            [b'a', u8::try_from(slot).unwrap(), b'z']
        );
    }
    assert_eq!(counting.read_count(), 128);

    let id0 = header_fixture.encode_managed_id(data_offset, 3);
    assert_eq!(
        reader.read(parse_id(&header, &id0)).unwrap(),
        [b'a', 0, b'z']
    );
    assert_eq!(counting.read_count(), 128);

    let id64 = header_fixture.encode_managed_id(64 * BLOCK_SIZE + data_offset, 3);
    assert_eq!(
        reader.read(parse_id(&header, &id64)).unwrap(),
        [b'a', 64, b'z']
    );
    assert_eq!(counting.read_count(), 130);

    assert_eq!(
        reader.read(parse_id(&header, &id0)).unwrap(),
        [b'a', 0, b'z']
    );
    assert_eq!(counting.read_count(), 130);

    let id1 = header_fixture.encode_managed_id(BLOCK_SIZE + data_offset, 3);
    assert_eq!(
        reader.read(parse_id(&header, &id1)).unwrap(),
        [b'a', 1, b'z']
    );
    assert_eq!(counting.read_count(), 132);
    assert_eq!(
        counting.inner().reads().last().copied(),
        Some((FIRST_BLOCK_AT + BLOCK_SIZE, block_size_usize))
    );
}

#[test]
fn unfiltered_direct_block_cache_accounts_for_retained_capacity() {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let block0_first = heap.managed_id(heap.data_offset, 3);
    let block0_second = heap.managed_id(heap.data_offset + 3, 4);
    let block1_first = heap.managed_id(heap.block_size + heap.data_offset, 3);

    let over_cap = ObservedReadAt::new(MetadataCapacityReadAt {
        bytes: &heap.image,
        capacity_for: |_| 256 * 1024 + 1,
    });
    let stored = zero_base_source(&over_cap);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_second)).unwrap(),
        b"bbbb"
    );
    assert_eq!(
        over_cap.into_reads(),
        vec![
            (heap.indirect_at, heap.indirect_len),
            (heap.first_block_at, heap.block_size.to_usize().unwrap()),
            (heap.first_block_at + heap.data_offset + 3, 4),
        ]
    );

    let half_cap = CountingReadAt::new(ObservedReadAt::new(MetadataCapacityReadAt {
        bytes: &heap.image,
        capacity_for: |_| 150 * 1024,
    }));
    let stored = zero_base_source(&half_cap);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_second)).unwrap(),
        b"bbbb"
    );
    assert_eq!(half_cap.read_count(), 2);

    assert_eq!(
        reader.read(parse_id(&heap.header, &block1_first)).unwrap(),
        b"ddd"
    );
    assert_eq!(half_cap.read_count(), 4);

    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );
    assert_eq!(half_cap.read_count(), 6);
    assert_eq!(
        half_cap.inner().reads().last().copied(),
        Some((heap.first_block_at, heap.block_size.to_usize().unwrap()))
    );
}

#[rstest]
fn cached_unfiltered_direct_block_read_only_falls_back_on_truncated_tail(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let truncated_len = heap.first_block_at.to_usize().unwrap() + 64;
    let truncated = &heap.image[..truncated_len];
    let observed = ObservedReadAt::new(NonResidentBytes::new(truncated).with_owned_metadata());
    let stored = zero_base_source(&observed);
    let source = match backend {
        ReadBackend::Buffered => HeapSource::resident(zero_base_bytes(truncated)),
        ReadBackend::Streaming => HeapSource::new(&stored),
    };
    let mut reader = HeapObjectReader::new(
        source,
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();
    let id = heap.managed_id(heap.data_offset, 3);

    assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"aaa");
    assert_eq!(reader.read(parse_id(&heap.header, &id)).unwrap(), b"aaa");

    let prefix_len = heap.data_offset.to_usize().unwrap();
    let block_size = heap.block_size.to_usize().unwrap();
    let object_at = heap.first_block_at + heap.data_offset;
    assert_eq!(
        observed.into_reads(),
        match backend {
            ReadBackend::Buffered => vec![],
            ReadBackend::Streaming => vec![
                (heap.indirect_at, heap.indirect_len),
                (heap.first_block_at, block_size),
                (heap.first_block_at, prefix_len),
                (object_at, 3),
                (heap.indirect_at, heap.indirect_len),
                (heap.first_block_at, block_size),
                (heap.first_block_at, prefix_len),
                (object_at, 3),
            ],
        }
    );
}

#[rstest]
fn cached_unfiltered_direct_block_reads_object_at_block_end(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let counting = CountingReadAt::new(NonResidentBytes::new(&heap.image).with_owned_metadata());
    let stored = zero_base_source(&counting);
    let source = match backend {
        ReadBackend::Buffered => HeapSource::resident(zero_base_bytes(&heap.image)),
        ReadBackend::Streaming => HeapSource::new(&stored),
    };
    let mut reader = HeapObjectReader::new(
        source,
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    let first_id = heap.managed_id(heap.data_offset, 3);
    assert_eq!(
        reader.read(parse_id(&heap.header, &first_id)).unwrap(),
        b"aaa"
    );
    let reads_after_populate = counting.read_count();

    let tail_id = heap.managed_id(heap.block_size - 4, 4);
    assert_eq!(
        reader.read(parse_id(&heap.header, &tail_id)).unwrap(),
        b"tail"
    );
    assert_eq!(counting.read_count(), reads_after_populate);
}

#[rstest]
fn cached_root_direct_block_rejects_zero_length_object_at_block_end(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    const BLOCK_SIZE: u64 = 128;
    const BLOCK_AT: u64 = 0x200;

    let header_fixture = fractal_heap::Header::new(BLOCK_AT)
        .direct_blocks_checksummed(true)
        .max_managed_object_size(u32::try_from(BLOCK_SIZE).unwrap())
        .managed_space(BLOCK_SIZE)
        .allocated_managed_space(BLOCK_SIZE)
        .starting_block_size(BLOCK_SIZE);
    let header_bytes = header_fixture.build(Widths::EIGHT);
    let header = FractalHeapHeader::parse_at(&header_bytes, 0, FORMAT_WIDTHS).unwrap();

    let block_size_usize = BLOCK_SIZE.to_usize().unwrap();
    let data_offset = header_fixture
        .direct_block_prefix_len(Widths::EIGHT)
        .to_u64();
    let block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
        .object(b"xyz")
        .build(Widths::EIGHT);

    let mut image = Image::starting_with(&header_bytes);
    image.place(BLOCK_AT.to_usize().unwrap(), &block);
    let image = image.build();

    let counting = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let stored = zero_base_source(&counting);
    let source = match backend {
        ReadBackend::Buffered => HeapSource::resident(zero_base_bytes(&image)),
        ReadBackend::Streaming => HeapSource::new(&stored),
    };
    let mut reader = HeapObjectReader::new(
        source,
        header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    let valid_id = header_fixture.encode_managed_id(data_offset, 3);
    assert_eq!(reader.read(parse_id(&header, &valid_id)).unwrap(), b"xyz");
    let reads_after_populate = counting.read_count();

    let end_zero_id = header_fixture.encode_managed_id(BLOCK_SIZE, 0);
    assert_eq!(
        reader.read(parse_id(&header, &end_zero_id)).unwrap_err(),
        FormatError::InvalidFractalHeapGeometry
    );

    assert_eq!(reader.read(parse_id(&header, &valid_id)).unwrap(), b"xyz");
    let expected_reads = match backend {
        ReadBackend::Buffered => reads_after_populate,
        ReadBackend::Streaming => reads_after_populate + 1,
    };
    assert_eq!(counting.read_count(), expected_reads);
}

#[test]
fn byte_budget_eviction_retains_metadata_only_direct_block_entries() {
    let heap = UnfilteredDirectBlockHeap::new(128, true);
    let block0_first = heap.managed_id(heap.data_offset, 3);
    let block0_second = heap.managed_id(heap.data_offset + 3, 4);
    let block1_first = heap.managed_id(heap.block_size + heap.data_offset, 3);
    let block2_first = heap.managed_id(heap.block_size * 2 + heap.data_offset, 3);

    let observed = ObservedReadAt::new(MetadataCapacityReadAt {
        bytes: &heap.image,
        capacity_for: |address| {
            if address == heap.first_block_at {
                256 * 1024 + 1
            } else {
                150 * 1024
            }
        },
    });
    let stored = zero_base_source(&observed);
    let mut reader = HeapObjectReader::new(
        HeapSource::new(&stored),
        heap.header.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .with_direct_block_cache();

    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_first)).unwrap(),
        b"aaa"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block1_first)).unwrap(),
        b"ddd"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block2_first)).unwrap(),
        b"fff"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block0_second)).unwrap(),
        b"bbbb"
    );
    assert_eq!(
        reader.read(parse_id(&heap.header, &block1_first)).unwrap(),
        b"ddd"
    );

    let block_size = heap.block_size.to_usize().unwrap();
    assert_eq!(
        observed.into_reads(),
        vec![
            (heap.indirect_at, heap.indirect_len),
            (heap.first_block_at, block_size),
            (heap.indirect_at, heap.indirect_len),
            (heap.second_block_at, block_size),
            (heap.indirect_at, heap.indirect_len),
            (heap.third_block_at, block_size),
            (heap.first_block_at + heap.data_offset + 3, 4),
            (heap.indirect_at, heap.indirect_len),
            (heap.second_block_at, block_size),
        ]
    );
}

struct UnfilteredDirectBlockHeap {
    header_fixture: fractal_heap::Header,
    header: FractalHeapHeader,
    image: Vec<u8>,
    indirect_at: u64,
    indirect_len: usize,
    first_block_at: u64,
    second_block_at: u64,
    third_block_at: u64,
    block_size: u64,
    data_offset: u64,
}

impl UnfilteredDirectBlockHeap {
    fn new(block_size: u64, checksummed: bool) -> Self {
        let indirect_at = 0x100u64;
        let first_block_at = 0x400u64;
        let second_block_at = first_block_at + block_size;
        let third_block_at = second_block_at + block_size;
        let block_size_usize = block_size.to_usize().unwrap();

        let header_fixture = fractal_heap::Header::new(indirect_at)
            .direct_blocks_checksummed(checksummed)
            .max_managed_object_size(u32::try_from(block_size).unwrap())
            .managed_space(block_size * 4)
            .allocated_managed_space(block_size * 3)
            .table_width(4)
            .starting_block_size(block_size)
            .max_direct_block_size(block_size.max(1_024))
            .root_indirect_rows(1);
        let header_bytes = header_fixture.build(Widths::EIGHT);
        let header = FractalHeapHeader::parse_at(&header_bytes, 0, FORMAT_WIDTHS).unwrap();
        let data_offset = header_fixture
            .direct_block_prefix_len(Widths::EIGHT)
            .to_u64();

        let indirect = fractal_heap::IndirectBlock::new(&header_fixture, 0)
            .rows(1)
            .children([
                Some(first_block_at),
                Some(second_block_at),
                Some(third_block_at),
            ])
            .build(Widths::EIGHT);
        let indirect_len = indirect.len();

        let first_block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
            .object(b"aaa")
            .object(b"bbbb")
            .object(b"ccccc")
            .object_at(block_size_usize - 4, b"tail")
            .build(Widths::EIGHT);
        let second_block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
            .block_offset(block_size)
            .object(b"ddd")
            .object(b"eeee")
            .build(Widths::EIGHT);
        let third_block = fractal_heap::DirectBlock::new(&header_fixture, 0, block_size_usize)
            .block_offset(block_size * 2)
            .object(b"fff")
            .build(Widths::EIGHT);

        let mut image = Image::starting_with(&header_bytes);
        image.place(indirect_at.to_usize().unwrap(), &indirect);
        image.place(first_block_at.to_usize().unwrap(), &first_block);
        image.place(second_block_at.to_usize().unwrap(), &second_block);
        image.place(third_block_at.to_usize().unwrap(), &third_block);

        Self {
            header_fixture,
            header,
            image: image.build(),
            indirect_at,
            indirect_len,
            first_block_at,
            second_block_at,
            third_block_at,
            block_size,
            data_offset,
        }
    }

    fn managed_id(&self, heap_offset: u64, length: u64) -> Vec<u8> {
        self.header_fixture.encode_managed_id(heap_offset, length)
    }
}

struct MetadataCapacityReadAt<'a, F> {
    bytes: &'a [u8],
    capacity_for: F,
}

impl<F: Fn(u64) -> usize> ReadAt<PhysicalAddress> for MetadataCapacityReadAt<'_, F> {
    fn len(&self) -> u64 {
        self.bytes.len().to_u64()
    }

    fn read_into(&self, address: PhysicalAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.bytes.read_into(address, buffer)
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let range = FileRange::new(address, len.to_u64())?;
        let mut owned = Vec::with_capacity((self.capacity_for)(address.get()).max(len));
        owned.extend_from_slice(range.slice(self.bytes)?);
        MetadataBytes::owned(range, owned)
    }
}

const FILTERED_ROOT_AT: u64 = 0x100;
const FILTERED_BLOCK_AT: u64 = 0x200;
const FILTERED_BLOCK_SIZE: u64 = 128;
// A version 0 huge ID has type 1 in bits 4 and 5 ("Fractal Heap", specification 4.0).
const HUGE_ID_FIRST_BYTE: u8 = 0x10;
// A version 0 tiny ID has type 2 in bits 4 and 5 ("Fractal Heap", specification 4.0).
const TINY_ID_FIRST_BYTE: u8 = 0x20;
