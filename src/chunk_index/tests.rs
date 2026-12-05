use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{AddressRange, PhysicalAddress, StoredAddress};
use hdf5_pure_format::__private::{
    BTREE_V2_CHUNK, BTREE_V2_FILTERED_CHUNK, BTreeV2ChunkRecordContext, ChunkRecord,
    ExtensibleArrayCreationParameters, FilteredSingleChunk, IndexSlots, LayoutVersion,
};
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::btree::v2 as btree_v2;
use test_util::bytes as test_bytes;
use test_util::image::Image;
use test_util::widths::Widths;

use crate::address::{AddressMap, BaseAddress, BaseAddressExt, ImageFormat, StoredAddressExt};
use crate::chunk_window::ChunkWindow;
use crate::convert::Narrow;
use crate::data_layout::{ChunkIndexLayout, ChunkedLayoutFlags, DataLayout};
use crate::dataspace::{Dataspace, MaxExtent};
use crate::error::FormatError;
use crate::fill_value::FillPattern;
use crate::read_region::ReadRegion;
use crate::read_spec::RawReadSpec;
use crate::source::{PhysicalBytes, PhysicalView};
use crate::type_builders;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

use super::descriptors::{ChunkDimensions, ChunkedLayout, ChunkedStorageSpans};
use super::{ChunkFiltering, ChunkInfo, StoredChunkSize};

const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
const ELEMENT_SIZE: u64 = 4;
const CHUNK_ELEMENTS: u64 = 4;
const CHUNK_BYTES: u64 = CHUNK_ELEMENTS * ELEMENT_SIZE;

struct RecordingReader<'a> {
    bytes: &'a [u8],
    reads: RefCell<Vec<FileRange>>,
}

impl<'a> RecordingReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            reads: RefCell::new(Vec::new()),
        }
    }

    fn clear_reads(&self) {
        self.reads.borrow_mut().clear();
    }

    fn reads(&self) -> Vec<FileRange> {
        self.reads.borrow().clone()
    }
}

impl ReadAt<PhysicalAddress> for RecordingReader<'_> {
    fn len(&self) -> u64 {
        self.bytes.len().to_u64()
    }

    fn read_into(&self, address: PhysicalAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(address, buffer.len().to_u64())?;
        self.reads.borrow_mut().push(range);
        ReadAt::read_into(self.bytes, address, buffer)
    }
}

#[derive(Clone, Copy, Debug)]
enum IndexFixtureKind {
    BTreeV1,
    SingleChunkUnfiltered,
    SingleChunkFiltered,
    Implicit,
    FixedArray,
    ExtensibleArray,
    BTreeV2Unfiltered,
    BTreeV2Filtered,
}

struct IndexFixture {
    stored_image: Vec<u8>,
    layout: DataLayout,
    dataspace: Dataspace,
    expected_chunks: Vec<ChunkInfo>,
    expected_index_spans: Vec<AddressRange<StoredAddress>>,
    payload_ranges: Vec<AddressRange<StoredAddress>>,
}

fn build_btree_v1_leaf(chunks: &[ChunkInfo], ndims: usize) -> Vec<u8> {
    let mut keys: Vec<_> = chunks
        .iter()
        .map(|chunk| {
            let StoredChunkSize::BTreeV1(chunk_size) = chunk.chunk_size else {
                panic!("expected BTreeV1 chunk size, got {:?}", chunk.chunk_size);
            };
            let mut offsets = chunk.offsets.clone();
            offsets.resize(ndims, 0);
            btree_v1::chunk_key(chunk_size, chunk.filter_mask, &offsets)
        })
        .collect();
    keys.push(btree_v1::chunk_key(0, 0, &vec![u64::MAX; ndims]));
    let children: Vec<u64> = chunks.iter().map(|chunk| chunk.address.get()).collect();
    btree_v1::node(
        btree_v1::NodeType::CHUNK,
        0,
        &keys,
        &children,
        Widths::EIGHT,
    )
}

fn build_btree_v2_record(
    tree_type: u8,
    address: u64,
    scaled_offsets: &[u64],
    filtered: Option<(u64, u32)>,
) -> Vec<u8> {
    let context = BTreeV2ChunkRecordContext::new(
        tree_type,
        OffsetWidth::Eight,
        scaled_offsets.len(),
        NonZeroU64::new(CHUNK_BYTES).unwrap(),
        LayoutVersion::Four,
    )
    .unwrap();
    let mut record = Vec::new();
    test_bytes::push_address(&mut record, Some(address), 8);
    if let Some((stored_size, filter_mask)) = filtered {
        let size_width = context.record_size() - 8 - 4 - 8 * scaled_offsets.len();
        test_bytes::push_uint(&mut record, stored_size, size_width);
        record.extend_from_slice(&filter_mask.to_le_bytes());
    }
    for &scaled in scaled_offsets {
        test_bytes::push_uint(&mut record, scaled, 8);
    }
    assert_eq!(record.len(), context.record_size());
    record
}

fn build_fixture(kind: IndexFixtureKind) -> IndexFixture {
    let index_addr = StoredAddress::new(0x100);
    let chunk0_addr = StoredAddress::new(0x1000);
    let chunk1_addr = StoredAddress::new(0x1100);
    match kind {
        IndexFixtureKind::BTreeV1 => {
            let chunks = vec![
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(CHUNK_BYTES as u32),
                    filter_mask: 0,
                    offsets: vec![0, 0],
                    address: chunk0_addr,
                },
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(10),
                    filter_mask: 0x2,
                    offsets: vec![CHUNK_ELEMENTS, 0],
                    address: chunk1_addr,
                },
            ];
            let leaf = build_btree_v1_leaf(&chunks, 2);
            let leaf_len = leaf.len().to_u64();
            let mut image = Image::new();
            image.place(index_addr.get() as usize, &leaf);
            image.place(chunk0_addr.get() as usize, &[0xAA; CHUNK_BYTES as usize]);
            image.place(chunk1_addr.get() as usize, &[0xBB; 10]);
            IndexFixture {
                stored_image: image.build(),
                layout: DataLayout::Chunked {
                    flags: ChunkedLayoutFlags::NONE,
                    chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                    index: ChunkIndexLayout::BTreeV1 {
                        address: Some(index_addr),
                    },
                },
                dataspace: Dataspace::simple(vec![CHUNK_ELEMENTS * 2], None).unwrap(),
                expected_chunks: chunks,
                expected_index_spans: vec![AddressRange::new(index_addr, leaf_len).unwrap()],
                payload_ranges: vec![
                    AddressRange::new(chunk0_addr, CHUNK_BYTES).unwrap(),
                    AddressRange::new(chunk1_addr, 10).unwrap(),
                ],
            }
        }
        IndexFixtureKind::SingleChunkUnfiltered => {
            let mut image = Image::new();
            image.place(chunk0_addr.get() as usize, &[0xCC; CHUNK_BYTES as usize]);
            let chunk = ChunkInfo {
                chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                filter_mask: 0,
                offsets: vec![0],
                address: chunk0_addr,
            };
            IndexFixture {
                stored_image: image.build(),
                layout: DataLayout::Chunked {
                    flags: ChunkedLayoutFlags::NONE,
                    chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                    index: ChunkIndexLayout::SingleChunk {
                        filtered: None,
                        address: Some(chunk0_addr),
                    },
                },
                dataspace: Dataspace::simple(vec![CHUNK_ELEMENTS], None).unwrap(),
                expected_chunks: vec![chunk],
                expected_index_spans: Vec::new(),
                payload_ranges: vec![AddressRange::new(chunk0_addr, CHUNK_BYTES).unwrap()],
            }
        }
        IndexFixtureKind::SingleChunkFiltered => {
            let mut image = Image::new();
            image.place(chunk0_addr.get() as usize, &[0xDD; 9]);
            let chunk = ChunkInfo {
                chunk_size: StoredChunkSize::v4(9),
                filter_mask: 0x5,
                offsets: vec![0],
                address: chunk0_addr,
            };
            IndexFixture {
                stored_image: image.build(),
                layout: DataLayout::Chunked {
                    flags: ChunkedLayoutFlags::NONE,
                    chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                    index: ChunkIndexLayout::SingleChunk {
                        filtered: Some(FilteredSingleChunk {
                            filtered_size: 9,
                            filter_mask: 0x5,
                        }),
                        address: Some(chunk0_addr),
                    },
                },
                dataspace: Dataspace::simple(vec![CHUNK_ELEMENTS], None).unwrap(),
                expected_chunks: vec![chunk],
                expected_index_spans: Vec::new(),
                payload_ranges: vec![AddressRange::new(chunk0_addr, 9).unwrap()],
            }
        }
        IndexFixtureKind::Implicit => {
            let mut image = Image::new();
            image.place(
                chunk0_addr.get() as usize,
                &[0xEE; (CHUNK_BYTES * 2) as usize],
            );
            let second_addr = chunk0_addr.checked_add(CHUNK_BYTES).unwrap();
            let chunks = vec![
                ChunkInfo {
                    chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                    filter_mask: 0,
                    offsets: vec![0],
                    address: chunk0_addr,
                },
                ChunkInfo {
                    chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                    filter_mask: 0,
                    offsets: vec![CHUNK_ELEMENTS],
                    address: second_addr,
                },
            ];
            IndexFixture {
                stored_image: image.build(),
                layout: DataLayout::Chunked {
                    flags: ChunkedLayoutFlags::NONE,
                    chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                    index: ChunkIndexLayout::Implicit {
                        address: Some(chunk0_addr),
                    },
                },
                dataspace: Dataspace::simple(vec![CHUNK_ELEMENTS * 2], None).unwrap(),
                expected_chunks: chunks,
                expected_index_spans: Vec::new(),
                payload_ranges: vec![
                    AddressRange::new(chunk0_addr, CHUNK_BYTES).unwrap(),
                    AddressRange::new(second_addr, CHUNK_BYTES).unwrap(),
                ],
            }
        }
        IndexFixtureKind::FixedArray => {
            let records = [
                ChunkRecord {
                    address: chunk0_addr,
                    stored_size: CHUNK_BYTES,
                    filter_mask: 0,
                },
                ChunkRecord {
                    address: chunk1_addr,
                    stored_size: CHUNK_BYTES,
                    filter_mask: 0,
                },
            ];
            let slot_indices = [0u64, 1u64];
            let slots = IndexSlots::new(&records, &slot_indices, 2).unwrap();
            let array_bytes = hdf5_pure_format::__private::build_fixed_array_at(
                &slots,
                CHUNK_BYTES,
                OffsetWidth::Eight,
                LengthWidth::Eight,
                false,
                index_addr,
            )
            .unwrap();
            let mut image = Image::new();
            image.place(index_addr.get() as usize, &array_bytes);
            image.place(chunk0_addr.get() as usize, &[0x11; CHUNK_BYTES as usize]);
            image.place(chunk1_addr.get() as usize, &[0x22; CHUNK_BYTES as usize]);
            let stored_image = image.build();
            let layout = DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                index: ChunkIndexLayout::FixedArray {
                    address: Some(index_addr),
                },
            };
            let dataspace = Dataspace::simple(vec![CHUNK_ELEMENTS * 2], None).unwrap();
            let resident = PhysicalBytes::for_test(
                &stored_image,
                AddressMap::from_effective_base(BaseAddress::ZERO),
            )
            .stored()
            .unwrap();
            let expected_index_spans =
                super::chunk_index_spans(&resident, &layout, FORMAT_WIDTHS).unwrap();
            assert_eq!(expected_index_spans.len(), 2);
            IndexFixture {
                stored_image,
                layout,
                dataspace,
                expected_chunks: vec![
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                        filter_mask: 0,
                        offsets: vec![0],
                        address: chunk0_addr,
                    },
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                        filter_mask: 0,
                        offsets: vec![CHUNK_ELEMENTS],
                        address: chunk1_addr,
                    },
                ],
                expected_index_spans,
                payload_ranges: vec![
                    AddressRange::new(chunk0_addr, CHUNK_BYTES).unwrap(),
                    AddressRange::new(chunk1_addr, CHUNK_BYTES).unwrap(),
                ],
            }
        }
        IndexFixtureKind::ExtensibleArray => {
            let records = [
                ChunkRecord {
                    address: chunk0_addr,
                    stored_size: CHUNK_BYTES,
                    filter_mask: 0,
                },
                ChunkRecord {
                    address: chunk1_addr,
                    stored_size: CHUNK_BYTES,
                    filter_mask: 0,
                },
            ];
            let slot_indices = [0u64, 1u64];
            let slots = IndexSlots::new(&records, &slot_indices, 2).unwrap();
            let array_bytes = hdf5_pure_format::__private::build_extensible_array_at(
                &slots,
                CHUNK_BYTES,
                OffsetWidth::Eight,
                LengthWidth::Eight,
                false,
                index_addr,
            )
            .unwrap();
            let mut image = Image::new();
            image.place(index_addr.get() as usize, &array_bytes);
            image.place(chunk0_addr.get() as usize, &[0x33; CHUNK_BYTES as usize]);
            image.place(chunk1_addr.get() as usize, &[0x44; CHUNK_BYTES as usize]);
            let stored_image = image.build();
            let layout = DataLayout::Chunked {
                flags: ChunkedLayoutFlags::NONE,
                chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                index: ChunkIndexLayout::ExtensibleArray {
                    creation: ExtensibleArrayCreationParameters::canonical(),
                    address: Some(index_addr),
                },
            };
            let dataspace =
                Dataspace::simple(vec![CHUNK_ELEMENTS * 2], Some(vec![MaxExtent::Unlimited]))
                    .unwrap();
            let resident = PhysicalBytes::for_test(
                &stored_image,
                AddressMap::from_effective_base(BaseAddress::ZERO),
            )
            .stored()
            .unwrap();
            let expected_index_spans =
                super::chunk_index_spans(&resident, &layout, FORMAT_WIDTHS).unwrap();
            assert!(expected_index_spans.len() >= 2);
            IndexFixture {
                stored_image,
                layout,
                dataspace,
                expected_chunks: vec![
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                        filter_mask: 0,
                        offsets: vec![0],
                        address: chunk0_addr,
                    },
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(CHUNK_BYTES),
                        filter_mask: 0,
                        offsets: vec![CHUNK_ELEMENTS],
                        address: chunk1_addr,
                    },
                ],
                expected_index_spans,
                payload_ranges: vec![
                    AddressRange::new(chunk0_addr, CHUNK_BYTES).unwrap(),
                    AddressRange::new(chunk1_addr, CHUNK_BYTES).unwrap(),
                ],
            }
        }
        IndexFixtureKind::BTreeV2Unfiltered | IndexFixtureKind::BTreeV2Filtered => {
            let filtered = matches!(kind, IndexFixtureKind::BTreeV2Filtered);
            let tree_type = if filtered {
                BTREE_V2_FILTERED_CHUNK
            } else {
                BTREE_V2_CHUNK
            };
            let size0 = if filtered { 11 } else { CHUNK_BYTES };
            let size1 = if filtered { 7 } else { CHUNK_BYTES };
            let mask0 = if filtered { 0x1 } else { 0 };
            let mask1 = if filtered { 0x3 } else { 0 };
            let rec0 = build_btree_v2_record(
                tree_type,
                chunk0_addr.get(),
                &[0],
                filtered.then_some((size0, mask0)),
            );
            let rec1 = build_btree_v2_record(
                tree_type,
                chunk1_addr.get(),
                &[1],
                filtered.then_some((size1, mask1)),
            );
            let leaf_addr = StoredAddress::new(0x400);
            let node_size = 512u32;
            let record_size = rec0.len() as u16;
            let leaf = btree_v2::leaf(tree_type, &[rec0, rec1]);
            let header = btree_v2::Header::new(tree_type, record_size, leaf_addr.get(), 2)
                .node_size(node_size)
                .build(Widths::EIGHT);
            let header_len = header.len().to_u64();
            let mut image = Image::new();
            image.place(index_addr.get() as usize, &header);
            image.place(leaf_addr.get() as usize, &leaf);
            image.place(chunk0_addr.get() as usize, &vec![0x55; size0 as usize]);
            image.place(chunk1_addr.get() as usize, &vec![0x66; size1 as usize]);
            IndexFixture {
                stored_image: image.build(),
                layout: DataLayout::Chunked {
                    flags: ChunkedLayoutFlags::NONE,
                    chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
                    index: ChunkIndexLayout::BTreeV2 {
                        address: Some(index_addr),
                    },
                },
                dataspace: Dataspace::simple(
                    vec![CHUNK_ELEMENTS * 2],
                    Some(vec![MaxExtent::Unlimited]),
                )
                .unwrap(),
                expected_chunks: vec![
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(size0),
                        filter_mask: mask0,
                        offsets: vec![0],
                        address: chunk0_addr,
                    },
                    ChunkInfo {
                        chunk_size: StoredChunkSize::v4(size1),
                        filter_mask: mask1,
                        offsets: vec![CHUNK_ELEMENTS],
                        address: chunk1_addr,
                    },
                ],
                expected_index_spans: vec![
                    AddressRange::new(index_addr, header_len).unwrap(),
                    AddressRange::new(leaf_addr, u64::from(node_size)).unwrap(),
                ],
                payload_ranges: vec![
                    AddressRange::new(chunk0_addr, size0).unwrap(),
                    AddressRange::new(chunk1_addr, size1).unwrap(),
                ],
            }
        }
    }
}

fn ranges_overlap(a: FileRange, b: FileRange) -> bool {
    a.start() < b.end() && b.start() < a.end()
}

#[rstest]
#[case::btree_v1(IndexFixtureKind::BTreeV1)]
#[case::single_chunk_unfiltered(IndexFixtureKind::SingleChunkUnfiltered)]
#[case::single_chunk_filtered(IndexFixtureKind::SingleChunkFiltered)]
#[case::implicit(IndexFixtureKind::Implicit)]
#[case::fixed_array(IndexFixtureKind::FixedArray)]
#[case::extensible_array(IndexFixtureKind::ExtensibleArray)]
#[case::btree_v2_unfiltered(IndexFixtureKind::BTreeV2Unfiltered)]
#[case::btree_v2_filtered(IndexFixtureKind::BTreeV2Filtered)]
fn portable_readers_match_resident_views_without_reading_chunk_payloads(
    #[case] kind: IndexFixtureKind,
    #[values(0, 512)] base: u64,
) {
    let fixture = build_fixture(kind);
    let mut physical_image = vec![0x99u8; usize::try_from(base).unwrap()];
    physical_image.extend_from_slice(&fixture.stored_image);

    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let context = ImageFormat::new(FORMAT_WIDTHS, addresses);

    let resident = PhysicalBytes::for_test(&physical_image, addresses)
        .stored()
        .unwrap();
    let acquisition = RecordingReader::new(&physical_image);
    let portable = PhysicalView::with_format(&acquisition, context).stored();

    let DataLayout::Chunked {
        chunk_dimensions,
        index,
        ..
    } = &fixture.layout
    else {
        panic!("expected chunked fixture layout");
    };

    let from_resident_layout = super::collect_resident_chunks_for_layout(
        resident,
        *index,
        chunk_dimensions,
        &fixture.dataspace,
        ELEMENT_SIZE,
        context.widths(),
    )
    .unwrap();
    let from_portable_layout = super::collect_chunks_for_layout(
        &portable,
        *index,
        chunk_dimensions,
        &fixture.dataspace,
        ELEMENT_SIZE,
        context.widths(),
    )
    .unwrap();
    let from_resident_enum = super::enumerate_chunks(
        &resident,
        &fixture.layout,
        &fixture.dataspace,
        context.widths(),
    )
    .unwrap();
    let from_portable_enum = super::enumerate_chunks(
        &portable,
        &fixture.layout,
        &fixture.dataspace,
        context.widths(),
    )
    .unwrap();

    assert_eq!(from_resident_layout, fixture.expected_chunks);
    assert_eq!(from_portable_layout, fixture.expected_chunks);
    assert_eq!(from_resident_enum, fixture.expected_chunks);
    assert_eq!(from_portable_enum, fixture.expected_chunks);

    let physical_payloads: Vec<FileRange> = fixture
        .payload_ranges
        .iter()
        .map(|range| addresses.to_physical_range(*range).unwrap())
        .collect();
    for read in acquisition.reads() {
        for &payload in &physical_payloads {
            assert!(
                !ranges_overlap(read, payload),
                "chunk lookup read {read:?} overlapped payload {payload:?}"
            );
        }
    }

    acquisition.clear_reads();
    let resident_spans = super::collect_chunked_storage_spans(
        &resident,
        &fixture.layout,
        &fixture.dataspace,
        context.widths(),
    )
    .unwrap();
    let portable_spans = super::collect_chunked_storage_spans(
        &portable,
        &fixture.layout,
        &fixture.dataspace,
        context.widths(),
    )
    .unwrap();
    let resident_index_spans =
        super::chunk_index_spans(&resident, &fixture.layout, context.widths()).unwrap();
    let portable_index_spans =
        super::chunk_index_spans(&portable, &fixture.layout, context.widths()).unwrap();

    let expected_spans = ChunkedStorageSpans {
        data: fixture.payload_ranges.clone(),
        index: fixture.expected_index_spans.clone(),
    };
    assert_eq!(resident_spans, expected_spans);
    assert_eq!(portable_spans, expected_spans);
    assert_eq!(resident_index_spans, fixture.expected_index_spans);
    assert_eq!(portable_index_spans, fixture.expected_index_spans);

    for read in acquisition.reads() {
        for &payload in &physical_payloads {
            assert!(
                !ranges_overlap(read, payload),
                "storage span discovery read {read:?} overlapped payload {payload:?}"
            );
        }
    }
}

#[rstest]
#[case::btree_v1(ChunkIndexLayout::BTreeV1 { address: None })]
#[case::single_chunk(ChunkIndexLayout::SingleChunk { filtered: None, address: None })]
#[case::implicit(ChunkIndexLayout::Implicit { address: None })]
#[case::fixed_array(ChunkIndexLayout::FixedArray { address: None })]
#[case::extensible_array(ChunkIndexLayout::ExtensibleArray {
    creation: ExtensibleArrayCreationParameters::canonical(),
    address: None,
})]
#[case::btree_v2(ChunkIndexLayout::BTreeV2 { address: None })]
fn unallocated_chunk_indexes_return_empty_chunks_and_spans(#[case] index: ChunkIndexLayout) {
    let acquisition = RecordingReader::new(&[]);
    let context = ImageFormat::new(
        FORMAT_WIDTHS,
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let portable = PhysicalView::with_format(&acquisition, context).stored();
    let layout = DataLayout::Chunked {
        flags: ChunkedLayoutFlags::NONE,
        chunk_dimensions: vec![CHUNK_ELEMENTS, ELEMENT_SIZE],
        index,
    };
    let dataspace = Dataspace::simple(vec![CHUNK_ELEMENTS], None).unwrap();

    assert!(
        super::enumerate_chunks(&portable, &layout, &dataspace, context.widths())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        super::collect_chunked_storage_spans(&portable, &layout, &dataspace, context.widths())
            .unwrap(),
        ChunkedStorageSpans {
            data: Vec::new(),
            index: Vec::new(),
        }
    );
    assert!(
        super::chunk_index_spans(&portable, &layout, context.widths())
            .unwrap()
            .is_empty()
    );
    assert!(acquisition.reads().is_empty());
}

#[test]
fn chunk_info_stored_range_rejects_overflow_and_omits_zero_length_chunks() {
    let normal = ChunkInfo {
        chunk_size: StoredChunkSize::v4(16),
        filter_mask: 0,
        offsets: vec![0],
        address: StoredAddress::new(64),
    };
    assert_eq!(
        normal.stored_range().unwrap(),
        AddressRange::new(StoredAddress::new(64), 16).unwrap()
    );
    assert_eq!(
        normal.non_empty_stored_range().unwrap(),
        Some(AddressRange::new(StoredAddress::new(64), 16).unwrap())
    );

    let zero = ChunkInfo {
        chunk_size: StoredChunkSize::v4(0),
        filter_mask: 0,
        offsets: vec![0],
        address: StoredAddress::new(64),
    };
    assert_eq!(
        zero.stored_range().unwrap(),
        AddressRange::new(StoredAddress::new(64), 0).unwrap()
    );
    assert_eq!(zero.non_empty_stored_range().unwrap(), None);

    let overflowing = ChunkInfo {
        chunk_size: StoredChunkSize::v4(16),
        filter_mask: 0,
        offsets: vec![0],
        address: StoredAddress::new(u64::MAX - 4),
    };
    assert_eq!(
        overflowing.stored_range().unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 4,
            length: 16,
        }
    );
    assert_eq!(
        overflowing.non_empty_stored_range().unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 4,
            length: 16,
        }
    );
}

#[test]
fn checked_chunk_dimensions_and_layout_reject_invalid_inputs() {
    let err = ChunkDimensions::parse(&[]).unwrap_err();
    let FormatError::ChunkedReadError(message) = err else {
        panic!("expected ChunkedReadError, got {err:?}");
    };
    assert_eq!(message, "chunked layout has no dimensions");

    let zero_elem = ChunkDimensions::parse(&[4, 0]).unwrap();
    let err = zero_elem.nonzero_element_size().unwrap_err();
    let FormatError::ChunkedReadError(message) = err else {
        panic!("expected ChunkedReadError, got {err:?}");
    };
    assert_eq!(message, "chunked layout has a zero element size");

    let valid = ChunkDimensions::parse(&[4, 8, 4]).unwrap();
    assert_eq!(valid.rank(), 2);
    assert_eq!(valid.ndims(), 3);
    assert_eq!(valid.spatial(), &[4, 8]);
    assert_eq!(valid.nonzero_element_size().unwrap().get(), 4);

    let mismatch_ds = Dataspace::simple(vec![10], None).unwrap();
    let err = valid.match_dataspace(&mismatch_ds).unwrap_err();
    let FormatError::ChunkedReadError(message) = err else {
        panic!("expected ChunkedReadError, got {err:?}");
    };
    assert!(message.contains("rank mismatch"), "{message}");

    let matched_ds = Dataspace::simple(vec![10, 20], None).unwrap();
    let extent = valid.match_dataspace(&matched_ds).unwrap();
    assert_eq!(extent.chunk_dims(), &[4, 8]);
    assert_eq!(extent.dataset_dims(), &[10, 20]);

    let contiguous = DataLayout::Contiguous {
        address: None,
        size: 0,
    };
    let err = ChunkedLayout::parse(&contiguous, "enumerate_chunks").unwrap_err();
    let FormatError::ChunkedReadError(message) = err else {
        panic!("expected ChunkedReadError, got {err:?}");
    };
    assert_eq!(message, "enumerate_chunks called on a non-chunked layout");
}

#[rstest]
#[case::interior_without_flag(ChunkedLayoutFlags::NONE, &[0, 0], ChunkFiltering::Filtered { filter_mask: 0x3 })]
#[case::interior_with_flag(
    ChunkedLayoutFlags::new(crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS),
    &[0, 0],
    ChunkFiltering::Filtered { filter_mask: 0x3 }
)]
#[case::partial_edge_without_flag(ChunkedLayoutFlags::NONE, &[4, 0], ChunkFiltering::Filtered { filter_mask: 0x3 })]
#[case::partial_edge_with_flag(
    ChunkedLayoutFlags::new(crate::data_layout::DONT_FILTER_PARTIAL_BOUND_CHUNKS),
    &[4, 0],
    ChunkFiltering::Raw
)]
fn chunk_filtering_reflects_layout_flags_and_dataset_extent(
    #[case] flags: ChunkedLayoutFlags,
    #[case] offsets: &[u64],
    #[case] expected: ChunkFiltering,
) {
    let chunk = ChunkInfo {
        chunk_size: StoredChunkSize::v4(64),
        filter_mask: 0x3,
        offsets: offsets.to_vec(),
        address: StoredAddress::new(0x200),
    };
    assert_eq!(
        ChunkFiltering::for_chunk(flags, &[4, 4], &[6, 8], &chunk),
        expected
    );
}

#[rstest]
#[case::zero_base(0)]
#[case::nonzero_base(512)]
fn btree_v1_window_pruning_skips_disjoint_leaves_and_payloads_through_portable_reader(
    #[case] base: u64,
) {
    let left_chunks = vec![
        ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(CHUNK_BYTES as u32),
            filter_mask: 0,
            offsets: vec![0, 0],
            address: StoredAddress::new(0x1000),
        },
        ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(CHUNK_BYTES as u32),
            filter_mask: 0,
            offsets: vec![4, 0],
            address: StoredAddress::new(0x1040),
        },
    ];
    let right_chunks = vec![
        ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(CHUNK_BYTES as u32),
            filter_mask: 0,
            offsets: vec![8, 0],
            address: StoredAddress::new(0x1080),
        },
        ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(CHUNK_BYTES as u32),
            filter_mask: 0,
            offsets: vec![12, 0],
            address: StoredAddress::new(0x10c0),
        },
    ];
    let left_leaf = build_btree_v1_leaf(&left_chunks, 2);
    let right_leaf = build_btree_v1_leaf(&right_chunks, 2);

    let mut image = Image::new();
    for chunk in left_chunks.iter().chain(&right_chunks) {
        image.place(chunk.address.get() as usize, &[0xAB; CHUNK_BYTES as usize]);
    }
    let left_leaf_addr = 0x1200u64;
    let right_leaf_addr = 0x1400u64;
    let root_addr = 0x1600u64;
    image.place(left_leaf_addr as usize, &left_leaf);
    image.place(right_leaf_addr as usize, &right_leaf);
    let root = btree_v1::node(
        btree_v1::NodeType::CHUNK,
        1,
        &[
            btree_v1::chunk_key(0, 0, &[0, 0]),
            btree_v1::chunk_key(0, 0, &[8, 0]),
            btree_v1::chunk_key(0, 0, &[u64::MAX, u64::MAX]),
        ],
        &[left_leaf_addr, right_leaf_addr],
        Widths::EIGHT,
    );
    image.place(root_addr as usize, &root);

    let stored_image = image.build();
    let mut physical = vec![0u8; base as usize];
    physical.extend_from_slice(&stored_image);

    let dataspace = Dataspace::simple(vec![16], None).unwrap();
    let chunk_dimensions = [CHUNK_ELEMENTS, ELEMENT_SIZE];
    let layout = DataLayout::Chunked {
        flags: ChunkedLayoutFlags::NONE,
        chunk_dimensions: chunk_dimensions.to_vec(),
        index: ChunkIndexLayout::BTreeV1 {
            address: Some(StoredAddress::new(root_addr)),
        },
    };
    let datatype = type_builders::make_u32_type();
    let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap();
    let region = ReadRegion::parse(spec, &[8], &[4]).unwrap();
    let window = ChunkWindow::from_region(&region, &[CHUNK_ELEMENTS]).unwrap();

    let format = ImageFormat::new(
        FORMAT_WIDTHS,
        AddressMap::from_effective_base(BaseAddress::new(base)),
    );
    let reader = RecordingReader::new(&physical);
    let view = PhysicalView::with_format(&reader, format).stored();

    let pruned = super::collect_btree_v1_chunks(
        &view,
        StoredAddress::new(root_addr),
        &chunk_dimensions,
        &dataspace,
        OffsetWidth::Eight,
        Some(&window),
    )
    .unwrap();
    assert_eq!(pruned, vec![right_chunks[0].clone()]);

    let reads = reader.reads();
    assert!(!reads.is_empty());
    let left_leaf_physical = FileRange::new(
        PhysicalAddress::new(base + left_leaf_addr),
        left_leaf.len().to_u64(),
    )
    .unwrap();
    for read in &reads {
        assert!(
            !ranges_overlap(*read, left_leaf_physical),
            "pruned traversal must not read disjoint left leaf {left_leaf_physical:?}, got {read:?}"
        );
        for chunk in left_chunks.iter().chain(&right_chunks) {
            let payload = FileRange::new(
                PhysicalAddress::new(base + chunk.address.get()),
                CHUNK_BYTES,
            )
            .unwrap();
            assert!(
                !ranges_overlap(*read, payload),
                "pruned traversal must not read chunk payload {payload:?}, got {read:?}"
            );
        }
    }
}
