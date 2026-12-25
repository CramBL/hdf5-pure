//! Allocation ranges decoded from controlled fractal-heap fixtures.

use core::ops::Range;

use hdf5_pure_core::__private::DecodedRelativeAddress;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_engine::File;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::{
    BTreeV2Header, BTreeV2Layout, BTreeV2Node, BTreeV2Record, FormatWidths, FractalHeapFiltering,
    FractalHeapHeader, FreeSpaceManagerHeaderFrame, LengthWidth, OffsetWidth,
};
use test_util::checksum;
use test_util::fractal_heap;

/// A fixture's heap metadata and disjoint allocated ranges.
///
/// Addresses are relative to the file base, and the input bytes begin at that base. The fixtures
/// use eight-byte addresses and lengths. Filtered direct blocks and huge payloads use their
/// encoded lengths, and manager section lists include their full allocated capacity.
/// The fixture reader decodes huge-object payload records independently of the production
/// huge-record decoder.
#[derive(Debug)]
pub struct Heap<'a> {
    /// The caller's parsed heap header.
    pub header: &'a FractalHeapHeader,
    /// The internal free-space manager header, when present.
    pub manager: Option<FreeSpaceManagerHeaderFrame>,
    /// Nonempty, in-file allocations in address order.
    pub allocations: Vec<Allocation>,
    /// The huge-object index depth, when the index is present.
    pub huge_index_depth: Option<u16>,
}

impl<'a> Heap<'a> {
    /// Decodes the allocations of the heap whose parsed header is `header`.
    ///
    /// # Panics
    ///
    /// Panics if a fixture allocation is empty, out of bounds, or overlaps another allocation,
    /// or if the metadata fails the fixture's structural assertions.
    pub fn new(bytes: &[u8], address: u64, header: &'a FractalHeapHeader) -> Self {
        let at = usize::try_from(address).unwrap();
        let mut heap = Self {
            header,
            manager: None,
            allocations: vec![Allocation::new(
                bytes,
                address,
                match header.filtering {
                    FractalHeapFiltering::Unfiltered => u64::try_from(
                        FractalHeapHeader::serialized_size(OffsetWidth::Eight, LengthWidth::Eight),
                    )
                    .unwrap(),
                    FractalHeapFiltering::Filtered { .. } => {
                        fractal_heap::encoded_header_len(bytes, at)
                    }
                },
                AllocationKind::Header,
            )],
            huge_index_depth: None,
        };
        heap.managed(bytes, address);
        heap.huge(bytes);
        let manager = heap.header.managed_block_free_space_manager_address;
        if !manager.is_undefined(OffsetWidth::Eight) {
            let at = usize::try_from(manager.get()).unwrap();
            let widths = FormatWidths::from_sizes(8, 8).unwrap();
            let frame = FreeSpaceManagerHeaderFrame::parse(widths, &bytes[at..]).unwrap();
            heap.push(
                bytes,
                manager.get(),
                format::free_space_manager_header_len(widths),
                AllocationKind::ManagerHeader,
            );
            if let DecodedRelativeAddress::Defined(list) = frame.section_list_addr() {
                heap.push(
                    bytes,
                    list.get(),
                    frame.section_list_allocated(),
                    AllocationKind::ManagerSectionList,
                );
            } else {
                assert_eq!(frame.section_list_allocated(), 0);
            }
            heap.manager = Some(frame);
        }
        heap.allocations
            .sort_unstable_by_key(|allocation| allocation.range.start);
        for pair in heap.allocations.windows(2) {
            assert!(
                pair[0].range.end <= pair[1].range.start,
                "overlapping heap allocations"
            );
        }
        heap
    }

    /// Returns each allocation as its base-relative address and allocated length.
    pub fn extents(&self) -> impl ExactSizeIterator<Item = (u64, u64)> + '_ {
        self.allocations.iter().map(Allocation::extent)
    }

    fn push(&mut self, bytes: &[u8], address: u64, length: u64, kind: AllocationKind) {
        self.allocations
            .push(Allocation::new(bytes, address, length, kind));
    }

    fn managed(&mut self, bytes: &[u8], address: u64) {
        let root = self.header.root_block_address;
        if root.is_undefined(OffsetWidth::Eight) {
            assert_eq!(self.header.allocated_managed_space, 0);
            assert_eq!(self.header.managed_objects_count, 0);
            return;
        }
        assert!(self.header.starting_block_size.is_power_of_two());
        assert!(self.header.max_direct_block_size.is_power_of_two());
        assert!(self.header.max_direct_block_size >= self.header.starting_block_size);
        assert!(self.header.table_width.is_power_of_two());
        assert!((1..=64).contains(&self.header.max_heap_size));
        if self.header.current_rows_in_root_indirect_block == 0 {
            let size = match self.header.filtering {
                FractalHeapFiltering::Unfiltered => self.header.starting_block_size,
                FractalHeapFiltering::Filtered {
                    root_direct_block_size,
                    ..
                } => root_direct_block_size,
            };
            self.push(bytes, root.get(), size, AllocationKind::DirectBlock);
            if matches!(self.header.filtering, FractalHeapFiltering::Unfiltered) {
                self.block_prefix(
                    bytes,
                    root.get(),
                    fractal_heap::DIRECT_BLOCK_SIGNATURE,
                    address,
                    0,
                );
            }
            return;
        }
        self.indirect(
            bytes,
            address,
            root.get(),
            self.header.current_rows_in_root_indirect_block,
            0,
        );
    }

    // The doubling-table rows and filtered entry widths are defined in section
    // `subsec_fmt4_infra_fractalheap`, version 4.0.
    fn indirect(&mut self, bytes: &[u8], owner: u64, address: u64, rows: u16, heap_offset: u64) {
        assert!(rows > 0);
        assert!(
            !self
                .allocations
                .iter()
                .any(|allocation| allocation.extent().0 == address),
            "repeated heap block at {address}"
        );
        let width = u64::from(self.header.table_width);
        let direct_rows = self
            .header
            .max_direct_block_size
            .trailing_zeros()
            .checked_sub(self.header.starting_block_size.trailing_zeros())
            .unwrap()
            .checked_add(2)
            .unwrap();
        let filtered = matches!(self.header.filtering, FractalHeapFiltering::Filtered { .. });
        let direct_entries = u64::from(rows)
            .min(u64::from(direct_rows))
            .checked_mul(width)
            .unwrap();
        let entries = u64::from(rows).checked_mul(width).unwrap();
        let offset_width = u64::from(self.header.max_heap_size).div_ceil(8);
        let prefix_len = u64::try_from(fractal_heap::DIRECT_BLOCK_OWNER_AT)
            .unwrap()
            .checked_add(u64::from(OffsetWidth::Eight.get()))
            .unwrap()
            .checked_add(offset_width)
            .unwrap();
        let len = prefix_len
            .checked_add(entries.checked_mul(8).unwrap())
            .unwrap()
            .checked_add(if filtered {
                direct_entries
                    .checked_mul(u64::from(LengthWidth::Eight.get()) + FILTER_MASK_LEN)
                    .unwrap()
            } else {
                0
            })
            .unwrap()
            .checked_add(u64::try_from(checksum::CHECKSUM).unwrap())
            .unwrap();
        self.push(bytes, address, len, AllocationKind::IndirectBlock);
        self.block_prefix(
            bytes,
            address,
            fractal_heap::INDIRECT_BLOCK_SIGNATURE,
            owner,
            heap_offset,
        );
        let mut cursor = usize::try_from(address.checked_add(prefix_len).unwrap()).unwrap();
        let mut row_offset = 0u64;
        for row in 0..u32::from(rows) {
            let block_size = self
                .header
                .starting_block_size
                .checked_mul(1u64.checked_shl(row.saturating_sub(1)).unwrap())
                .unwrap();
            for column in 0..width {
                let child = read_integer(bytes, &mut cursor, 8);
                let size = if filtered && row < direct_rows {
                    let size = read_integer(bytes, &mut cursor, 8);
                    read_integer(
                        bytes,
                        &mut cursor,
                        usize::try_from(FILTER_MASK_LEN).unwrap(),
                    );
                    size
                } else {
                    block_size
                };
                if child == u64::MAX {
                    continue;
                }
                let child_offset = heap_offset
                    .checked_add(row_offset)
                    .unwrap()
                    .checked_add(column.checked_mul(block_size).unwrap())
                    .unwrap();
                if row < direct_rows {
                    self.push(bytes, child, size, AllocationKind::DirectBlock);
                    if !filtered {
                        self.block_prefix(
                            bytes,
                            child,
                            fractal_heap::DIRECT_BLOCK_SIGNATURE,
                            owner,
                            child_offset,
                        );
                    }
                } else {
                    let first_row_bits = self
                        .header
                        .starting_block_size
                        .trailing_zeros()
                        .checked_add(width.trailing_zeros())
                        .unwrap();
                    let child_rows = block_size
                        .trailing_zeros()
                        .checked_sub(first_row_bits)
                        .unwrap()
                        .checked_add(1)
                        .unwrap();
                    assert!(child_rows < u32::from(rows));
                    self.indirect(
                        bytes,
                        owner,
                        child,
                        u16::try_from(child_rows).unwrap(),
                        child_offset,
                    );
                }
            }
            row_offset = row_offset
                .checked_add(width.checked_mul(block_size).unwrap())
                .unwrap();
        }
        assert_eq!(
            u64::try_from(cursor)
                .unwrap()
                .checked_add(u64::try_from(checksum::CHECKSUM).unwrap())
                .unwrap(),
            address.checked_add(len).unwrap()
        );
    }

    fn block_prefix(
        &self,
        bytes: &[u8],
        address: u64,
        signature: &[u8; 4],
        owner: u64,
        offset: u64,
    ) {
        let allocation = self
            .allocations
            .iter()
            .find(|allocation| allocation.extent().0 == address)
            .unwrap();
        let bytes = &bytes[allocation.range.clone()];
        let mut cursor = 0usize;
        let end = cursor.checked_add(signature.len()).unwrap();
        assert_eq!(&bytes[cursor..end], signature);
        cursor = end;
        assert_eq!(
            read_integer(bytes, &mut cursor, 1),
            u64::from(fractal_heap::BLOCK_VERSION)
        );
        assert_eq!(read_integer(bytes, &mut cursor, 8), owner);
        assert_eq!(
            read_integer(
                bytes,
                &mut cursor,
                usize::from(self.header.max_heap_size).div_ceil(8)
            ),
            offset
        );
    }

    fn huge(&mut self, bytes: &[u8]) {
        let address = self.header.btree_huge_objects_address;
        if address.is_undefined(OffsetWidth::Eight) {
            assert_eq!(self.header.huge_objects_count, 0);
            return;
        }
        let tree = BTreeV2Header::parse_at(
            bytes,
            usize::try_from(address.get()).unwrap(),
            FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: LengthWidth::Eight,
            },
        )
        .unwrap();
        let layout = HugeRecordLayout::new(self.header, &tree);
        self.push(
            bytes,
            address.get(),
            u64::try_from(format::btree_v2_header_size(
                OffsetWidth::Eight,
                LengthWidth::Eight,
            ))
            .unwrap(),
            AllocationKind::HugeIndex,
        );
        self.huge_index_depth = Some(tree.depth);
        let nodes = BTreeV2Layout::new(&tree, OffsetWidth::Eight).unwrap();
        let mut records = Vec::new();
        self.huge_node(bytes, tree.node_size, nodes.root().unwrap(), &mut records);
        assert_eq!(
            u64::try_from(records.len()).unwrap(),
            self.header.huge_objects_count
        );
        assert_eq!(tree.total_records, self.header.huge_objects_count);
        let mut total = 0u64;
        for record in records {
            let (address, length, decoded_size) = layout.read(&record.data);
            self.allocations.push(Allocation::new(
                bytes,
                address,
                length,
                AllocationKind::HugeObject,
            ));
            total = total.checked_add(decoded_size).unwrap();
        }
        assert_eq!(total, self.header.huge_objects_size);
    }

    fn huge_node(
        &mut self,
        bytes: &[u8],
        node_size: u32,
        node: BTreeV2Node<'_>,
        records: &mut Vec<BTreeV2Record>,
    ) {
        let address = node.address().get();
        assert!(
            !self
                .allocations
                .iter()
                .any(|allocation| allocation.extent().0 == address),
            "repeated huge-index node at {address}"
        );
        let allocation = Allocation::new(
            bytes,
            address,
            u64::from(node_size),
            AllocationKind::HugeIndex,
        );
        let view = node.parse(&bytes[allocation.range.clone()]).unwrap();
        self.allocations.push(allocation);
        for index in 0..=view.record_count() {
            if let Some(child) = view.child(index).unwrap() {
                self.huge_node(bytes, node_size, child, records);
            }
            if index < view.record_count() {
                records.push(BTreeV2Record {
                    data: view.record(index).unwrap().to_vec(),
                });
            }
        }
    }
}

/// The four huge-object record layouts of version 2 B-trees.
///
/// Their field order is defined in "Version 2 B-trees" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
#[derive(Clone, Copy)]
enum HugeRecordLayout {
    Direct,
    FilteredDirect { allowed_mask: u32 },
    FilteredIndirect { allowed_mask: u32 },
    Indirect,
}

impl HugeRecordLayout {
    fn new(heap: &FractalHeapHeader, tree: &BTreeV2Header) -> Self {
        let layout = match &heap.filtering {
            FractalHeapFiltering::Unfiltered => {
                if heap.heap_id_length >= HUGE_DIRECT_ID_LEN {
                    Self::Direct
                } else {
                    Self::Indirect
                }
            }
            FractalHeapFiltering::Filtered { pipeline, .. } => {
                let count = pipeline.filters().len();
                assert!(count <= u32::BITS as usize);
                let allowed_mask = u32::try_from((1_u64 << count) - 1).unwrap();
                if heap.heap_id_length >= HUGE_FILTERED_DIRECT_ID_LEN {
                    Self::FilteredDirect { allowed_mask }
                } else {
                    Self::FilteredIndirect { allowed_mask }
                }
            }
        };
        let (tree_type, record_size) = match layout {
            Self::Direct => (format::BTREE_V2_HUGE_OBJECT_DIRECT, HUGE_RECORD_LEN),
            Self::FilteredDirect { .. } => (
                format::BTREE_V2_FILTERED_HUGE_OBJECT_DIRECT,
                HUGE_FILTERED_RECORD_LEN,
            ),
            Self::FilteredIndirect { .. } => (
                format::BTREE_V2_FILTERED_HUGE_OBJECT,
                HUGE_FILTERED_RECORD_LEN + 8,
            ),
            Self::Indirect => (format::BTREE_V2_HUGE_OBJECT, HUGE_RECORD_LEN + 8),
        };
        assert_eq!(tree.tree_type, tree_type);
        assert_eq!(tree.record_size, record_size);
        layout
    }

    /// Returns the payload address, encoded size, and decoded size from one huge-object record.
    ///
    /// # Panics
    ///
    /// Panics if a payload field is truncated, the address is undefined, either size is zero, or the
    /// filter mask or sizes violate the fixture's assertions.
    fn read(self, bytes: &[u8]) -> (u64, u64, u64) {
        let mut cursor = 0;
        let address = read_integer(bytes, &mut cursor, 8);
        let encoded = read_integer(bytes, &mut cursor, 8);
        assert_ne!(address, u64::MAX);
        assert_ne!(encoded, 0);
        let decoded = match self {
            Self::Direct | Self::Indirect => encoded,
            Self::FilteredDirect { allowed_mask } | Self::FilteredIndirect { allowed_mask } => {
                let mask = u32::try_from(read_integer(
                    bytes,
                    &mut cursor,
                    usize::try_from(FILTER_MASK_LEN).unwrap(),
                ))
                .unwrap();
                let decoded = read_integer(bytes, &mut cursor, 8);
                assert_eq!(mask & !allowed_mask, 0);
                assert_ne!(decoded, 0);
                if mask == allowed_mask {
                    assert_eq!(encoded, decoded);
                }
                decoded
            }
        };
        (address, encoded, decoded)
    }
}

/// A nonempty allocated range within the fixture bytes and its page class.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Allocation {
    range: Range<usize>,
    class: AllocationClass,
    kind: AllocationKind,
}

impl Allocation {
    fn new(bytes: &[u8], address: u64, length: u64, kind: AllocationKind) -> Self {
        assert_ne!(length, 0, "empty allocation at {address}");
        let end = address.checked_add(length).unwrap();
        let range = usize::try_from(address).unwrap()..usize::try_from(end).unwrap();
        assert!(
            range.end <= bytes.len(),
            "allocation at {address} ends beyond the file"
        );
        let class = match kind {
            AllocationKind::HugeObject => AllocationClass::RawData,
            AllocationKind::DirectBlock
            | AllocationKind::Header
            | AllocationKind::HugeIndex
            | AllocationKind::IndirectBlock
            | AllocationKind::ManagerHeader
            | AllocationKind::ManagerSectionList => AllocationClass::Metadata,
        };
        Self { range, class, kind }
    }

    /// Returns the heap structure or payload stored in this allocation.
    pub fn kind(&self) -> AllocationKind {
        self.kind
    }

    /// Returns the base-relative address and allocated length.
    ///
    /// # Panics
    ///
    /// Panics if the address or the length exceeds [`u64::MAX`].
    pub fn extent(&self) -> (u64, u64) {
        (
            u64::try_from(self.range.start).unwrap(),
            u64::try_from(self.range.len()).unwrap(),
        )
    }

    /// Returns the allocation's physical range using `file`'s effective address base.
    ///
    /// # Panics
    ///
    /// Panics if an endpoint cannot be converted or the allocation extends beyond `file`.
    pub fn physical_extent(&self, file: &File) -> AddressRange<PhysicalAddress> {
        let (address, length) = self.extent();
        let range = AddressRange::new(
            file.resolve_address(RelativeAddress::new(address)).unwrap(),
            length,
        )
        .unwrap();
        assert_eq!(
            range.end(),
            file.resolve_address(RelativeAddress::new(u64::try_from(self.range.end).unwrap()))
                .unwrap()
        );
        assert!(range.end().get() <= file.file_size());
        range
    }

    /// Returns the page class for the allocated structure or payload.
    pub fn class(&self) -> AllocationClass {
        self.class
    }
}

/// The heap structure or payload stored in an allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationKind {
    /// A managed direct block at its stored size.
    DirectBlock,
    /// The fractal heap header.
    Header,
    /// A huge-object index header or node.
    HugeIndex,
    /// A separately allocated huge-object payload.
    HugeObject,
    /// A managed indirect block.
    IndirectBlock,
    /// The internal free-space manager header.
    ManagerHeader,
    /// The complete internal section-list allocation, including reserved capacity.
    ManagerSectionList,
}

/// The page class for a heap allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocationClass {
    /// Heap blocks, index metadata, and internal free-space manager allocations.
    Metadata,
    /// Separately allocated huge-object payloads.
    RawData,
}

/// Decodes a heap header and returns its allocations in address order.
///
/// Uses the fixture coordinates and widths of [`Heap::new`].
///
/// # Panics
///
/// Panics if the header cannot be parsed or [`Heap::new`] fails a fixture assertion.
pub fn allocations(bytes: &[u8], address: u64) -> Vec<Allocation> {
    let header = FractalHeapHeader::parse_at(
        bytes,
        usize::try_from(address).unwrap(),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap();
    Heap::new(bytes, address, &header).allocations
}

fn read_integer(bytes: &[u8], cursor: &mut usize, width: usize) -> u64 {
    assert!((1..=8).contains(&width));
    let end = cursor.checked_add(width).unwrap();
    let mut encoded = [0; 8];
    encoded
        .get_mut(..width)
        .unwrap()
        .copy_from_slice(&bytes[*cursor..end]);
    *cursor = end;
    u64::from_le_bytes(encoded)
}

/// The size in bytes of a filtered direct block's filter mask.
///
/// Defined in "Fractal Heap" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
const FILTER_MASK_LEN: u64 = 4;

/// The byte length of an unfiltered direct huge-object index record for eight-byte widths.
///
/// Defined in "Version 2 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
const HUGE_RECORD_LEN: u16 = 16;
/// The byte length of a filtered direct huge-object index record for eight-byte widths.
///
/// Defined in "Version 2 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
const HUGE_FILTERED_RECORD_LEN: u16 = HUGE_RECORD_LEN + FILTER_MASK_LEN as u16 + 8;
/// The minimum ID length for direct unfiltered huge objects with eight-byte widths.
///
/// The version/type byte precedes the payload fields in "Fractal Heap" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
const HUGE_DIRECT_ID_LEN: u16 = 1 + HUGE_RECORD_LEN;
/// The minimum ID length for direct filtered huge objects with eight-byte widths.
///
/// The version/type byte precedes the payload fields in "Fractal Heap" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
const HUGE_FILTERED_DIRECT_ID_LEN: u16 = 1 + HUGE_FILTERED_RECORD_LEN;
