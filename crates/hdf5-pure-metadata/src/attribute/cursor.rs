use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{FormatError, MessageType, PhysicalAddress, RelativeAddress};
use hdf5_pure_format::__private::{
    self as format, AccessMode, AttributeContext, AttributeInfoMessage,
    BTREE_V2_ATTRIBUTE_CREATION_ORDER, BTREE_V2_ATTRIBUTE_NAME, BTreeV2Header, BTreeV2Layout,
    BorrowedBody, DecodePrefix as _, DenseAttributeRecord, DenseAttributeRecordContext,
    DenseAttributeTarget, FHEAP_ID_LEN, FormatWidths, FractalHeapHeader, FractalHeapIdKind,
    FractalHeapIdLayout, Narrow as _, SharedResolver, SohmTable,
};

use super::read::{self, StoredAttribute};
use crate::btree_v2::{BTreeV2Cursor, BTreeV2ReadPolicy, BTreeV2Source};
use crate::fractal_heap::{self, HeapObjectState, HeapSource};
use crate::shared_message::{SharedMessageCache, SourceResolver, StoredResolver};
use crate::sohm;
use crate::view::{PhysicalView, StoredBytes};

/// Selects the iteration order of a [`DenseAttributeCursor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseAttributeOrder {
    /// Orders attributes by creation index, reading the creation-order index when `indexed` is
    /// true.
    CreationOrder {
        /// Whether to iterate the version 2 B-tree creation-order index directly.
        indexed: bool,
    },
    /// Orders attributes by managed heap offset, followed by tiny, huge, and shared entries.
    StorageOffset,
}

/// Iterates over dense attributes from a fractal heap and version 2 B-tree index in either
/// direction.
#[derive(Debug)]
pub struct DenseAttributeCursor {
    heap: HeapObjectState,
    id_layout: FractalHeapIdLayout,
    widths: FormatWidths,
    access_mode: AccessMode,
    heap_id_len: usize,
    heap_ids: Vec<u8>,
    entries: Vec<DenseAttributeEntry>,
    front: usize,
    back: usize,
    tracks_creation_order: bool,
    shared_cache: SharedMessageCache,
}

impl DenseAttributeCursor {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn open(
        source: &dyn ReadAt<RelativeAddress>,
        access_mode: AccessMode,
        widths: FormatWidths,
        attr_info: &AttributeInfoMessage,
        heap_address: RelativeAddress,
        order: DenseAttributeOrder,
    ) -> Result<Self, FormatError> {
        let (btree_address, expected_tree_type) = select_index(attr_info, order)?;
        let heap_source = HeapSource::new(source);
        let (heap_header, _) =
            fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
        let btree_header =
            BTreeV2Header::parse_from_source(&BTreeV2Source::new(source), btree_address, widths)?;
        Self::load(
            IndexSource::Streaming(source),
            access_mode,
            widths,
            heap_header,
            heap_address,
            &btree_header,
            expected_tree_type,
            order,
            tracks_creation_order(attr_info, order),
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn open_from_bytes(
        source: StoredBytes<'_>,
        access_mode: AccessMode,
        widths: FormatWidths,
        attr_info: &AttributeInfoMessage,
        heap_address: RelativeAddress,
        order: DenseAttributeOrder,
    ) -> Result<Self, FormatError> {
        let (btree_address, expected_tree_type) = select_index(attr_info, order)?;
        let heap_source = HeapSource::resident(source);
        let (heap_header, _) =
            fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
        let btree_header = BTreeV2Header::parse_at(
            source.metadata_frame().bytes(),
            btree_address.get().to_usize()?,
            widths,
        )?;
        Self::load(
            IndexSource::Resident(source),
            access_mode,
            widths,
            heap_header,
            heap_address,
            &btree_header,
            expected_tree_type,
            order,
            tracks_creation_order(attr_info, order),
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_attribute(
        &mut self,
        source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        sohm: Option<&SohmTable>,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        self.step_streaming(source, sohm, CursorDirection::Front)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_back_attribute(
        &mut self,
        source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        sohm: Option<&SohmTable>,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        self.step_streaming(source, sohm, CursorDirection::Back)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_attribute_from_bytes(
        &mut self,
        source: StoredBytes<'_>,
        sohm: Option<&SohmTable>,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        self.step_resident(source, sohm, CursorDirection::Front)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense attribute cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_back_attribute_from_bytes(
        &mut self,
        source: StoredBytes<'_>,
        sohm: Option<&SohmTable>,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        self.step_resident(source, sohm, CursorDirection::Back)
    }

    pub fn len(&self) -> usize {
        self.back - self.front
    }

    pub fn is_empty(&self) -> bool {
        self.front == self.back
    }

    fn load(
        index_source: IndexSource<'_>,
        access_mode: AccessMode,
        widths: FormatWidths,
        heap_header: FractalHeapHeader,
        heap_address: RelativeAddress,
        btree_header: &BTreeV2Header,
        expected_tree_type: u8,
        order: DenseAttributeOrder,
        tracks_creation_order: bool,
    ) -> Result<Self, FormatError> {
        if btree_header.tree_type != expected_tree_type {
            return Err(FormatError::InvalidBTreeNodeType(btree_header.tree_type));
        }
        let record_context =
            DenseAttributeRecordContext::new(btree_header.tree_type, heap_header.heap_id_length)?;
        if usize::from(btree_header.record_size) < record_context.record_size() {
            return Err(FormatError::UnexpectedEof {
                expected: record_context.record_size(),
                available: usize::from(btree_header.record_size),
            });
        }
        let layout = BTreeV2Layout::for_collection(btree_header, widths.offsets)?;
        let mut btree = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ClampedNodeSize);
        let id_layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
        let heap_id_len = usize::from(record_context.heap_id_length());

        let mut heap_ids = Vec::new();
        let entries = match order {
            DenseAttributeOrder::StorageOffset => {
                let mut keyed = Vec::new();
                let mut record_index = 0u64;
                while let Some(raw_record) = index_source.peek_record(&mut btree)? {
                    let record = DenseAttributeRecord::decode_prefix(raw_record, record_context)?
                        .into_value();
                    let entry = build_entry(record, record_index, tracks_creation_order)?;
                    let sort_key = storage_sort_key(record, &id_layout, record_index)?;
                    append_heap_id(&mut heap_ids, raw_record, heap_id_len)?;
                    keyed.push((sort_key, entry));
                    btree.advance();
                    record_index += 1;
                }
                keyed.sort_unstable_by_key(|&(sort_key, entry)| (sort_key, entry.id_index));
                keyed.into_iter().map(|(_, entry)| entry).collect()
            }
            DenseAttributeOrder::CreationOrder { indexed } => {
                let mut entries = Vec::new();
                let mut record_index = 0u64;
                while let Some(raw_record) = index_source.peek_record(&mut btree)? {
                    let record = DenseAttributeRecord::decode_prefix(raw_record, record_context)?
                        .into_value();
                    let entry = build_entry(record, record_index, tracks_creation_order)?;
                    append_heap_id(&mut heap_ids, raw_record, heap_id_len)?;
                    entries.push(entry);
                    btree.advance();
                    record_index += 1;
                }
                if !indexed {
                    entries.sort_unstable_by_key(|entry| (entry.creation_order, entry.id_index));
                }
                entries
            }
        };

        let back = entries.len();
        let heap = HeapObjectState::new(heap_header, heap_address, access_mode, widths)
            .with_direct_block_cache();
        Ok(Self {
            heap,
            id_layout,
            widths,
            access_mode,
            heap_id_len,
            heap_ids,
            entries,
            front: 0,
            back,
            tracks_creation_order,
            shared_cache: SharedMessageCache::new(),
        })
    }

    fn step_streaming(
        &mut self,
        source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
        sohm: Option<&SohmTable>,
        direction: CursorDirection,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let stored = source.stored();
        let access_mode = self.access_mode;
        let widths = self.widths;
        self.step_with(
            direction,
            &HeapSource::new(&stored),
            |shared_id| {
                sohm::read_heap_message_from_source(
                    &stored,
                    access_mode,
                    sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                    MessageType::ATTRIBUTE,
                    shared_id,
                    widths,
                )
            },
            SourceResolver::new(source, access_mode, sohm),
        )
    }

    fn step_resident(
        &mut self,
        source: StoredBytes<'_>,
        sohm: Option<&SohmTable>,
        direction: CursorDirection,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let access_mode = self.access_mode;
        let widths = self.widths;
        self.step_with(
            direction,
            &HeapSource::resident(source),
            |shared_id| {
                sohm::read_heap_message(
                    source,
                    access_mode,
                    sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                    MessageType::ATTRIBUTE,
                    shared_id,
                    widths,
                )
            },
            StoredResolver::new(source, access_mode, widths, sohm),
        )
    }

    fn step_with(
        &mut self,
        direction: CursorDirection,
        heap_source: &HeapSource<'_>,
        read_shared: impl FnOnce(&[u8; FHEAP_ID_LEN]) -> Result<Vec<u8>, FormatError>,
        inner_resolver: impl SharedResolver,
    ) -> Result<Option<StoredAttribute>, FormatError> {
        let Some(entry) = self.peek_entry(direction) else {
            return Ok(None);
        };
        let heap_id_bytes = heap_id_slice(&self.heap_ids, self.heap_id_len, entry.id_index)?;
        let attr_data = if entry.shared {
            read_shared(&parse_shared_id(heap_id_bytes)?)?
        } else {
            let id = self.id_layout.parse(heap_id_bytes)?;
            self.heap.read(heap_source, id)?
        };
        let resolver = self.shared_cache.resolver(inner_resolver);
        let message = read::decode_attribute(
            BorrowedBody::exact_object(&attr_data),
            AttributeContext::new(self.widths, &resolver),
        )?;
        self.advance(direction);
        Ok(Some(StoredAttribute {
            message,
            creation_index: self.tracks_creation_order.then_some(entry.creation_order),
        }))
    }

    fn peek_entry(&self, direction: CursorDirection) -> Option<DenseAttributeEntry> {
        if self.front == self.back {
            return None;
        }
        let index = match direction {
            CursorDirection::Front => self.front,
            CursorDirection::Back => self.back - 1,
        };
        self.entries.get(index).copied()
    }

    fn advance(&mut self, direction: CursorDirection) {
        debug_assert!(self.front < self.back);
        match direction {
            CursorDirection::Front => self.front += 1,
            CursorDirection::Back => self.back -= 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DenseAttributeEntry {
    id_index: u32,
    creation_order: u16,
    shared: bool,
}

const _: () = assert!(size_of::<DenseAttributeEntry>() == 8);

#[derive(Clone, Copy)]
enum CursorDirection {
    Back,
    Front,
}

#[derive(Clone, Copy)]
enum IndexSource<'a> {
    Resident(StoredBytes<'a>),
    Streaming(&'a dyn ReadAt<RelativeAddress>),
}

impl IndexSource<'_> {
    fn peek_record<'cursor>(
        &self,
        cursor: &'cursor mut BTreeV2Cursor,
    ) -> Result<Option<&'cursor [u8]>, FormatError> {
        match *self {
            Self::Resident(source) => cursor.peek_record_from_bytes(source),
            Self::Streaming(source) => cursor.peek_record(&BTreeV2Source::new(source)),
        }
    }
}

fn select_index(
    attr_info: &AttributeInfoMessage,
    order: DenseAttributeOrder,
) -> Result<(RelativeAddress, u8), FormatError> {
    match order {
        DenseAttributeOrder::StorageOffset
        | DenseAttributeOrder::CreationOrder { indexed: false } => {
            let address = attr_info
                .btree_name_index_address()
                .ok_or(FormatError::MissingDenseAttributeNameIndex)?;
            Ok((address, BTREE_V2_ATTRIBUTE_NAME))
        }
        DenseAttributeOrder::CreationOrder { indexed: true } => {
            let address = attr_info
                .creation_order_index()
                .defined_address()
                .ok_or(FormatError::MissingDenseAttributeCreationOrderIndex)?;
            Ok((address, BTREE_V2_ATTRIBUTE_CREATION_ORDER))
        }
    }
}

fn tracks_creation_order(attr_info: &AttributeInfoMessage, order: DenseAttributeOrder) -> bool {
    matches!(order, DenseAttributeOrder::CreationOrder { .. })
        || attr_info.max_creation_index().is_some()
}

fn build_entry(
    record: DenseAttributeRecord<'_>,
    record_index: u64,
    tracks_creation_order: bool,
) -> Result<DenseAttributeEntry, FormatError> {
    let id_index = record_index.narrow::<u32>()?;
    let creation_order = if tracks_creation_order {
        u16::try_from(record.creation_order()).map_err(|_error| {
            FormatError::AttributeCreationOrderOutOfRange(record.creation_order())
        })?
    } else {
        0
    };
    Ok(DenseAttributeEntry {
        id_index,
        creation_order,
        shared: record.flags().is_shared(),
    })
}

fn storage_sort_key(
    record: DenseAttributeRecord<'_>,
    id_layout: &FractalHeapIdLayout,
    record_index: u64,
) -> Result<(u8, u64), FormatError> {
    Ok(match record.target(id_layout)? {
        DenseAttributeTarget::Private(private_id) => match private_id.id().kind() {
            FractalHeapIdKind::Managed { heap_offset, .. } => (TIER_MANAGED, heap_offset),
            FractalHeapIdKind::Tiny { .. } => (TIER_TINY, record_index),
            FractalHeapIdKind::Huge(_) => (TIER_HUGE, record_index),
        },
        DenseAttributeTarget::Shared(_) => (TIER_SHARED, record_index),
    })
}

// "Version 2 B-trees" of the format specification, version 4.0, places the heap ID at byte 0 of
// type 8 and type 9 dense attribute records.
fn append_heap_id(
    heap_ids: &mut Vec<u8>,
    raw_record: &[u8],
    heap_id_len: usize,
) -> Result<(), FormatError> {
    let heap_id = raw_record
        .get(..heap_id_len)
        .ok_or(FormatError::UnexpectedEof {
            expected: heap_id_len,
            available: raw_record.len(),
        })?;
    heap_ids.extend_from_slice(heap_id);
    Ok(())
}

fn parse_shared_id(bytes: &[u8]) -> Result<[u8; FHEAP_ID_LEN], FormatError> {
    bytes
        .try_into()
        .map_err(|_error| FormatError::InvalidFractalHeapIdLength {
            expected: FHEAP_ID_LEN,
            actual: bytes.len(),
        })
}

fn heap_id_slice(heap_ids: &[u8], heap_id_len: usize, id_index: u32) -> Result<&[u8], FormatError> {
    let id_len = heap_id_len.to_u64();
    let start = u64::from(id_index)
        .checked_mul(id_len)
        .ok_or(FormatError::OffsetOverflow {
            offset: u64::from(id_index),
            length: id_len,
        })?;
    let range = format::slice_range(start, id_len)?;
    heap_ids.get(range).ok_or_else(|| {
        FormatError::Internal(String::from(
            "dense attribute cursor heap ID index out of bounds",
        ))
    })
}

const TIER_MANAGED: u8 = 0;
const TIER_TINY: u8 = 1;
const TIER_HUGE: u8 = 2;
const TIER_SHARED: u8 = 3;

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::{BaseAddressExt as _, FileRegion};
    use hdf5_pure_core::{
        BaseAddress, Dataspace, Datatype, DecodedRelativeAddress, FixedPointType,
        FloatingPointType, OffsetWidth, RelativeAddress,
    };
    use hdf5_pure_format::__private::{
        AttributeCreationOrderIndex, AttributeMessage, BTreeV2Header, DatatypeLocation,
        DenseAttrCreationOrder, FractalHeapBlock, FractalHeapBlockLayout, MessageFlags,
        SohmIndexHeader, SohmIndexKind, SohmTable,
    };
    use rstest::rstest;
    use test_util::attribute as test_attr;
    use test_util::btree::v2 as test_btree;
    use test_util::checksum;
    use test_util::dataspace as test_dataspace;
    use test_util::datatype as test_datatype;
    use test_util::fractal_heap as test_heap;
    use test_util::object_header::{Message, MessageType as RecordType, v2};
    use test_util::widths::Widths;
    use test_util_io::{
        CorruptOnceReadAt, CountingReadAt, FailRule, FailingReadAt, NonResidentBytes,
        ObservedReadAt,
    };

    use super::*;
    use crate::address::{AddressMap, ImageFormat};
    use crate::view::{PhysicalBytes, PhysicalView};

    #[rstest]
    #[case::storage_offset(DenseAttributeOrder::StorageOffset)]
    #[case::creation_order_indexed(DenseAttributeOrder::CreationOrder { indexed: true })]
    #[case::creation_order_unindexed(DenseAttributeOrder::CreationOrder { indexed: false })]
    fn dense_attribute_cursor_walks_multilevel_indexes_and_caches_direct_blocks(
        #[case] order: DenseAttributeOrder,
        #[values(0, 512)] base: u64,
        #[values(false, true)] resident: bool,
    ) {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<DenseAttributeCursor>();

        let count = 60usize;
        let fixture = build_multilevel_dense_attributes(count, base, true);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let name_btree_header = BTreeV2Header::parse_at(
            &fixture.bytes[base.to_usize().unwrap()..],
            fixture
                .info
                .btree_name_index_address()
                .unwrap()
                .get()
                .to_usize()
                .unwrap(),
            FormatWidths::EIGHT,
        )
        .unwrap();
        let creation_btree_header = BTreeV2Header::parse_at(
            &fixture.bytes[base.to_usize().unwrap()..],
            fixture
                .info
                .creation_order_index()
                .defined_address()
                .unwrap()
                .get()
                .to_usize()
                .unwrap(),
            FormatWidths::EIGHT,
        )
        .unwrap();
        assert!(name_btree_header.depth >= 1);
        assert!(creation_btree_header.depth >= 1);
        assert!(fixture.direct_block_addresses.len() >= 2);

        let observed =
            ObservedReadAt::new(NonResidentBytes::new(&fixture.bytes).with_owned_metadata());
        let physical =
            PhysicalView::with_format(&observed, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let stored_view = physical.stored();
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        let mut cursor = if resident {
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &fixture.info,
                fixture.heap_address,
                order,
            )
            .unwrap()
        } else {
            DenseAttributeCursor::open(
                &stored_view,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &fixture.info,
                fixture.heap_address,
                order,
            )
            .unwrap()
        };
        assert_eq!(cursor.len(), count);
        assert!(!cursor.is_empty());

        if !resident {
            for direct_address in &fixture.direct_block_addresses {
                assert_eq!(observed.reads_at(base + direct_address.get()), 0);
            }
        }

        let mut collected = Vec::with_capacity(count);
        while let Some(attr) = if resident {
            cursor
                .next_attribute_from_bytes(resident_bytes, None)
                .unwrap()
        } else {
            cursor.next_attribute(physical, None).unwrap()
        } {
            collected.push(attr);
            assert_eq!(cursor.len(), count - collected.len());
        }
        assert!(cursor.is_empty());
        assert_eq!(collected.len(), count);

        match order {
            DenseAttributeOrder::CreationOrder { .. } => {
                let observed_orders: Vec<_> = collected
                    .iter()
                    .map(|attr| attr.creation_index.unwrap())
                    .collect();
                let mut expected_orders = fixture.creation_indices.clone();
                expected_orders.sort_unstable();
                assert_eq!(observed_orders, expected_orders);
            }
            DenseAttributeOrder::StorageOffset => {
                let mut names: Vec<_> = collected
                    .iter()
                    .map(|attr| attr.message.name.clone())
                    .collect();
                names.sort();
                let mut expected_names = fixture.names.clone();
                expected_names.sort();
                assert_eq!(names, expected_names);
                if !resident {
                    for direct_address in &fixture.direct_block_addresses {
                        assert_eq!(observed.reads_at(base + direct_address.get()), 1);
                    }
                }
            }
        }
    }

    #[rstest]
    fn dense_attribute_cursor_supports_forward_reverse_and_interleaved_stepping(
        #[values(false, true)] resident: bool,
    ) {
        let count = 12usize;
        let fixture = build_multilevel_dense_attributes(count, 0, true);
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let streaming = NonResidentBytes::new(&fixture.bytes).with_owned_metadata();
        let physical =
            PhysicalView::with_format(&streaming, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let stored_view = physical.stored();
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        let open_cursor = || {
            if resident {
                DenseAttributeCursor::open_from_bytes(
                    resident_bytes,
                    AccessMode::ReadOnly,
                    FormatWidths::EIGHT,
                    &fixture.info,
                    fixture.heap_address,
                    DenseAttributeOrder::CreationOrder { indexed: true },
                )
                .unwrap()
            } else {
                DenseAttributeCursor::open(
                    &stored_view,
                    AccessMode::ReadOnly,
                    FormatWidths::EIGHT,
                    &fixture.info,
                    fixture.heap_address,
                    DenseAttributeOrder::CreationOrder { indexed: true },
                )
                .unwrap()
            }
        };

        let mut forward_cursor = open_cursor();
        let mut forward = Vec::new();
        while let Some(attr) = if resident {
            forward_cursor
                .next_attribute_from_bytes(resident_bytes, None)
                .unwrap()
        } else {
            forward_cursor.next_attribute(physical, None).unwrap()
        } {
            forward.push((attr.message.name, attr.creation_index));
        }
        assert_eq!(forward.len(), count);

        let mut reverse_cursor = open_cursor();
        let mut reverse = Vec::new();
        while let Some(attr) = if resident {
            reverse_cursor
                .next_back_attribute_from_bytes(resident_bytes, None)
                .unwrap()
        } else {
            reverse_cursor.next_back_attribute(physical, None).unwrap()
        } {
            reverse.push((attr.message.name, attr.creation_index));
            assert_eq!(reverse_cursor.len(), count - reverse.len());
        }
        assert!(reverse_cursor.is_empty());
        reverse.reverse();
        assert_eq!(reverse, forward);

        let mut mixed_cursor = open_cursor();
        let mut from_front = Vec::new();
        let mut from_back = Vec::new();
        let mut take_front = true;
        while !mixed_cursor.is_empty() {
            let expected_remaining = mixed_cursor.len() - 1;
            let attr = match (resident, take_front) {
                (true, true) => mixed_cursor
                    .next_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
                    .unwrap(),
                (true, false) => mixed_cursor
                    .next_back_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
                    .unwrap(),
                (false, true) => mixed_cursor
                    .next_attribute(physical, None)
                    .unwrap()
                    .unwrap(),
                (false, false) => mixed_cursor
                    .next_back_attribute(physical, None)
                    .unwrap()
                    .unwrap(),
            };
            assert_eq!(mixed_cursor.len(), expected_remaining);
            if take_front {
                from_front.push((attr.message.name, attr.creation_index));
            } else {
                from_back.push((attr.message.name, attr.creation_index));
            }
            take_front = !take_front;
        }
        assert!(
            if resident {
                mixed_cursor
                    .next_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
            } else {
                mixed_cursor.next_attribute(physical, None).unwrap()
            }
            .is_none()
        );
        assert!(
            if resident {
                mixed_cursor
                    .next_back_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
            } else {
                mixed_cursor.next_back_attribute(physical, None).unwrap()
            }
            .is_none()
        );
        from_back.reverse();
        from_front.extend(from_back);
        assert_eq!(from_front, forward);
    }

    #[test]
    fn dense_attribute_cursor_caches_committed_datatype_across_private_and_shared_attributes() {
        let widths = FormatWidths::EIGHT;
        let committed_dt_addr: u64 = 0x100;
        let dt_header = v2::Header::new()
            .message(Message::new(RecordType::DATATYPE, &test_datatype::f64_le()))
            .build();
        let dt_ref = hdf5_pure_format::__private::write::SharedReference::object_header(
            widths.offsets,
            RelativeAddress::new(committed_dt_addr),
        )
        .unwrap();
        let dt_ref_bytes = hdf5_pure_format::__private::Encode::to_bytes(&dt_ref).unwrap();

        let make_attr = |name: &str, value: f64| {
            test_attr::Attribute::new(
                name,
                &dt_ref_bytes,
                &test_dataspace::scalar(),
                &value.to_le_bytes(),
            )
            .flags(test_attr::Flags::SHARED_DATATYPE)
            .build()
        };
        let first_msg = make_attr("alpha", 1.0);
        let shared_msg = make_attr("beta", 2.0);
        let third_msg = make_attr("gamma", 3.0);

        let fh_addr: u64 = 0x200;
        let dblock_addr: u64 = 0x400;
        let btree_addr: u64 = 0x600;
        let leaf_addr: u64 = 0x700;
        let sohm_fh_addr: u64 = 0x900;
        let sohm_dblock_addr: u64 = 0xB00;

        let fh = test_heap::Header::new(dblock_addr).heap_id_length(8);
        let fh_header = fh.build(Widths::EIGHT);
        let prefix_len = fh.direct_block_prefix_len(Widths::EIGHT);
        let first_id = fh.managed_id(
            u16::try_from(prefix_len).unwrap(),
            u8::try_from(first_msg.len()).unwrap(),
        );
        let third_id = fh.managed_id(
            u16::try_from(prefix_len + first_msg.len()).unwrap(),
            u8::try_from(third_msg.len()).unwrap(),
        );
        let mut objects = Vec::new();
        objects.extend_from_slice(&first_msg);
        objects.extend_from_slice(&third_msg);
        let mut dblock = fh.direct_block(fh_addr, &objects, Widths::EIGHT);
        dblock.resize(256, 0);

        let sohm_fh = test_heap::Header::new(sohm_dblock_addr).heap_id_length(8);
        let sohm_fh_header = sohm_fh.build(Widths::EIGHT);
        let sohm_prefix = sohm_fh.direct_block_prefix_len(Widths::EIGHT);
        let shared_id = sohm_fh.managed_id(
            u16::try_from(sohm_prefix).unwrap(),
            u8::try_from(shared_msg.len()).unwrap(),
        );
        let mut sohm_dblock = sohm_fh.direct_block(sohm_fh_addr, &shared_msg, Widths::EIGHT);
        sohm_dblock.resize(256, 0);

        let mut records = vec![
            test_btree::attribute_name_record(&first_id, 0, 10, checksum::lookup3(b"alpha")),
            test_btree::attribute_name_record(
                &shared_id,
                MessageFlags::SHARED.get(),
                20,
                checksum::lookup3(b"beta"),
            ),
            test_btree::attribute_name_record(&third_id, 0, 30, checksum::lookup3(b"gamma")),
        ];
        records.sort_by_key(|record| test_util::bytes::u32_at(record, 13));
        let index_hdr =
            test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, 17, leaf_addr, 3).build(Widths::EIGHT);
        let leaf = test_btree::leaf(BTREE_V2_ATTRIBUTE_NAME, &records);

        let mut image = vec![0u8; 0xD00];
        image[committed_dt_addr as usize..committed_dt_addr as usize + dt_header.len()]
            .copy_from_slice(&dt_header);
        image[fh_addr as usize..fh_addr as usize + fh_header.len()].copy_from_slice(&fh_header);
        image[dblock_addr as usize..dblock_addr as usize + dblock.len()].copy_from_slice(&dblock);
        image[btree_addr as usize..btree_addr as usize + index_hdr.len()]
            .copy_from_slice(&index_hdr);
        image[leaf_addr as usize..leaf_addr as usize + leaf.len()].copy_from_slice(&leaf);
        image[sohm_fh_addr as usize..sohm_fh_addr as usize + sohm_fh_header.len()]
            .copy_from_slice(&sohm_fh_header);
        image[sohm_dblock_addr as usize..sohm_dblock_addr as usize + sohm_dblock.len()]
            .copy_from_slice(&sohm_dblock);

        let sohm_table = SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
                min_message_size: 0,
                list_max: 0,
                btree_min: 0,
                message_count: 1,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: Some(RelativeAddress::new(sohm_fh_addr)),
            }],
        };
        let info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            Some(31),
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();

        let observed = ObservedReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let physical = PhysicalView::with_format(&observed, ImageFormat::new(widths, addresses));
        let mut cursor = DenseAttributeCursor::open(
            &physical.stored(),
            AccessMode::ReadOnly,
            widths,
            &info,
            RelativeAddress::new(fh_addr),
            DenseAttributeOrder::CreationOrder { indexed: false },
        )
        .unwrap();

        let mut names = Vec::new();
        let first = cursor
            .next_attribute(physical, Some(&sohm_table))
            .unwrap()
            .unwrap();
        assert_eq!(
            first.message.datatype,
            Datatype::FloatingPoint(FloatingPointType::f64())
        );
        names.push((first.message.name, first.creation_index));
        let reads_after_first = observed.reads_at(committed_dt_addr);
        assert!(reads_after_first > 0);

        while let Some(attr) = cursor.next_attribute(physical, Some(&sohm_table)).unwrap() {
            assert_eq!(
                attr.message.datatype,
                Datatype::FloatingPoint(FloatingPointType::f64())
            );
            names.push((attr.message.name, attr.creation_index));
        }
        assert_eq!(
            names,
            vec![
                (String::from("alpha"), Some(10)),
                (String::from("beta"), Some(20)),
                (String::from("gamma"), Some(30)),
            ]
        );
        assert_eq!(observed.reads_at(committed_dt_addr), reads_after_first);
    }

    #[rstest]
    fn dense_attribute_cursor_orders_managed_tiny_huge_and_shared_tiers_in_storage_offset_mode(
        #[values(false, true)] resident: bool,
    ) {
        let widths = FormatWidths::EIGHT;
        let managed_a = test_attr::Attribute::new(
            "m_later",
            &test_datatype::f64_le(),
            &test_dataspace::scalar(),
            &1.0f64.to_le_bytes(),
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let managed_b = test_attr::Attribute::new(
            "m_earlier",
            &test_datatype::f64_le(),
            &test_dataspace::scalar(),
            &2.0f64.to_le_bytes(),
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let tiny_msg = test_attr::Attribute::new(
            "t",
            &test_datatype::fixed_string(1),
            &test_dataspace::scalar(),
            b"T",
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let huge_msg = test_attr::Attribute::new(
            "h_big",
            &test_datatype::fixed_string(32),
            &test_dataspace::scalar(),
            &[b'H'; 32],
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let shared_msg = test_attr::Attribute::new(
            "s_sohm",
            &test_datatype::f64_le(),
            &test_dataspace::scalar(),
            &4.0f64.to_le_bytes(),
        )
        .flags(test_attr::Flags::NONE)
        .build();

        let fh_addr: u64 = 0x100;
        let dblock_addr: u64 = 0x300;
        let huge_obj_addr: u64 = 0x500;
        let btree_addr: u64 = 0x700;
        let leaf_addr: u64 = 0x800;
        let sohm_fh_addr: u64 = 0xA00;
        let sohm_dblock_addr: u64 = 0xC00;

        let heap_id_len: u16 = 64;
        assert!(tiny_msg.len() <= usize::from(heap_id_len) - 2);

        let fh = test_heap::Header::new(dblock_addr)
            .heap_id_length(heap_id_len)
            .huge_object_btree_address(0xD00);
        let fh_header = fh.build(Widths::EIGHT);
        let prefix_len = fh.direct_block_prefix_len(Widths::EIGHT);
        let earlier_id = fh.managed_id(
            u16::try_from(prefix_len).unwrap(),
            u8::try_from(managed_b.len()).unwrap(),
        );
        let later_id = fh.managed_id(
            u16::try_from(prefix_len + managed_b.len()).unwrap(),
            u8::try_from(managed_a.len()).unwrap(),
        );
        let tiny_id = test_heap::TinyId::new(heap_id_len, &tiny_msg)
            .unwrap()
            .build();
        let huge_id = fh.encode_direct_huge_id(huge_obj_addr, huge_msg.len() as u64, Widths::EIGHT);

        let mut objects = Vec::new();
        objects.extend_from_slice(&managed_b);
        objects.extend_from_slice(&managed_a);
        let mut dblock = fh.direct_block(fh_addr, &objects, Widths::EIGHT);
        dblock.resize(256, 0);

        let record_size = heap_id_len + 9;
        let records = vec![
            test_btree::attribute_name_record(&huge_id, 0, 3, checksum::lookup3(b"h_big")),
            test_btree::attribute_name_record(&tiny_id, 0, 2, checksum::lookup3(b"t")),
            test_btree::attribute_name_record(&later_id, 0, 1, checksum::lookup3(b"m_later")),
            test_btree::attribute_name_record(&earlier_id, 0, 0, checksum::lookup3(b"m_earlier")),
        ];
        let index_hdr = test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, record_size, leaf_addr, 4)
            .node_size(1024)
            .build(Widths::EIGHT);
        let leaf = test_btree::leaf(BTREE_V2_ATTRIBUTE_NAME, &records);

        let mut image = vec![0u8; 0xF00];
        image[fh_addr as usize..fh_addr as usize + fh_header.len()].copy_from_slice(&fh_header);
        image[dblock_addr as usize..dblock_addr as usize + dblock.len()].copy_from_slice(&dblock);
        image[huge_obj_addr as usize..huge_obj_addr as usize + huge_msg.len()]
            .copy_from_slice(&huge_msg);
        image[btree_addr as usize..btree_addr as usize + index_hdr.len()]
            .copy_from_slice(&index_hdr);
        image[leaf_addr as usize..leaf_addr as usize + leaf.len()].copy_from_slice(&leaf);

        let info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();

        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let streaming = NonResidentBytes::new(&image).with_owned_metadata();
        let physical = PhysicalView::with_format(&streaming, ImageFormat::new(widths, addresses));
        let resident_bytes = PhysicalBytes::new(&image, addresses).stored().unwrap();

        let mut cursor = if resident {
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                widths,
                &info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap()
        } else {
            DenseAttributeCursor::open(
                &physical.stored(),
                AccessMode::ReadOnly,
                widths,
                &info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap()
        };

        let mut names = Vec::new();
        while let Some(attr) = if resident {
            cursor
                .next_attribute_from_bytes(resident_bytes, None)
                .unwrap()
        } else {
            cursor.next_attribute(physical, None).unwrap()
        } {
            assert_eq!(attr.creation_index, None);
            names.push(attr.message.name);
        }
        assert_eq!(names, vec!["m_earlier", "m_later", "t", "h_big"]);

        let sohm_fh = test_heap::Header::new(sohm_dblock_addr).heap_id_length(8);
        let sohm_fh_header = sohm_fh.build(Widths::EIGHT);
        let sohm_prefix = sohm_fh.direct_block_prefix_len(Widths::EIGHT);
        let shared_id = sohm_fh.managed_id(
            u16::try_from(sohm_prefix).unwrap(),
            u8::try_from(shared_msg.len()).unwrap(),
        );
        let mut sohm_dblock = sohm_fh.direct_block(sohm_fh_addr, &shared_msg, Widths::EIGHT);
        sohm_dblock.resize(256, 0);

        let fh8 = test_heap::Header::new(dblock_addr).heap_id_length(8);
        let fh8_header = fh8.build(Widths::EIGHT);
        let prefix8 = fh8.direct_block_prefix_len(Widths::EIGHT);
        let managed8_id = fh8.managed_id(
            u16::try_from(prefix8).unwrap(),
            u8::try_from(managed_b.len()).unwrap(),
        );
        let mut dblock8 = fh8.direct_block(fh_addr, &managed_b, Widths::EIGHT);
        dblock8.resize(256, 0);

        let shared_records = vec![
            test_btree::attribute_name_record(
                &shared_id,
                MessageFlags::SHARED.get(),
                0,
                checksum::lookup3(b"s_sohm"),
            ),
            test_btree::attribute_name_record(&managed8_id, 0, 1, checksum::lookup3(b"m_earlier")),
        ];
        let shared_index_hdr =
            test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, 17, leaf_addr, 2).build(Widths::EIGHT);
        let shared_leaf = test_btree::leaf(BTREE_V2_ATTRIBUTE_NAME, &shared_records);

        image[fh_addr as usize..fh_addr as usize + fh8_header.len()].copy_from_slice(&fh8_header);
        image[dblock_addr as usize..dblock_addr as usize + dblock8.len()].copy_from_slice(&dblock8);
        image[btree_addr as usize..btree_addr as usize + shared_index_hdr.len()]
            .copy_from_slice(&shared_index_hdr);
        image[leaf_addr as usize..leaf_addr as usize + shared_leaf.len()]
            .copy_from_slice(&shared_leaf);
        image[sohm_fh_addr as usize..sohm_fh_addr as usize + sohm_fh_header.len()]
            .copy_from_slice(&sohm_fh_header);
        image[sohm_dblock_addr as usize..sohm_dblock_addr as usize + sohm_dblock.len()]
            .copy_from_slice(&sohm_dblock);

        let sohm_table = SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
                min_message_size: 0,
                list_max: 0,
                btree_min: 0,
                message_count: 1,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: Some(RelativeAddress::new(sohm_fh_addr)),
            }],
        };
        let streaming = NonResidentBytes::new(&image).with_owned_metadata();
        let physical = PhysicalView::with_format(&streaming, ImageFormat::new(widths, addresses));
        let resident_bytes = PhysicalBytes::new(&image, addresses).stored().unwrap();

        let mut shared_cursor = if resident {
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                widths,
                &info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap()
        } else {
            DenseAttributeCursor::open(
                &physical.stored(),
                AccessMode::ReadOnly,
                widths,
                &info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap()
        };
        let mut shared_names = Vec::new();
        while let Some(attr) = if resident {
            shared_cursor
                .next_attribute_from_bytes(resident_bytes, Some(&sohm_table))
                .unwrap()
        } else {
            shared_cursor
                .next_attribute(physical, Some(&sohm_table))
                .unwrap()
        } {
            shared_names.push(attr.message.name);
        }
        assert_eq!(shared_names, vec!["m_earlier", "s_sohm"]);
    }

    #[test]
    fn dense_attribute_cursor_rejects_missing_and_mismatched_indexes_and_handles_empty_trees() {
        let fixture = build_multilevel_dense_attributes(4, 0, true);
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        let missing_name_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            Some(10),
            DecodedRelativeAddress::Defined(fixture.heap_address),
            DecodedRelativeAddress::Undefined,
            fixture.info.creation_order_index(),
        )
        .unwrap();
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &missing_name_info,
                fixture.heap_address,
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap_err(),
            FormatError::MissingDenseAttributeNameIndex
        );
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &missing_name_info,
                fixture.heap_address,
                DenseAttributeOrder::CreationOrder { indexed: false },
            )
            .unwrap_err(),
            FormatError::MissingDenseAttributeNameIndex
        );

        for missing_creation_index in [
            AttributeCreationOrderIndex::Absent,
            AttributeCreationOrderIndex::Undefined,
        ] {
            let info = AttributeInfoMessage::new(
                OffsetWidth::Eight,
                Some(10),
                DecodedRelativeAddress::Defined(fixture.heap_address),
                DecodedRelativeAddress::Defined(fixture.info.btree_name_index_address().unwrap()),
                missing_creation_index,
            )
            .unwrap();
            assert_eq!(
                DenseAttributeCursor::open_from_bytes(
                    resident_bytes,
                    AccessMode::ReadOnly,
                    FormatWidths::EIGHT,
                    &info,
                    fixture.heap_address,
                    DenseAttributeOrder::CreationOrder { indexed: true },
                )
                .unwrap_err(),
                FormatError::MissingDenseAttributeCreationOrderIndex
            );
        }

        let swapped_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            Some(10),
            DecodedRelativeAddress::Defined(fixture.heap_address),
            DecodedRelativeAddress::Defined(
                fixture
                    .info
                    .creation_order_index()
                    .defined_address()
                    .unwrap(),
            ),
            AttributeCreationOrderIndex::Defined(fixture.info.btree_name_index_address().unwrap()),
        )
        .unwrap();
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &swapped_info,
                fixture.heap_address,
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeNodeType(BTREE_V2_ATTRIBUTE_CREATION_ORDER)
        );
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &swapped_info,
                fixture.heap_address,
                DenseAttributeOrder::CreationOrder { indexed: true },
            )
            .unwrap_err(),
            FormatError::InvalidBTreeNodeType(BTREE_V2_ATTRIBUTE_NAME)
        );

        let empty_plan = format::dense_attrs_plan(&[], DenseAttrCreationOrder::Untracked).unwrap();
        let heap_address = RelativeAddress::new(0x100);
        let empty_blob = empty_plan.build(heap_address).unwrap();
        let mut empty_bytes = vec![0u8; 0x100];
        empty_bytes.extend_from_slice(&empty_blob.blob);

        let counting =
            CountingReadAt::new(NonResidentBytes::new(&empty_bytes).with_owned_metadata());
        let physical =
            PhysicalView::with_format(&counting, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let mut empty_cursor = DenseAttributeCursor::open(
            &physical.stored(),
            AccessMode::ReadOnly,
            FormatWidths::EIGHT,
            &empty_blob.attribute_info,
            heap_address,
            DenseAttributeOrder::StorageOffset,
        )
        .unwrap();
        assert_eq!(empty_cursor.len(), 0);
        assert!(empty_cursor.is_empty());
        counting.reset();
        assert!(
            empty_cursor
                .next_attribute(physical, None)
                .unwrap()
                .is_none()
        );
        assert!(
            empty_cursor
                .next_back_attribute(physical, None)
                .unwrap()
                .is_none()
        );
        assert_eq!(counting.read_count(), 0);

        let spoofed_btree = test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, 17, 0x300, 1)
            .total_records(u64::MAX)
            .build(Widths::EIGHT);

        let mut spoofed_image = empty_bytes.clone();
        let spoofed_btree_addr = spoofed_image.len() as u64;
        spoofed_image.extend_from_slice(&spoofed_btree);
        let spoofed_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedRelativeAddress::Defined(heap_address),
            DecodedRelativeAddress::Defined(RelativeAddress::new(spoofed_btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        let spoofed_resident = PhysicalBytes::new(&spoofed_image, addresses)
            .stored()
            .unwrap();
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                spoofed_resident,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                &spoofed_info,
                heap_address,
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeV2Signature
        );
    }

    #[test]
    fn dense_attribute_cursor_rejects_short_record_size_and_accepts_wider_records() {
        let widths = FormatWidths::EIGHT;
        let msg = test_attr::Attribute::new(
            "wide_record",
            &test_datatype::f64_le(),
            &test_dataspace::scalar(),
            &5.0f64.to_le_bytes(),
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let fh_addr: u64 = 0x100;
        let dblock_addr: u64 = 0x300;
        let short_btree_addr: u64 = 0x500;
        let wide_btree_addr: u64 = 0x580;
        let leaf_addr: u64 = 0x600;

        let fh = test_heap::Header::new(dblock_addr).heap_id_length(8);
        let fh_header = fh.build(Widths::EIGHT);
        let prefix = fh.direct_block_prefix_len(Widths::EIGHT);
        let id = fh.managed_id(
            u16::try_from(prefix).unwrap(),
            u8::try_from(msg.len()).unwrap(),
        );
        let mut dblock = fh.direct_block(fh_addr, &msg, Widths::EIGHT);
        dblock.resize(128, 0);

        let required_size = u16::try_from(
            DenseAttributeRecordContext::new(BTREE_V2_ATTRIBUTE_NAME, 8)
                .unwrap()
                .record_size(),
        )
        .unwrap();
        let short_hdr =
            test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, required_size - 1, u64::MAX, 0)
                .build(Widths::EIGHT);

        let mut wide_record =
            test_btree::attribute_name_record(&id, 0, 0, checksum::lookup3(b"wide_record"));
        wide_record.push(0xAA);
        let wide_hdr =
            test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, required_size + 1, leaf_addr, 1)
                .build(Widths::EIGHT);
        let wide_leaf = test_btree::leaf(BTREE_V2_ATTRIBUTE_NAME, &[wide_record]);

        let mut image = vec![0u8; 0x800];
        image[fh_addr as usize..fh_addr as usize + fh_header.len()].copy_from_slice(&fh_header);
        image[dblock_addr as usize..dblock_addr as usize + dblock.len()].copy_from_slice(&dblock);
        image[short_btree_addr as usize..short_btree_addr as usize + short_hdr.len()]
            .copy_from_slice(&short_hdr);
        image[wide_btree_addr as usize..wide_btree_addr as usize + wide_hdr.len()]
            .copy_from_slice(&wide_hdr);
        image[leaf_addr as usize..leaf_addr as usize + wide_leaf.len()].copy_from_slice(&wide_leaf);

        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&image, addresses).stored().unwrap();

        let short_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(short_btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                widths,
                &short_info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap_err(),
            FormatError::UnexpectedEof {
                expected: usize::from(required_size),
                available: usize::from(required_size - 1),
            }
        );

        let wide_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(wide_btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        let mut cursor = DenseAttributeCursor::open_from_bytes(
            resident_bytes,
            AccessMode::ReadOnly,
            widths,
            &wide_info,
            RelativeAddress::new(fh_addr),
            DenseAttributeOrder::StorageOffset,
        )
        .unwrap();
        let attr = cursor
            .next_attribute_from_bytes(resident_bytes, None)
            .unwrap()
            .unwrap();
        assert_eq!(attr.message.name, "wide_record");
        assert_eq!(attr.creation_index, None);
        assert!(
            cursor
                .next_attribute_from_bytes(resident_bytes, None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn dense_attribute_cursor_rejects_creation_order_above_u16_max_when_tracked_only() {
        let widths = FormatWidths::EIGHT;
        let msg = test_attr::Attribute::new(
            "wide_order",
            &test_datatype::f64_le(),
            &test_dataspace::scalar(),
            &7.0f64.to_le_bytes(),
        )
        .flags(test_attr::Flags::NONE)
        .build();
        let fh_addr: u64 = 0x100;
        let dblock_addr: u64 = 0x300;
        let btree_addr: u64 = 0x500;
        let leaf_addr: u64 = 0x600;

        let fh = test_heap::Header::new(dblock_addr).heap_id_length(8);
        let fh_header = fh.build(Widths::EIGHT);
        let prefix = fh.direct_block_prefix_len(Widths::EIGHT);
        let id = fh.managed_id(
            u16::try_from(prefix).unwrap(),
            u8::try_from(msg.len()).unwrap(),
        );
        let mut dblock = fh.direct_block(fh_addr, &msg, Widths::EIGHT);
        dblock.resize(128, 0);

        let over_max = u32::from(u16::MAX) + 1;
        let record =
            test_btree::attribute_name_record(&id, 0, over_max, checksum::lookup3(b"wide_order"));
        let index_hdr =
            test_btree::Header::new(BTREE_V2_ATTRIBUTE_NAME, 17, leaf_addr, 1).build(Widths::EIGHT);
        let leaf = test_btree::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);

        let mut image = vec![0u8; 0x800];
        image[fh_addr as usize..fh_addr as usize + fh_header.len()].copy_from_slice(&fh_header);
        image[dblock_addr as usize..dblock_addr as usize + dblock.len()].copy_from_slice(&dblock);
        image[btree_addr as usize..btree_addr as usize + index_hdr.len()]
            .copy_from_slice(&index_hdr);
        image[leaf_addr as usize..leaf_addr as usize + leaf.len()].copy_from_slice(&leaf);

        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&image, addresses).stored().unwrap();

        let tracked_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            Some(10),
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                widths,
                &tracked_info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap_err(),
            FormatError::AttributeCreationOrderOutOfRange(over_max)
        );
        assert_eq!(
            DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                widths,
                &tracked_info,
                RelativeAddress::new(fh_addr),
                DenseAttributeOrder::CreationOrder { indexed: false },
            )
            .unwrap_err(),
            FormatError::AttributeCreationOrderOutOfRange(over_max)
        );

        let untracked_info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedRelativeAddress::Defined(RelativeAddress::new(fh_addr)),
            DecodedRelativeAddress::Defined(RelativeAddress::new(btree_addr)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        let mut cursor = DenseAttributeCursor::open_from_bytes(
            resident_bytes,
            AccessMode::ReadOnly,
            widths,
            &untracked_info,
            RelativeAddress::new(fh_addr),
            DenseAttributeOrder::StorageOffset,
        )
        .unwrap();
        let attr = cursor
            .next_attribute_from_bytes(resident_bytes, None)
            .unwrap()
            .unwrap();
        assert_eq!(attr.message.name, "wide_order");
        assert_eq!(attr.creation_index, None);
    }

    #[rstest]
    #[case::front(false)]
    #[case::back(true)]
    fn dense_attribute_cursor_retries_cleanly_after_transient_checksum_and_source_read_errors(
        #[case] from_back: bool,
    ) {
        let count = 20usize;
        let fixture = build_multilevel_dense_attributes(count, 0, true);
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        let expected: Vec<_> = {
            let mut cursor = DenseAttributeCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadWrite,
                FormatWidths::EIGHT,
                &fixture.info,
                fixture.heap_address,
                DenseAttributeOrder::StorageOffset,
            )
            .unwrap();
            let mut items = Vec::new();
            while let Some(attr) = if from_back {
                cursor
                    .next_back_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
            } else {
                cursor
                    .next_attribute_from_bytes(resident_bytes, None)
                    .unwrap()
            } {
                items.push((attr.message.name, attr.creation_index));
            }
            items
        };

        let target_direct_block = if from_back {
            *fixture.direct_block_addresses.last().unwrap()
        } else {
            fixture.direct_block_addresses[0]
        };

        let corrupt = CorruptOnceReadAt::new(
            NonResidentBytes::new(&fixture.bytes).with_owned_metadata(),
            target_direct_block.get() + 20,
        );
        let corrupt_view =
            PhysicalView::with_format(&corrupt, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let mut cursor = DenseAttributeCursor::open(
            &corrupt_view.stored(),
            AccessMode::ReadWrite,
            FormatWidths::EIGHT,
            &fixture.info,
            fixture.heap_address,
            DenseAttributeOrder::StorageOffset,
        )
        .unwrap();
        let err = if from_back {
            cursor.next_back_attribute(corrupt_view, None).unwrap_err()
        } else {
            cursor.next_attribute(corrupt_view, None).unwrap_err()
        };
        assert!(
            matches!(err, FormatError::ChecksumMismatch { .. }),
            "{err:?}"
        );
        assert_eq!(cursor.len(), count);

        let mut after_checksum = Vec::new();
        while let Some(attr) = if from_back {
            cursor.next_back_attribute(corrupt_view, None).unwrap()
        } else {
            cursor.next_attribute(corrupt_view, None).unwrap()
        } {
            after_checksum.push((attr.message.name, attr.creation_index));
        }
        assert_eq!(after_checksum, expected);

        let clean = NonResidentBytes::new(&fixture.bytes).with_owned_metadata();
        let clean_view =
            PhysicalView::with_format(&clean, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let mut cursor = DenseAttributeCursor::open(
            &clean_view.stored(),
            AccessMode::ReadWrite,
            FormatWidths::EIGHT,
            &fixture.info,
            fixture.heap_address,
            DenseAttributeOrder::StorageOffset,
        )
        .unwrap();
        let failing = FailingReadAt::with_source_error(
            NonResidentBytes::new(&fixture.bytes).with_owned_metadata(),
            FailRule::Attempt(0),
            "transient read failure",
        );
        let failing_view =
            PhysicalView::with_format(&failing, ImageFormat::new(FormatWidths::EIGHT, addresses));
        let err = if from_back {
            cursor.next_back_attribute(failing_view, None).unwrap_err()
        } else {
            cursor.next_attribute(failing_view, None).unwrap_err()
        };
        assert!(matches!(err, FormatError::Source(_)), "{err:?}");
        assert_eq!(cursor.len(), count);

        let mut after_io = Vec::new();
        while let Some(attr) = if from_back {
            cursor.next_back_attribute(failing_view, None).unwrap()
        } else {
            cursor.next_attribute(failing_view, None).unwrap()
        } {
            after_io.push((attr.message.name, attr.creation_index));
        }
        assert_eq!(after_io, expected);
    }

    struct DenseAttributeFixture {
        bytes: Vec<u8>,
        info: AttributeInfoMessage,
        heap_address: RelativeAddress,
        direct_block_addresses: Vec<RelativeAddress>,
        names: Vec<String>,
        creation_indices: Vec<u16>,
    }

    fn build_multilevel_dense_attributes(
        count: usize,
        base: u64,
        indexed: bool,
    ) -> DenseAttributeFixture {
        let mut messages = Vec::with_capacity(count);
        let mut names = Vec::with_capacity(count);
        let mut creation_indices = Vec::with_capacity(count);
        for index in 0..count {
            let name = format!("attr_{index:03}");
            let raw = (index as i64 * 17).to_le_bytes().to_vec();
            let creation_index = u16::try_from((count - index) * 3).unwrap();
            messages.push(AttributeMessage {
                name: name.clone(),
                datatype: Datatype::FixedPoint(FixedPointType::i64()),
                datatype_location: DatatypeLocation::Inline,
                dataspace: Dataspace::scalar(),
                raw_data: raw,
            });
            names.push(name);
            creation_indices.push(creation_index);
        }
        let max = creation_indices.iter().copied().max().unwrap_or(0) + 1;
        let plan = format::dense_attrs_plan(
            &messages,
            DenseAttrCreationOrder::Tracked {
                indices: creation_indices.clone(),
                max,
                indexed,
            },
        )
        .unwrap();
        let heap_address = RelativeAddress::new(0x100);
        let blob = plan.build(heap_address).unwrap();
        let mut bytes = vec![0u8; base.to_usize().unwrap() + 0x100];
        bytes.extend_from_slice(&blob.blob);

        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let resident_bytes = PhysicalBytes::new(&bytes, addresses).stored().unwrap();
        let (heap_header, _) = fractal_heap::read_header_and_range_from_source(
            &HeapSource::resident(resident_bytes),
            heap_address,
            FormatWidths::EIGHT,
        )
        .unwrap();
        let direct_block_addresses = collect_direct_block_addresses(
            &bytes,
            BaseAddress::new(base),
            &heap_header,
            heap_address,
        );

        DenseAttributeFixture {
            bytes,
            info: blob.attribute_info,
            heap_address,
            direct_block_addresses,
            names,
            creation_indices,
        }
    }

    fn collect_direct_block_addresses(
        bytes: &[u8],
        base: BaseAddress,
        heap_header: &FractalHeapHeader,
        heap_address: RelativeAddress,
    ) -> Vec<RelativeAddress> {
        let layout = FractalHeapBlockLayout::new(
            heap_header,
            FormatWidths::EIGHT.offsets,
            FormatWidths::EIGHT.lengths,
            heap_address,
        )
        .unwrap();
        let mut direct_addresses = Vec::new();
        let mut stack = layout.root().unwrap().into_iter().collect::<Vec<_>>();
        while let Some(block) = stack.pop() {
            match block {
                FractalHeapBlock::Direct(direct) => direct_addresses.push(direct.address()),
                FractalHeapBlock::Indirect(indirect) => {
                    let reference = indirect
                        .at(base.resolve(indirect.address()).unwrap())
                        .unwrap();
                    let range = reference.parse_range();
                    let start = range.start().get().to_usize().unwrap();
                    let end = range.end().get().to_usize().unwrap();
                    let view = reference
                        .parse(FileRegion::new(range, &bytes[start..end]).unwrap())
                        .unwrap();
                    for child in view.children() {
                        stack.push(child.unwrap());
                    }
                }
            }
        }
        direct_addresses.sort_unstable();
        direct_addresses
    }
}
