use alloc::vec;
use alloc::vec::Vec;

use crate::address::RelativeAddress;
use crate::attribute_info::AttributeInfoMessage;
use crate::attribute_message::AttributeMessage;
use crate::btree::v2::{AttributeCreationOrderRecord, AttributeNameRecord};
use crate::codec::Encode as _;
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::fractal_heap::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED;
use crate::fractal_heap::FractalHeapFiltering;
use crate::fractal_heap::FractalHeapHeader;
use crate::fractal_heap::FractalHeapIdLayout;
use crate::fractal_heap::id::write::HeapId;
use crate::fractal_heap::write::ATTRIBUTE_HEAP_MAX_HEAP_SIZE_BITS;
use crate::fractal_heap::write::ATTRIBUTE_HEAP_START_ROOT_ROWS;
use crate::fractal_heap::write::ATTRIBUTE_HEAP_STARTING_BLOCK_SIZE;
use crate::fractal_heap::write::ATTRIBUTE_HEAP_TABLE_WIDTH;
use crate::message_flags::MessageFlags;

use super::attributes::DenseAttrCreationOrder;
use super::geometry::{
    DENSE_ATTR_BTREE_RECORD, DENSE_ATTR_CORDER_BTREE_RECORD, DENSE_ATTR_HEAP_ID_LENGTH,
};
use super::plan::{self, DenseAttrPlan};

/// Serialized dense attribute storage and its object-header message.
#[derive(Debug)]
pub struct DenseAttrBlob {
    /// The checked object-header message for the placed storage.
    pub attribute_info: AttributeInfoMessage,
    /// The heap header, managed blocks, indexes, and huge-object payloads.
    pub blob: Vec<u8>,
}

/// Bits of heap offset the dense attribute heap declares (its "Maximum Heap
/// Size").
const DENSE_ATTR_MAX_HEAP_SIZE_BITS: u16 = ATTRIBUTE_HEAP_MAX_HEAP_SIZE_BITS;

impl DenseAttrPlan {
    /// Emits the blob for a heap placed at `heap_address`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if a managed block's address or region end
    /// overflows `u64`, [`FormatError::AddressTooLarge`] if it exceeds the encoded address width,
    /// and [`FormatError::DefinedAddressIsUndefined`] if a required address equals the width's
    /// undefined value. Returns [`FormatError::Internal`] if the serialized length differs from
    /// the reservation. Returns [`FormatError::LengthTooLarge`] if a heap or index field exceeds
    /// the retained length width. Propagates heap-header, index-header, heap-ID, and huge-object
    /// record encoding and parsing errors.
    pub fn build(&self, heap_address: RelativeAddress) -> Result<DenseAttrBlob, FormatError> {
        let attribute_info = self.attribute_info_for_heap(heap_address)?;
        let mut cursor = heap_address.get();
        let addresses: Vec<RelativeAddress> = self
            .block_lengths()
            .map(|length| {
                let address = RelativeAddress::new(cursor);
                cursor += length;
                address
            })
            .collect();
        let placement = self.place(&addresses)?;
        let mut blob = vec![0; self.blob_len().to_usize()?];
        let mut offset = 0;
        for (_, block) in placement.block_encodings()? {
            offset += block.encode_into(&mut blob[offset..])?;
        }
        if offset.to_u64() != self.blob_len() {
            return Err(FormatError::Internal(
                "a dense attribute heap does not fill its planned reservation".into(),
            ));
        }

        Ok(DenseAttrBlob {
            attribute_info,
            blob,
        })
    }

    pub(super) fn heap_header(
        &self,
        root: RelativeAddress,
        huge_index: RelativeAddress,
    ) -> FractalHeapHeader {
        let widths = self.geometry().widths();
        let geometry = self.geometry();
        FractalHeapHeader {
            heap_id_length: DENSE_ATTR_HEAP_ID_LENGTH,
            filtering: FractalHeapFiltering::Unfiltered,
            flags: FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED,
            max_managed_object_size: self.geometry().max_managed(),
            next_huge_object_id: geometry.huge_count() as u64,
            btree_huge_objects_address: if geometry.huge_count() == 0 {
                RelativeAddress::undefined(widths.offsets)
            } else {
                huge_index
            },
            free_space_in_managed_blocks: geometry.managed_plan().free_space(),
            managed_block_free_space_manager_address: RelativeAddress::undefined(widths.offsets),
            managed_space: geometry.managed_plan().managed_space(),
            allocated_managed_space: geometry.managed_plan().allocated_space(),
            direct_block_allocation_iterator_offset: geometry.managed_plan().allocation_iterator(),
            // Managed and huge objects are counted separately, and an attribute is
            // in exactly one of the two.
            managed_objects_count: (self.attributes().len() - geometry.huge_count()) as u64,
            huge_objects_size: geometry.huge_total(),
            huge_objects_count: geometry.huge_count() as u64,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: ATTRIBUTE_HEAP_TABLE_WIDTH,
            starting_block_size: ATTRIBUTE_HEAP_STARTING_BLOCK_SIZE,
            max_direct_block_size: self.geometry().max_direct(),
            max_heap_size: DENSE_ATTR_MAX_HEAP_SIZE_BITS,
            start_root_rows: ATTRIBUTE_HEAP_START_ROOT_ROWS,
            root_block_address: root,
            // Zero when the root is a direct block, which is how a reader decides
            // which of the two the address above points at.
            current_rows_in_root_indirect_block: geometry.managed_plan().root_rows(),
        }
    }
}

/// Builds dense attribute storage for a set of attributes, at a known address.
///
/// To reserve the contiguous span before choosing its address, use
/// [`dense_attrs_plan`](plan::dense_attrs_plan) and [`DenseAttrPlan::blob_len`].
///
/// # Errors
///
/// Returns [`FormatError::AttributeFieldTooLong`] if the name with its NUL terminator, the encoded
/// datatype, or the encoded dataspace exceeds 65,535 bytes.
/// Propagates errors from [`plan::dense_attrs_plan`] and [`DenseAttrPlan::build`].
pub fn build_dense_attrs(
    attrs: &[AttributeMessage],
    creation: DenseAttrCreationOrder,
    heap_address: RelativeAddress,
) -> Result<DenseAttrBlob, FormatError> {
    plan::dense_attrs_plan(attrs, creation)?.build(heap_address)
}

/// The plan's attributes paired by input position with the heap IDs for their placement.
pub(super) struct AttributeIndexRecords<'a> {
    plan: &'a DenseAttrPlan,
    layout: &'a FractalHeapIdLayout,
    heap_ids: &'a [[u8; DENSE_ATTR_HEAP_ID_LENGTH as usize]],
}

impl<'a> AttributeIndexRecords<'a> {
    /// Pairs each planned attribute with its encoded heap ID.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the number of IDs differs from the attribute count.
    pub(super) fn new(
        plan: &'a DenseAttrPlan,
        layout: &'a FractalHeapIdLayout,
        heap_ids: &'a [[u8; DENSE_ATTR_HEAP_ID_LENGTH as usize]],
    ) -> Result<Self, FormatError> {
        if heap_ids.len() != plan.attributes().len() {
            return Err(FormatError::Internal(
                "dense attribute count differs from heap ID count".into(),
            ));
        }
        Ok(Self {
            plan,
            layout,
            heap_ids,
        })
    }

    /// Encodes name index records in name hash order, breaking ties by name.
    ///
    /// # Errors
    ///
    /// Propagates errors from decoding a heap ID for this layout or converting an attribute
    /// position to a host index.
    pub(super) fn name_records(&self) -> Result<Vec<u8>, FormatError> {
        let order = self.plan.geometry().indexes().order();
        let mut records = vec![0; order.len() * usize::from(DENSE_ATTR_BTREE_RECORD)];
        let mut offset = 0;
        for &(hash, position) in order {
            let index = position.to_usize()?;
            let id = HeapId::new(self.layout, &self.heap_ids[index])?;
            let record = AttributeNameRecord::new(
                id.bytes(),
                MessageFlags::NONE,
                self.plan.attributes()[index].creation_index(),
                hash,
            )?;
            offset += record.encode_into(&mut records[offset..])?;
        }
        debug_assert_eq!(offset, records.len());
        Ok(records)
    }

    /// Encodes creation-order index records in ascending creation order.
    ///
    /// # Errors
    ///
    /// Returns the same heap ID and position errors as [`Self::name_records`].
    pub(super) fn creation_records(&self) -> Result<Vec<u8>, FormatError> {
        let order = self.plan.geometry().indexes().corder_order();
        let mut records = vec![0; order.len() * usize::from(DENSE_ATTR_CORDER_BTREE_RECORD)];
        let mut offset = 0;
        for &position in order {
            let index = position.to_usize()?;
            let id = HeapId::new(self.layout, &self.heap_ids[index])?;
            let record = AttributeCreationOrderRecord::new(
                id.bytes(),
                MessageFlags::NONE,
                self.plan.attributes()[index].creation_index(),
            )?;
            offset += record.encode_into(&mut records[offset..])?;
        }
        debug_assert_eq!(offset, records.len());
        Ok(records)
    }
}

#[cfg(test)]
#[path = "tests/encode.rs"]
mod tests;
