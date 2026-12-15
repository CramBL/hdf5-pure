//! Global heap references in object contents.
//!
//! Collectors pass decoded [`GlobalHeapId`](hdf5_pure_metadata::__private::global_heap::GlobalHeapId) values to a
//! [`HeapReferenceSink`], which retains collection addresses or complete member identities.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::DataspaceExt;
use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::RawReadSpec;
use hdf5_pure_data::__private::RawReadStorage;
use hdf5_pure_format::__private as datatype;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutInspection;
use hdf5_pure_format::__private::DataspaceFormatExt;
use hdf5_pure_format::__private::FillValueView;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::read;
use hdf5_pure_format::__private::{
    self as format, AttributeContext, BorrowedBody, DecodePrefix, EmbeddedVlenSlots, Parsed,
    VariableLengthDescriptor,
};
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::global_heap::GlobalHeapReference;

use super::WriteEngine;
use super::analysis::AnalysisPhase;
use super::analysis::ObjectReferences;
use super::analysis::heap::HeapReferenceError;
use super::analysis::heap::HeapReferenceSink;
use crate::error::Error;
use crate::error::FormatError;
use crate::filter_pipeline::FilterPipeline;
use crate::source::OriginalSource;

/// The global heap collections that the objects reachable from a set of object headers, such as
/// the root group's, refer to.
///
/// The editor follows the hard links of each group and reads the variable-length elements of
/// each attribute, compact, contiguous, or chunked dataset, and fill value, including the
/// variable-length members of compound and array elements. The analysis is incomplete if it
/// reaches a shared message, an attribute with a shared datatype or dataspace, a virtual dataset,
/// a chunk it cannot read or decode, a datatype that holds a reference or a variable-length type
/// nested in another variable-length type, a datatype too small for its variable-length members,
/// a message of a type it does not recognize, or a traversal limit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct GlobalHeapLiveness {
    /// The absolute file offset of each collection, counted from byte 0 and including any
    /// userblock.
    pub(crate) referenced_collections: BTreeSet<u64>,
    /// Whether the editor read every reachable structure that can refer to a collection.
    ///
    /// A collection outside [`referenced_collections`](Self::referenced_collections) can still be
    /// live when this is `false`. Completeness covers the supplied root set. Logical ownership
    /// outside that set and retirement permission require separate evidence.
    pub(crate) analysis_complete: bool,
}

impl WriteEngine {
    /// Returns the global heap collections that the objects reachable from the root group refer
    /// to.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the metadata of a reachable object or one of its
    /// variable-length elements is malformed, and [`Error::MissingMessage`] if a dataset lacks its
    /// datatype or dataspace message.
    pub(crate) fn global_heap_liveness(&self) -> Result<GlobalHeapLiveness, Error> {
        self.collections_reachable_from([ObjectId::resolve(
            self.context.address_map(),
            self.context.superblock().root_group_address(),
        )?])
    }

    /// Returns the global heap collections that the objects reachable from the object headers in
    /// `roots` refer to.
    ///
    /// [`global_heap_liveness`](Self::global_heap_liveness) passes the root group alone.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`global_heap_liveness`](Self::global_heap_liveness).
    pub(super) fn collections_reachable_from(
        &self,
        roots: impl IntoIterator<Item = ObjectId>,
    ) -> Result<GlobalHeapLiveness, Error> {
        AnalysisPhase::new(self).collections_reachable_from(roots)
    }

    /// Collects global heap references from an object's content.
    ///
    /// Returns `false` if the object has a shared message, a message of a type the analysis does
    /// not recognize, or an attribute or a dataset that the analysis does not read in full.
    ///
    /// # Errors
    ///
    /// Returns [`HeapReferenceError::Format`] for malformed metadata, invalid descriptors, or
    /// source failures, and [`HeapReferenceError::MissingMessage`] if a dataset lacks its datatype
    /// or dataspace message.
    pub(super) fn collect_object_collections(
        &self,
        header: &ObjectHeader,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, HeapReferenceError> {
        self.collect_cached_object_collections(header, referenced, None)
    }

    /// Collects object references, reusing dataset-value facts from the same source phase.
    ///
    /// Reads attributes and fill values separately. If `values` is present, fills an empty slot
    /// when collecting dataset elements, or reuses its identities, completeness, and failure.
    /// The caller supplies cached facts for this object from the same unchanged source phase.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::collect_object_collections`].
    pub(super) fn collect_cached_object_collections(
        &self,
        header: &ObjectHeader,
        referenced: &mut impl HeapReferenceSink,
        values: Option<&mut Option<ObjectReferences>>,
    ) -> Result<bool, HeapReferenceError> {
        let mut complete = true;
        for (
            HeaderMessage {
                msg_type,
                flags,
                data,
                ..
            },
            body,
        ) in header.message_bodies()
        {
            if flags.is_shared() {
                complete = false;
                continue;
            }
            match *msg_type {
                MessageType::ATTRIBUTE => {
                    complete &= self.collect_attribute_collections(body, referenced)?;
                }
                MessageType::ATTRIBUTE_INFO => {
                    complete &= self.collect_dense_attribute_collections(data, referenced)?;
                }
                MessageType::NIL
                | MessageType::DATASPACE
                | MessageType::LINK_INFO
                | MessageType::DATATYPE
                | MessageType::FILL_VALUE_OLD
                | MessageType::FILL_VALUE
                | MessageType::LINK
                | MessageType::DATA_LAYOUT
                | MessageType::GROUP_INFO
                | MessageType::FILTER_PIPELINE
                | MessageType::OBJECT_HEADER_CONTINUATION
                | MessageType::SYMBOL_TABLE
                | MessageType::OBJECT_MODIFICATION_TIME
                | MessageType::OBJECT_REFERENCE_COUNT => {}
                _ => complete = false,
            }
        }
        complete &= self.collect_dataset_collections(
            &header.messages,
            DatasetReferenceScope::ValuesAndFill,
            referenced,
            values,
        )?;
        Ok(complete)
    }

    /// Collects global heap references from an attribute's variable-length descriptors.
    ///
    /// Reads descriptor bytes at the file's address width and resolves stored addresses with
    /// the file's address map. Returns `false` for a datatype whose file addresses the
    /// analysis cannot locate, and `true` otherwise.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`HeapReferences::of`] and
    /// [`collect_element_collections`](Self::collect_element_collections). Previously collected
    /// references remain in `referenced` on error.
    pub(super) fn collect_parsed_attribute_collections(
        &self,
        attribute: &AttributeMessage,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, FormatError> {
        Ok(
            match HeapReferences::of(&attribute.datatype, self.widths().offsets)? {
                HeapReferences::Absent => true,
                HeapReferences::Located(slots) => {
                    self.collect_element_collections(
                        &attribute.raw_data,
                        attribute.dataspace.element_count()?,
                        &slots,
                        referenced,
                    )?;
                    true
                }
                HeapReferences::Unsupported => false,
            },
        )
    }

    /// Collects global heap references from dataset elements and the fill value selected by `scope`.
    ///
    /// Uses the dataset-value cache in `values` as described by
    /// [`Self::collect_cached_object_collections`].
    ///
    /// Returns `true` for an object without a data layout message, and `false` if the layout,
    /// datatype, dataspace, or filter pipeline message is shared or the layout is virtual. For a
    /// datatype that holds a file address, it also returns `false` if [`HeapReferences::of`]
    /// returns [`HeapReferences::Unsupported`] for the datatype, or if
    /// [`collect_chunked_collections`](Self::collect_chunked_collections) returns `false`.
    ///
    /// # Errors
    ///
    /// Returns [`HeapReferenceError::MissingMessage`] if the object has a data layout message and
    /// lacks its datatype or dataspace message, and [`HeapReferenceError::Format`] if a message,
    /// the chunk index, or an element is malformed, or a source read fails.
    pub(super) fn collect_dataset_collections(
        &self,
        messages: &[HeaderMessage],
        scope: DatasetReferenceScope,
        referenced: &mut impl HeapReferenceSink,
        values: Option<&mut Option<ObjectReferences>>,
    ) -> Result<bool, HeapReferenceError> {
        let find = |msg_type| messages.iter().find(|m| m.msg_type == msg_type);
        let Some(layout) = find(MessageType::DATA_LAYOUT) else {
            return Ok(true);
        };
        let datatype = find(MessageType::DATATYPE)
            .ok_or(HeapReferenceError::MissingMessage(MessageType::DATATYPE))?;
        let dataspace = find(MessageType::DATASPACE)
            .ok_or(HeapReferenceError::MissingMessage(MessageType::DATASPACE))?;
        if [layout, datatype, dataspace]
            .iter()
            .any(|m| m.flags.is_shared())
        {
            return Ok(false);
        }
        let pipeline = find(MessageType::FILTER_PIPELINE);
        if pipeline.is_some_and(|m| m.flags.is_shared()) {
            return Ok(false);
        }
        let layout = match DataLayout::inspect_prefix(&layout.data, self.widths())? {
            DataLayoutInspection::Complete(parsed) => parsed.into_value().into_layout(),
            DataLayoutInspection::VirtualHeader(_) => return Ok(false),
        };
        let datatype = read::Datatype::from_record(&datatype.data)?.into_datatype();
        let slots = match HeapReferences::of(&datatype, self.widths().offsets)? {
            HeapReferences::Absent => return Ok(true),
            HeapReferences::Located(slots) => slots,
            HeapReferences::Unsupported => return Ok(false),
        };
        if matches!(scope, DatasetReferenceScope::ValuesAndFill) {
            self.collect_fill_value_collections(messages, &slots, referenced)?;
        }
        let dataspace = Dataspace::from_record(&dataspace.data, self.widths().lengths)?;
        let pipeline = pipeline
            .map(|m| {
                FilterPipeline::decode_prefix(&m.data, ())
                    .map(Parsed::into_value)
                    .map_err(FormatError::from)
            })
            .transpose()?;
        let spec = RawReadSpec::parse_with_offset_width(
            &layout,
            &dataspace,
            &datatype,
            pipeline.as_ref(),
            FillPattern::ZERO,
            self.widths().offsets,
        )?;
        if let Some(values) = values {
            if values.is_none() {
                let mut facts = ObjectReferences::default();
                let outcome = self.collect_dataset_elements(spec, &slots, &mut facts);
                facts.record_outcome(outcome);
                *values = Some(facts);
            }
            let facts = values.as_ref().ok_or_else(|| {
                FormatError::Internal("dataset value references were not recorded".into())
            })?;
            for &id in facts.objects() {
                referenced.record(id);
            }
            return facts.error().cloned().map_or(Ok(facts.is_complete()), Err);
        }
        self.collect_dataset_elements(spec, &slots, referenced)
    }

    /// Collects global heap references from allocated dataset elements.
    ///
    /// Returns `false` for virtual storage or an unreadable or undecodable chunk.
    ///
    /// # Errors
    ///
    /// Returns [`HeapReferenceError::Format`] for malformed elements or chunk indexes, or a
    /// contiguous source-read failure. Retains references collected before an error.
    fn collect_dataset_elements(
        &self,
        spec: RawReadSpec<'_>,
        slots: &ReferenceSlots,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, HeapReferenceError> {
        Ok(match spec.storage() {
            RawReadStorage::Compact { data } => {
                self.collect_element_collections(
                    data,
                    spec.dataspace().element_count()?,
                    slots,
                    referenced,
                )?;
                true
            }
            RawReadStorage::Contiguous { address } => {
                self.collect_contiguous_collections(
                    address,
                    spec.byte_len_u64(),
                    slots,
                    referenced,
                )?;
                true
            }
            RawReadStorage::ContiguousUnallocated => true,
            RawReadStorage::Chunked { .. } => {
                self.collect_chunked_collections(spec, slots, referenced)?
            }
            RawReadStorage::Virtual => false,
        })
    }

    fn collect_fill_value_collections(
        &self,
        messages: &[HeaderMessage],
        slots: &ReferenceSlots,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<(), FormatError> {
        for HeaderMessage {
            msg_type,
            flags,
            data,
            ..
        } in messages
        {
            if flags.is_shared()
                || !matches!(
                    *msg_type,
                    MessageType::FILL_VALUE_OLD | MessageType::FILL_VALUE
                )
            {
                continue;
            }
            if let Some(value) = FillValueView::decode_prefix(data, *msg_type)?
                .into_value()
                .value()
            {
                self.collect_element_collections(value, ElementCount::new(1), slots, referenced)?;
            }
        }
        Ok(())
    }

    fn collect_contiguous_collections(
        &self,
        address: RelativeAddress,
        len: u64,
        slots: &ReferenceSlots,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<(), FormatError> {
        let start = self.context.address_map().to_physical(address)?;
        let element_size = NonZeroU64::from(slots.element_size);
        let batch_len = element_size.saturating_mul(ELEMENT_BATCH);
        let source = self.image();
        let mut scratch = Vec::new();
        for first in (0..len).step_by(batch_len.get().to_usize()?) {
            let offset = start.checked_add(first)?;
            let read_len = (len - first).min(batch_len.get());
            let range = FileRange::new(offset, read_len)?;
            let available = source.len();
            // Check the range before sizing scratch from the stored datatype and extent.
            if range.end().get() > available {
                return Err(FormatError::UnexpectedSourceEof {
                    expected: range.end().get(),
                    available,
                });
            }
            scratch.resize(read_len.to_usize()?, 0);
            source.read_at(offset.get(), &mut scratch)?;
            self.collect_element_collections(
                &scratch,
                ElementCount::new(read_len / element_size),
                slots,
                referenced,
            )?;
        }
        Ok(())
    }

    /// Collects global heap references from the elements of a chunked dataset.
    ///
    /// The analysis reads every element of each allocated chunk, including the elements of an
    /// edge chunk past the dataset's extent. Returns `false` if a chunk cannot be read, or cannot
    /// be decoded to the size of a chunk.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the layout, the chunk index, or an element is malformed.
    fn collect_chunked_collections(
        &self,
        spec: RawReadSpec<'_>,
        slots: &ReferenceSlots,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, FormatError> {
        let element_size = u64::from(slots.element_size.get());
        let mut complete = true;
        crate::chunked_read::visit_decoded_chunks_from_source(
            &self.opened_source().physical_view().stored(),
            spec,
            self.widths(),
            |chunk| {
                let Ok(bytes) = chunk else {
                    complete = false;
                    return Ok(());
                };
                self.collect_element_collections(
                    bytes,
                    ElementCount::new(bytes.len() as u64 / element_size),
                    slots,
                    referenced,
                )
            },
        )?;
        Ok(complete)
    }

    /// Collects global heap references from an object's dense attributes.
    ///
    /// Returns `false` if a record in the storage is shared, or if
    /// [`collect_attribute_collections`](Self::collect_attribute_collections) returns `false` for
    /// an attribute.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the attribute info message, the storage, or an attribute is
    /// malformed.
    fn collect_dense_attribute_collections(
        &self,
        data: &[u8],
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, FormatError> {
        let info = AttributeInfoMessage::decode_prefix(data, self.widths().offsets)?.into_value();
        let Some(heap) = info.fractal_heap_address() else {
            return Ok(true);
        };
        let mut shared_records = false;
        let mut complete = true;
        let opened = self.opened_source();
        let stored = opened.physical_view().stored();
        hdf5_pure_metadata::__private::attribute::visit_dense_attribute_messages_from_source(
            &stored,
            AccessMode::ReadWrite,
            &info,
            heap,
            self.widths(),
            None,
            |flags| {
                shared_records |= flags.is_shared();
                !flags.is_shared()
            },
            |data, _creation_index| {
                complete &= self
                    .collect_attribute_collections(BorrowedBody::exact_object(data), referenced)?;
                Ok(())
            },
        )?;
        Ok(complete && !shared_records)
    }

    /// Collects global heap references from an attribute's elements.
    ///
    /// Returns `false` if the attribute has a shared datatype or dataspace, or if
    /// [`HeapReferences::of`] returns [`HeapReferences::Unsupported`] for its datatype.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the attribute message or one of its variable-length elements
    /// is malformed.
    fn collect_attribute_collections(
        &self,
        body: BorrowedBody<'_>,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<bool, FormatError> {
        let attribute = match hdf5_pure_metadata::__private::attribute::decode_attribute(
            body,
            AttributeContext::without_resolver(self.widths()),
        ) {
            Ok(attribute) => attribute,
            Err(FormatError::UnresolvedSharedMessage(_)) => return Ok(false),
            Err(error) => return Err(error),
        };
        self.collect_parsed_attribute_collections(&attribute, referenced)
    }

    /// Decodes variable-length references at `slots` in the first `count` elements of `raw`.
    ///
    /// Passes each non-null checked identity to `referenced`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if `count` exceeds [`usize::MAX`],
    /// [`FormatError::OffsetOverflow`] if `count` elements exceed [`usize::MAX`] bytes,
    /// [`FormatError::UnexpectedEof`] if `raw` holds fewer than `count` elements, and the errors
    /// of [`GlobalHeapReference::resolve`] for a malformed reference.
    fn collect_element_collections(
        &self,
        raw: &[u8],
        count: ElementCount,
        ReferenceSlots {
            element_size,
            vlen_slots,
        }: &ReferenceSlots,
        referenced: &mut impl HeapReferenceSink,
    ) -> Result<(), FormatError> {
        let element_size = NonZeroU64::from(*element_size);
        let stride = element_size.get().to_usize()?;
        let len = count
            .to_usize()?
            .checked_mul(stride)
            .ok_or(FormatError::OffsetOverflow {
                offset: count.get(),
                length: element_size.get(),
            })?;
        let elements = raw.get(..len).ok_or(FormatError::UnexpectedEof {
            expected: len,
            available: raw.len(),
        })?;
        for element in elements.chunks_exact(stride) {
            for (descriptor, _) in vlen_slots.slots_in(element) {
                let parsed = VariableLengthDescriptor::decode_prefix(
                    &element[descriptor],
                    self.widths().offsets,
                )?
                .into_value();
                if let Some(id) =
                    GlobalHeapReference::resolve(parsed, self.context.address_map())?.id()
                {
                    referenced.record(id);
                }
            }
        }
        Ok(())
    }
}

/// How an element of a datatype refers to global heap objects.
enum HeapReferences {
    /// An element is free of file addresses.
    Absent,
    /// Every file address in an element is in one of the variable-length references of
    /// [`ReferenceSlots`].
    Located(ReferenceSlots),
    /// An element holds a file address the analysis does not locate, such as an object reference
    /// or a sequence of variable-length strings.
    Unsupported,
}

impl HeapReferences {
    /// Returns how a stored element at `offsets` refers to global heap objects.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroSizedDatatype`] if the size of `datatype` is 0, it holds a file
    /// address, and the analysis locates each one. Returns stored-size and slot-field errors from
    /// [`datatype::stored_element_size`] and [`format::embedded_vlen_slots`],
    /// including platform-size errors.
    fn of(datatype: &Datatype, offsets: OffsetWidth) -> Result<Self, FormatError> {
        if !hdf5_pure_format::__private::datatype_holds_file_address(datatype) {
            return Ok(Self::Absent);
        }
        if holds_unlocated_address(datatype) {
            return Ok(Self::Unsupported);
        }
        let element_size = datatype::stored_element_size(datatype, offsets)?;
        Ok(match format::embedded_vlen_slots(datatype, offsets)? {
            Some(vlen_slots) => Self::Located(ReferenceSlots {
                element_size,
                vlen_slots,
            }),
            None => Self::Unsupported,
        })
    }
}

/// The dataset content selected for global heap reference collection.
pub(super) enum DatasetReferenceScope {
    /// Stored elements, excluding the fill value.
    Values,
    /// Stored elements and the fill value.
    ValuesAndFill,
}

/// The positions of the variable-length references in an element of a datatype.
struct ReferenceSlots {
    /// The size in bytes of an element.
    element_size: NonZeroU32,
    vlen_slots: EmbeddedVlenSlots,
}

/// Returns whether `datatype` holds a file address the analysis does not locate: a reference, or
/// a variable-length type whose base type holds a file address.
fn holds_unlocated_address(datatype: &Datatype) -> bool {
    match datatype {
        Datatype::VariableLength(kind) => {
            hdf5_pure_format::__private::datatype_holds_file_address(kind.base_type())
        }
        Datatype::Compound(compound) => compound
            .members()
            .iter()
            .any(|member| holds_unlocated_address(member.datatype())),
        Datatype::Array(array) => holds_unlocated_address(array.base_type()),
        Datatype::Enumeration(datatype) => holds_unlocated_address(datatype.base_type()),
        _ => hdf5_pure_format::__private::datatype_holds_file_address(datatype),
    }
}

/// The number of elements the analysis reads from a contiguous dataset at a time.
// The literal is non-zero, and the `unwrap` in a constant is evaluated at compile time.
const ELEMENT_BATCH: NonZeroU64 = NonZeroU64::new(4096).unwrap();

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
