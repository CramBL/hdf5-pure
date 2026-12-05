//! The attributes of an object, read through its object header.
//!
//! In compact storage the object header stores one Attribute message per attribute, and in dense
//! storage the reader selects the object's attribute heap or the file's shared-message heap from
//! each index record's flags. The version 0 Attribute Info message stores the object's heap address
//! and is defined in "The Attribute Info Message" of the [format specification, version 4.0][spec].
//! A parsed message is an [`AttributeMessage`].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo

use alloc::collections::BTreeSet;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use hdf5_pure_core::__private::{NonEmptyRange, ReadAt};
use hdf5_pure_core::PhysicalAddress;
pub use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::DenseAttrCreationOrder;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::{AttributeContext, read};
use hdf5_pure_format::__private::{BTREE_V2_ATTRIBUTE_CREATION_ORDER, BTREE_V2_ATTRIBUTE_NAME};
use hdf5_pure_format::__private::{
    DenseAttributeRecord, DenseAttributeTarget, FractalHeapIdLayout,
};

use crate::access_mode::AccessMode;
use crate::address::StoredAddress;
#[cfg(test)]
use crate::address::StoredAddressExt;
use crate::attribute_info::{AttributeCreationOrderIndex, AttributeInfoMessage};
use crate::attribute_policy::{AttributePolicy, AttributeStorage};
use crate::btree::v2 as btree_v2;
use crate::btree::v2::BTreeV2Header;
use crate::btree::v2::BTreeV2Source;
use crate::convert::Narrow;
use crate::datatype::Datatype;
use crate::dense_storage::{self, DenseIndex};
use crate::error::FormatError;
use crate::fractal_heap;
#[cfg(test)]
use crate::fractal_heap::FractalHeapHeader;
use crate::fractal_heap::HeapObjectReader;
use crate::fractal_heap::HeapSource;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::ObjectHeader;
use crate::shared_message::SharedResolver;
use crate::shared_message::SourceResolver;
use crate::shared_message::StoredResolver;
use crate::sohm::{self, SohmTable};
use crate::source::PhysicalView;
use crate::source::StoredBytes;
#[cfg(test)]
use crate::source::StoredView;
use crate::width::{FormatWidths, OffsetWidth};

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

/// Checked attribute metadata, storage kind, sorted messages, and creation-order state.
pub(crate) struct InspectedAttributeCollection {
    /// The object header prefix, or [`ObjectHeaderPrefix::PLAIN`] for version 1 headers.
    pub(crate) prefix: ObjectHeaderPrefix,
    /// The attribute phase-change policy derived from [`prefix`](Self::prefix).
    pub(crate) policy: AttributePolicy,
    /// Whether the object stores attributes in compact or dense storage.
    pub(crate) storage: AttributeStorage,
    /// Attribute messages sorted by name with duplicates rejected.
    pub(crate) messages: Vec<AttributeMessage>,
    /// The attribute creation-order tracking and indexing state aligned with
    /// [`messages`](Self::messages).
    pub(crate) creation: DenseAttrCreationOrder,
}

/// An error returned while checking an object's attribute collection and creation-order metadata.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum AttributeCollectionError {
    /// The derived next creation index exceeds [`u16::MAX`].
    CreationCounterOverflow,
    /// The object header prefix indexes creation order without tracking it, or its flags disagree
    /// with the Attribute Info message.
    CreationOrderMetadataMismatch,
    /// A policy, Attribute Info, duplicate-name, or creation-counter format error.
    Format(FormatError),
    /// A tracked attribute does not have a stored creation index.
    MissingCreationIndex,
}

impl From<FormatError> for AttributeCollectionError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

/// Returns whether the Attribute Info message in `body` describes compact or dense storage.
///
/// An undefined fractal heap address denotes [`AttributeStorage::Compact`], and a defined address
/// denotes [`AttributeStorage::Dense`]. The address fields of a version 0 message are defined in
/// "The Attribute Info Message" of the [format specification, version 4.0][spec].
///
/// # Errors
///
/// Returns [`FormatError`] if `body` is not a valid Attribute Info message prefix.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
pub(crate) fn inspect_attribute_info_storage(
    offsets: OffsetWidth,
    body: &[u8],
) -> Result<AttributeStorage, FormatError> {
    let info = AttributeInfoMessage::decode_prefix(body, offsets)?;
    Ok(if info.value().fractal_heap_address().is_some() {
        AttributeStorage::Dense
    } else {
        AttributeStorage::Compact
    })
}

/// Checks an object's attribute storage, policy, unique names, and creation-order metadata.
///
/// Sorts `stored` by attribute name and rejects duplicate names. Uses [`ObjectHeaderPrefix::PLAIN`]
/// for version 1 headers. When the header prefix tracks creation order, checks that every attribute
/// has a unique creation index below the stored or derived next creation index.
///
/// # Errors
///
/// Returns [`AttributeCollectionError::CreationOrderMetadataMismatch`] if header prefix flags
/// index creation order without tracking it or disagree with the Attribute Info message,
/// [`AttributeCollectionError::MissingCreationIndex`] if a tracked attribute does not have a
/// creation index, [`AttributeCollectionError::CreationCounterOverflow`] if the derived next
/// creation index exceeds [`u16::MAX`], or [`AttributeCollectionError::Format`] for policy,
/// Attribute Info, duplicate-name, or creation-counter errors.
pub(crate) fn inspect_attribute_collection(
    header: &ObjectHeader,
    mut stored: Vec<StoredAttribute>,
    offset_width: OffsetWidth,
) -> Result<InspectedAttributeCollection, AttributeCollectionError> {
    let prefix = header.prefix.unwrap_or(ObjectHeaderPrefix::PLAIN);
    let policy = AttributePolicy::from_prefix(prefix.attribute_phase_change)?;
    let info = find_attribute_info(header, offset_width)?;
    if (prefix.layout.indexes_creation_order() && !prefix.layout.tracks_creation_order())
        || info.as_ref().is_some_and(|info| {
            info.max_creation_index().is_some() != prefix.layout.tracks_creation_order()
                || info.indexes_creation_order() != prefix.layout.indexes_creation_order()
        })
    {
        return Err(AttributeCollectionError::CreationOrderMetadataMismatch);
    }
    let storage = if info
        .as_ref()
        .is_some_and(|info| info.fractal_heap_address().is_some())
    {
        AttributeStorage::Dense
    } else {
        AttributeStorage::Compact
    };
    stored.sort_by(|left, right| left.message.name.cmp(&right.message.name));
    for pair in stored.windows(2) {
        if pair[0].message.name == pair[1].message.name {
            return Err(FormatError::DuplicateAttributeName(pair[0].message.name.clone()).into());
        }
    }
    let creation = if prefix.layout.tracks_creation_order() {
        let indices = stored
            .iter()
            .map(|attribute| {
                attribute
                    .creation_index
                    .ok_or(AttributeCollectionError::MissingCreationIndex)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let max = match info.as_ref().and_then(|info| info.max_creation_index()) {
            Some(max) => max,
            None => match indices.iter().max() {
                Some(index) => index
                    .checked_add(1)
                    .ok_or(AttributeCollectionError::CreationCounterOverflow)?,
                None => 0,
            },
        };
        let mut seen = BTreeSet::new();
        for &index in &indices {
            if index >= max {
                return Err(
                    FormatError::InvalidAttributeCreationCounter { index, next: max }.into(),
                );
            }
            if !seen.insert(index) {
                return Err(FormatError::DuplicateAttributeCreationIndex(u32::from(index)).into());
            }
        }
        DenseAttrCreationOrder::Tracked {
            indices,
            max,
            indexed: prefix.layout.indexes_creation_order(),
        }
    } else {
        DenseAttrCreationOrder::Untracked
    };
    Ok(InspectedAttributeCollection {
        prefix,
        policy,
        storage,
        messages: stored
            .into_iter()
            .map(|attribute| attribute.message)
            .collect(),
        creation,
    })
}

/// Returns the v2 B-tree allocations owned by a dense attribute set.
///
/// "The Attribute Info Message" of the [format specification, version 4.0][spec] identifies a
/// fractal heap, a version 2 B-tree name index, and optionally a creation-order index. The name
/// index uses client type 8 and the creation-order index uses client type 9. Only the two index
/// allocations participate in this ownership proof. The fractal heap remains outside it.
///
/// The complete set is proven before it is returned. If both indexes exist, their allocations must
/// be disjoint. A creation-order index is followed only when the Attribute Info message says that
/// creation order is indexed and supplies its address.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeNodeType`] if either index has the wrong client type. Returns
/// the structural error from the version 2 B-tree storage walker if an index cannot be enumerated
/// completely. Returns [`FormatError::InvalidBTreeV2Signature`] if the two indexes overlap or an
/// index allocation contains the fractal-heap header address.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
pub(crate) fn collect_dense_attribute_index_storage_extents(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    attr_info: &AttributeInfoMessage,
    widths: FormatWidths,
) -> Result<Vec<NonEmptyRange<StoredAddress>>, FormatError> {
    let Some(fractal_heap_address) = attr_info.fractal_heap_address() else {
        return Ok(Vec::new());
    };
    let Some(name_address) = attr_info.btree_name_index_address() else {
        return Ok(Vec::new());
    };

    let mut indexes = Vec::with_capacity(2);
    indexes.push(DenseIndex::new(name_address, BTREE_V2_ATTRIBUTE_NAME));
    if let AttributeCreationOrderIndex::Defined(address) = attr_info.creation_order_index() {
        indexes.push(DenseIndex::new(address, BTREE_V2_ATTRIBUTE_CREATION_ORDER));
    }
    dense_storage::collect_dense_index_storage_extents_from_source(
        source,
        fractal_heap_address,
        indexes,
        widths,
    )
}

/// Extract all (compact) attribute messages from an object header.
///
/// Only used by tests. The reader uses [`extract_attributes_full_from_bytes`] (which also
/// handles dense storage). Gated so it is not shipped as dead code.
#[cfg(test)]
pub fn extract_attributes(
    header: &ObjectHeader,
    widths: FormatWidths,
) -> Result<Vec<AttributeMessage>, FormatError> {
    let mut attrs = Vec::new();
    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            attrs.push(decode_attribute(
                body,
                AttributeContext::without_resolver(widths),
            )?);
        }
    }
    Ok(attrs)
}

/// Reads compact and dense attributes, resolving their shared messages.
///
/// Borrows heap and index metadata from the resident image. Read-write access requires full
/// direct-block checksum validation when reading a checksummed managed heap object.
///
/// # Errors
///
/// Returns the attribute, index, heap, and shared-message parsing errors as [`FormatError`].
pub fn extract_attributes_full_from_bytes(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    widths: FormatWidths,
    sohm: Option<&SohmTable>,
) -> Result<Vec<AttributeMessage>, FormatError> {
    let resolver = StoredResolver::new(source, access_mode, widths, sohm);
    let mut attrs = Vec::new();

    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            let attr = if msg.flags.is_shared() {
                // The whole attribute message is shared: resolve the reference to
                // get the message, which may itself name a committed datatype.
                let resolved = resolver.resolve_body(body, widths, MessageType::ATTRIBUTE)?;
                decode_attribute(resolved.as_body(), AttributeContext::new(widths, &resolver))?
            } else {
                decode_attribute(body, AttributeContext::new(widths, &resolver))?
            };
            attrs.push(attr);
        }
    }

    let attr_info = find_attribute_info(header, widths.offsets)?;
    if let Some(info) = attr_info
        && let Some(fh_addr) = info.fractal_heap_address()
    {
        let dense_attrs =
            extract_dense_attributes_from_bytes(source, access_mode, &info, fh_addr, widths, sohm)?;
        attrs.extend(dense_attrs);
    }

    Ok(attrs)
}

/// Reads compact and dense attributes through `source`.
///
/// Resolves heap and shared-message addresses using the address map of `source`.
///
/// # Errors
///
/// Returns the errors of [`extract_stored_attributes`].
pub fn extract_attributes_full(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    sohm: Option<&SohmTable>,
) -> Result<Vec<AttributeMessage>, FormatError> {
    Ok(
        extract_stored_attributes(source, access_mode, header, sohm)?
            .into_iter()
            .map(|a| a.message)
            .collect(),
    )
}

/// An attribute as its object stores it, with the creation index the storage
/// records for it.
#[derive(Debug, Clone)]
pub struct StoredAttribute {
    /// The attribute itself.
    pub message: AttributeMessage,
    /// Its creation index: the object-header message record's field for a
    /// compact attribute, the name index record's for a dense one. `None`
    /// where the object does not track attribute creation order.
    pub creation_index: Option<u16>,
}

/// Reads attributes and their creation indexes through `source`.
///
/// Resolves heap and shared-message addresses using the address map of `source`.
/// Object-header records store creation indexes for compact attributes, and B-tree records
/// for dense attributes. Checks complete datatype and dataspace fields before decoding the
/// datatype. [`extract_stored_attributes_with`] supports earlier datatype inspection.
///
/// # Errors
///
/// Returns the parser error if an attribute message, a shared reference, or dense storage is
/// malformed, and the source error if a read fails.
pub fn extract_stored_attributes(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    sohm: Option<&SohmTable>,
) -> Result<Vec<StoredAttribute>, FormatError> {
    let widths = source.widths();
    extract_stored_attributes_parsing(source, access_mode, header, sohm, |body, resolver| {
        decode_attribute(body, AttributeContext::new(widths, resolver))
    })
}

/// Reads stored attributes after inspecting each resolved datatype.
///
/// Calls `inspect` before parsing each attribute's dataspace or copying its values. Resolves shared
/// fields once during that parse. Retains creation indexes from compact or dense storage.
///
/// # Errors
///
/// Returns the error from `inspect`, or the source and parsing errors of
/// [`extract_stored_attributes`].
pub(crate) fn extract_stored_attributes_with(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    sohm: Option<&SohmTable>,
    mut inspect: impl FnMut(&Datatype) -> Result<(), FormatError>,
) -> Result<Vec<StoredAttribute>, FormatError> {
    let widths = source.widths();
    extract_stored_attributes_parsing(source, access_mode, header, sohm, |body, resolver| {
        decode_attribute(
            body,
            AttributeContext::new(widths, resolver).screening_datatype(&mut inspect),
        )
    })
}

/// Reads compact and dense storage through one attribute parser.
///
/// Calls `parse` once per attribute with the resolved message body and a resolver for shared
/// fields. The caller selects complete-field parsing or early datatype inspection. Retains
/// creation indexes from the object-header or name-index record.
///
/// # Errors
///
/// Returns source-read or metadata errors, or the error from `parse`.
fn extract_stored_attributes_parsing(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    sohm: Option<&SohmTable>,
    mut parse: impl FnMut(
        BorrowedBody<'_>,
        &dyn SharedResolver,
    ) -> Result<AttributeMessage, FormatError>,
) -> Result<Vec<StoredAttribute>, FormatError> {
    let widths = source.widths();
    let resolver = SourceResolver::new(source, access_mode, sohm);
    let mut attrs = Vec::new();

    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            let attr = if msg.flags.is_shared() {
                let resolved = resolver.resolve_body(body, widths, MessageType::ATTRIBUTE)?;
                parse(resolved.as_body(), &resolver)?
            } else {
                parse(body, &resolver)?
            };
            attrs.push(StoredAttribute {
                message: attr,
                creation_index: msg.creation_order,
            });
        }
    }

    let attr_info = find_attribute_info(header, widths.offsets)?;
    if let Some(info) = attr_info
        && let Some(fh_addr) = info.fractal_heap_address()
    {
        let dense_attrs =
            extract_dense_attributes(source, access_mode, &info, fh_addr, sohm, &mut parse)?;
        attrs.extend(dense_attrs);
    }

    Ok(attrs)
}

/// Find and parse the Attribute Info message from an object header.
fn find_attribute_info(
    header: &ObjectHeader,
    offset_width: OffsetWidth,
) -> Result<Option<AttributeInfoMessage>, FormatError> {
    for (msg, body) in header.message_bodies() {
        if msg.msg_type == MessageType::ATTRIBUTE_INFO {
            let info = body
                .decode::<AttributeInfoMessage>(offset_width)?
                .into_value();
            return Ok(Some(info));
        }
    }
    Ok(None)
}

/// Reads attributes through the name index, selecting each message's private or shared heap.
///
/// Private messages are read from `fh_addr`, and shared messages from the Attribute index in
/// `sohm`. Datatype and dataspace references within either message are resolved afterward.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if `attr_info` contains no B-tree name index address,
/// [`FormatError::InvalidBTreeNodeType`] if the name index's client type is not 8,
/// [`FormatError::UnsupportedSohmReference`] if a shared record has no shared-message table,
/// and [`FormatError::SohmIndexMissing`] if its Attribute index or heap is absent. Returns the
/// parser error if a record, heap, or Attribute message is malformed, and
/// [`FormatError::TrailingMetadataBytes`] if bytes follow an Attribute message in its heap object.
fn extract_dense_attributes_from_bytes(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: StoredAddress,
    widths: FormatWidths,
    sohm: Option<&SohmTable>,
) -> Result<Vec<AttributeMessage>, FormatError> {
    let heap_source = HeapSource::resident(source);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;

    let btree_addr = attr_info
        .btree_name_index_address()
        .ok_or(FormatError::UnexpectedEof {
            expected: 1,
            available: 0,
        })?;
    let btree_hdr = BTreeV2Header::parse_at(
        source.metadata_frame().bytes(),
        btree_addr.get().to_usize()?,
        widths,
    )?;
    if btree_hdr.tree_type != BTREE_V2_ATTRIBUTE_NAME {
        return Err(FormatError::InvalidBTreeNodeType(btree_hdr.tree_type));
    }
    let records = btree_v2::collect_btree_v2_records(source, &btree_hdr, widths.offsets)?;

    let resolver = StoredResolver::new(source, access_mode, widths, sohm);
    let layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let mut heap = HeapObjectReader::new(heap_source, &fh, fh_addr, access_mode, widths);
    let mut attrs = Vec::new();
    for record in &records {
        let record =
            DenseAttributeRecord::parse(&record.data, btree_hdr.tree_type, fh.heap_id_length)?;
        let attr_data = match record.target(&layout)? {
            DenseAttributeTarget::Private(id) => heap.read(id.id())?,
            DenseAttributeTarget::Shared(id) => sohm::read_heap_message(
                source,
                access_mode,
                sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                MessageType::ATTRIBUTE,
                id.bytes(),
                widths,
            )?,
        };

        // The data in the heap is a complete attribute message, and it names a
        // committed datatype the same way a compact one does.
        attrs.push(decode_attribute(
            BorrowedBody::exact_object(&attr_data),
            AttributeContext::new(widths, &resolver),
        )?);
    }

    Ok(attrs)
}

/// Reads dense attributes and creation indexes through `source`.
///
/// Calls `parse` with each heap object as a standalone body and a resolver for embedded datatype
/// and dataspace references through the [`ReadAt`]. Retains creation indexes from the
/// name-index record.
///
/// # Errors
///
/// Returns errors from [`visit_dense_attribute_messages_from_source`] or `parse`.
fn extract_dense_attributes(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: StoredAddress,
    sohm: Option<&SohmTable>,
    parse: &mut impl FnMut(
        BorrowedBody<'_>,
        &dyn SharedResolver,
    ) -> Result<AttributeMessage, FormatError>,
) -> Result<Vec<StoredAttribute>, FormatError> {
    let widths = source.widths();
    let resolver = SourceResolver::new(source, access_mode, sohm);
    let mut attrs = Vec::new();
    let stored = source.stored();
    visit_dense_attribute_messages_from_source(
        &stored,
        access_mode,
        attr_info,
        fh_addr,
        widths,
        sohm,
        |_flags| true,
        |data, creation_index| {
            attrs.push(StoredAttribute {
                message: parse(BorrowedBody::exact_object(data), &resolver)?,
                creation_index,
            });
            Ok(())
        },
    )?;
    Ok(attrs)
}

/// Reads selected dense attribute messages through the name index.
///
/// A type 8 record of a version 2 B-tree stores message flags after the heap ID, as defined
/// in "Version 2 B-trees" of the [format specification, version 4.0][spec].
///
/// Calls `select` with each record's message flags before reading its heap object. Calls
/// `visit` with each selected message's bytes and optional creation index. Selected shared
/// messages are read through `sohm`. The reader decodes IDs and reads heap objects only for
/// selected records.
///
/// Reads heap and index metadata through [`ReadAt::read_metadata`].
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if the name index is missing or a record is truncated,
/// and [`FormatError::InvalidBTreeNodeType`] if the name index's client type is not 8.
/// Returns [`FormatError::UnsupportedSohmReference`] if a selected shared record has no
/// shared-message table, and [`FormatError::SohmIndexMissing`] if its Attribute index or heap
/// is absent. Returns the parser error if the index or heap cannot be read, or the error from
/// `visit`.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
pub(crate) fn visit_dense_attribute_messages_from_source(
    source: &dyn ReadAt<StoredAddress>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: StoredAddress,
    widths: FormatWidths,
    sohm: Option<&SohmTable>,
    mut select: impl FnMut(MessageFlags) -> bool,
    mut visit: impl FnMut(&[u8], Option<u16>) -> Result<(), FormatError>,
) -> Result<(), FormatError> {
    let heap_source = HeapSource::new(source);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;

    let btree_addr = attr_info
        .btree_name_index_address()
        .ok_or(FormatError::UnexpectedEof {
            expected: 1,
            available: 0,
        })?;
    let btree_hdr = BTreeV2Header::parse_from_source(source, btree_addr, widths)?;
    if btree_hdr.tree_type != BTREE_V2_ATTRIBUTE_NAME {
        return Err(FormatError::InvalidBTreeNodeType(btree_hdr.tree_type));
    }
    let records = btree_v2::collect_btree_v2_records_from_source(
        &BTreeV2Source::new(source),
        &btree_hdr,
        widths.offsets,
    )?;

    let layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let mut heap = HeapObjectReader::new(heap_source, &fh, fh_addr, access_mode, widths);
    for record in &records {
        let record =
            DenseAttributeRecord::parse(&record.data, btree_hdr.tree_type, fh.heap_id_length)?;
        if !select(record.flags()) {
            continue;
        }
        let attr_data = match record.target(&layout)? {
            DenseAttributeTarget::Private(id) => heap.read(id.id())?,
            DenseAttributeTarget::Shared(id) => sohm::read_heap_message_from_source(
                source,
                access_mode,
                sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                MessageType::ATTRIBUTE,
                id.bytes(),
                widths,
            )?,
        };
        let creation_index = attr_info
            .max_creation_index()
            .and_then(|_| u16::try_from(record.creation_order()).ok());
        visit(&attr_data, creation_index)?;
    }
    Ok(())
}

/// Decodes the Attribute message in `body` under the rules of its origin.
///
/// A message in an object header record may have bytes after its values. A message in a
/// standalone object, such as an object in the dense attribute heap or the shared-message heap,
/// must end at the last byte of the object.
///
/// # Errors
///
/// Returns the errors of [`BorrowedBody::decode`] for a [`read::Attribute`].
pub(crate) fn decode_attribute<'a>(
    body: BorrowedBody<'a>,
    context: AttributeContext<'a>,
) -> Result<AttributeMessage, FormatError> {
    Ok(body
        .decode::<read::Attribute>(context)?
        .into_value()
        .into_message())
}

#[cfg(test)]
mod tests {
    use core::cell::RefCell;
    use core::num::NonZeroU64;

    use hdf5_pure_format::__private::AttributeRecord;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_format::__private::ObjectHeaderVersion;
    use rstest::rstest;
    use test_util::btree::v2 as btree_v2;
    use test_util::bytes as test_bytes;
    use test_util::checksum as test_checksum;
    use test_util::dataspace;
    use test_util::datatype;
    use test_util::fractal_heap as heap_fixture;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::AddressMap;
    use crate::address::BaseAddress;
    use crate::address::BaseAddressExt;
    use crate::address::DecodedStoredAddress;
    use crate::address::ImageFormat;
    use crate::data_read;
    use crate::fractal_heap::test_source::ObservedSource;
    use crate::message_flags::MessageFlags;
    use crate::source;
    use crate::source::BytesSource;
    #[cfg(feature = "std")]
    use crate::source::MetadataCacheConfig;
    #[cfg(feature = "std")]
    use crate::source::MetadataCachingSource;
    use crate::source::PhysicalBytes;
    use crate::source::Source;

    // "Fractal Heap" of the format specification, version 4.0, defines tiny heap ID type 2
    // in bits 4 and 5. Zero length bits encode a one-byte object.
    const TINY_ID_TAG: u8 = 0x20;

    const WIDTHS: Widths = Widths::EIGHT;
    const NODE_SIZE: u64 = 512;
    const NAME_RECORD_SIZE: u16 = AttributeRecord::name_record_size(8);
    const DENSE_BLOCK_ADDRESS: u64 = 0x600;

    fn shared_dense_record_fixture() -> (Vec<u8>, AttributeInfoMessage, FormatWidths) {
        let mut header = heap_fixture::Header::new(0xFFFF).build(WIDTHS);
        test_bytes::set_u16_at(&mut header, 5, 8);
        let len = header.len();
        test_checksum::restamp(&mut header, 0, len);
        let mut image = vec![0; 0x500];
        image[..header.len()].copy_from_slice(&header);
        let info = place_one_name_record(
            &mut image,
            &[TINY_ID_TAG, b'a', 0, 0, 0, 0, 0, 0],
            MessageFlags::SHARED,
            Some(42),
        );
        (image, info, FormatWidths::from_sizes(8, 8).unwrap())
    }

    fn place_one_name_record(
        image: &mut [u8],
        heap_id: &[u8],
        flags: MessageFlags,
        creation_index: Option<u16>,
    ) -> AttributeInfoMessage {
        let record = btree_v2::attribute_name_record(
            heap_id,
            flags.get(),
            creation_index.map_or(0, u32::from),
            9,
        );
        let index = btree_v2::Header::new(BTREE_V2_ATTRIBUTE_NAME, NAME_RECORD_SIZE, 0x300, 1)
            .build(WIDTHS);
        let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);
        image[0x200..0x200 + index.len()].copy_from_slice(&index);
        image[0x300..0x300 + leaf.len()].copy_from_slice(&leaf);
        AttributeInfoMessage::new(
            OffsetWidth::Eight,
            creation_index,
            DecodedStoredAddress::Defined(StoredAddress::new(0)),
            DecodedStoredAddress::Defined(StoredAddress::new(0x200)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap()
    }

    #[rstest]
    #[case::creation_order(BTREE_V2_ATTRIBUTE_CREATION_ORDER)]
    #[case::links(btree_v2::LINK_NAME_TYPE)]
    fn dense_attribute_name_indexes_require_the_name_client(
        #[case] tree_type: u8,
        #[values(false, true)] streaming: bool,
    ) {
        let (mut image, info, widths) = shared_dense_record_fixture();
        let index = btree_v2::Header::new(tree_type, NAME_RECORD_SIZE, 0x300, 1).build(WIDTHS);
        image[0x200..0x200 + index.len()].copy_from_slice(&index);
        let error = if streaming {
            extract_dense_attributes(
                PhysicalView::with_format(
                    image.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::ZERO,
                None,
                &mut |body, resolver| {
                    decode_attribute(body, AttributeContext::new(widths, resolver))
                },
            )
            .unwrap_err()
        } else {
            extract_dense_attributes_from_bytes(
                source::zero_base_bytes(&image),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::ZERO,
                widths,
                None,
            )
            .unwrap_err()
        };
        assert_eq!(error, FormatError::InvalidBTreeNodeType(tree_type));
    }

    #[rstest]
    #[case::buffered_without_table(false, None)]
    #[case::source_without_table(true, None)]
    #[case::buffered_without_index(false, Some(SohmTable { indexes: vec![] }))]
    #[case::source_without_index(true, Some(SohmTable { indexes: vec![] }))]
    #[case::buffered_without_heap(false, Some(attribute_shared_table(None)))]
    #[case::source_without_heap(true, Some(attribute_shared_table(None)))]
    fn selected_shared_dense_records_report_shared_storage_errors(
        #[case] streaming: bool,
        #[case] table: Option<SohmTable>,
        #[values(0, 512)] base: usize,
    ) {
        let (image, info, widths) = shared_dense_record_fixture();
        let mut physical = vec![0; base];
        physical.extend_from_slice(&image);
        let expected = if table.is_some() {
            FormatError::SohmIndexMissing(MessageType::ATTRIBUTE.to_u16())
        } else {
            FormatError::UnsupportedSohmReference
        };
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let error = if streaming {
            extract_dense_attributes(
                PhysicalView::with_format(physical.as_slice(), ImageFormat::new(widths, addresses)),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::new(0),
                table.as_ref(),
                &mut |body, resolver| {
                    decode_attribute(body, AttributeContext::new(widths, resolver))
                },
            )
            .unwrap_err()
        } else {
            extract_dense_attributes_from_bytes(
                PhysicalBytes::for_test(&physical, addresses)
                    .stored()
                    .unwrap(),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::new(0),
                widths,
                table.as_ref(),
            )
            .unwrap_err()
        };
        assert_eq!(error, expected);
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::userblock(512)]
    fn dense_attribute_selectors_skip_shared_records_before_heap_access(#[case] base: usize) {
        let (image, info, widths) = shared_dense_record_fixture();
        let mut physical = vec![0; base];
        physical.extend_from_slice(&image);
        let source = CountingSource::new(physical);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let mut selected = Vec::new();
        visit_dense_attribute_messages_from_source(
            &StoredView::for_test(&source, addresses),
            AccessMode::ReadWrite,
            &info,
            StoredAddress::new(0),
            widths,
            None,
            |flags| {
                selected.push(flags);
                !flags.is_shared()
            },
            |_, _| panic!("a skipped record must not be visited"),
        )
        .unwrap();
        assert_eq!(selected, [MessageFlags::SHARED]);
        assert_eq!(
            *source.reads.borrow(),
            [
                base as u64,
                base as u64,
                (base + 0x200) as u64,
                (base + 0x300) as u64
            ]
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::borrowed(false)]
    #[case::owned(true)]
    fn dense_visits_preserve_metadata_owners_ranges_and_cache_admission(
        #[case] owned: bool,
        #[values(0, 512)] base: usize,
    ) {
        let (image, info, widths) = shared_dense_record_fixture();
        let mut physical = vec![0; base];
        physical.extend_from_slice(&image);
        let borrowed = BytesSource::new(&physical);
        let mut allocating = CountingSource::new(physical.clone());
        allocating.origin = 37;
        let source: &dyn Source = if owned { &allocating } else { &borrowed };
        let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(4096));
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let stored = StoredView::for_test(&cached, addresses);
        let table = attribute_shared_table(Some(StoredAddress::new(0)));
        let mut observed = Vec::new();
        let mut visit = || {
            visit_dense_attribute_messages_from_source(
                &stored,
                AccessMode::ReadOnly,
                &info,
                StoredAddress::new(0),
                widths,
                Some(&table),
                |_| true,
                |data, order| {
                    observed.push((data.to_vec(), order));
                    Ok(())
                },
            )
        };
        visit().unwrap();
        visit().unwrap();
        assert_eq!(
            observed,
            [(b"a".to_vec(), Some(42)), (b"a".to_vec(), Some(42))]
        );
        let stats = cached.metadata_cache_stats().unwrap();
        assert_eq!(
            (stats.hits(), stats.misses(), stats.entries()),
            if owned { (8, 4, 4) } else { (0, 12, 0) }
        );
        let len = btree_v2::NODE_PREFIX + usize::from(NAME_RECORD_SIZE) + test_checksum::CHECKSUM;
        let metadata = stored
            .read_metadata(StoredAddress::new(0x300), len)
            .unwrap();
        assert_eq!(metadata.as_ref(), &image[0x300..0x300 + len]);
        assert_eq!(
            metadata.offset(),
            (base + 0x300) as u64 + if owned { 37 } else { 0 }
        );
        assert_eq!(metadata.shared().is_some(), owned);
        if !owned {
            assert_eq!(metadata.as_ptr(), physical[base + 0x300..].as_ptr());
        }
        let retained = metadata.shared();
        drop(metadata);
        drop(cached);
        if let Some(retained) = retained {
            assert_eq!(retained.as_ref(), &image[0x300..0x300 + len]);
            assert_eq!(retained.offset(), (base + 0x300 + 37) as u64);
        }
    }

    #[rstest]
    #[case::invalid_heap(0, false, FormatError::InvalidFractalHeapSignature)]
    #[case::heap_before_missing_index(0, true, FormatError::InvalidFractalHeapSignature)]
    #[case::missing_index(0x200, true, FormatError::UnexpectedEof { expected: 1, available: 0 })]
    #[case::invalid_index(0x200, false, FormatError::InvalidBTreeV2Signature)]
    fn dense_visits_preserve_storage_error_precedence(
        #[case] corrupt_at: usize,
        #[case] missing_index: bool,
        #[case] expected: FormatError,
        #[values(0, 512)] base: usize,
    ) {
        let (mut image, mut info, widths) = shared_dense_record_fixture();
        image[corrupt_at] = 0;
        if missing_index {
            info = AttributeInfoMessage::new(
                widths.offsets,
                info.max_creation_index(),
                DecodedStoredAddress::Defined(info.fractal_heap_address().unwrap()),
                DecodedStoredAddress::Undefined,
                info.creation_order_index(),
            )
            .unwrap();
        }
        let mut physical = vec![0; base];
        physical.extend_from_slice(&image);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let source = BytesSource::new(&physical);
        assert_eq!(
            visit_dense_attribute_messages_from_source(
                &StoredView::for_test(&source, addresses),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::new(0),
                widths,
                None,
                |_| panic!("invalid storage is rejected before record selection"),
                |_, _| panic!("invalid storage is rejected before visiting messages"),
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            extract_dense_attributes_from_bytes(
                PhysicalBytes::for_test(&physical, addresses)
                    .stored()
                    .unwrap(),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::new(0),
                widths,
                None,
            )
            .unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::tracked(Some(42), Some(42))]
    #[case::untracked(None, None)]
    fn shared_dense_messages_preserve_tracked_creation_order(
        #[case] max_creation_index: Option<u16>,
        #[case] expected: Option<u16>,
    ) {
        let (image, mut info, widths) = shared_dense_record_fixture();
        info.set_max_creation_index(max_creation_index);
        let table = attribute_shared_table(Some(StoredAddress::new(0)));
        let mut observed = Vec::new();
        visit_dense_attribute_messages_from_source(
            &source::zero_base_source(&BytesSource::new(image)),
            AccessMode::ReadOnly,
            &info,
            StoredAddress::new(0),
            widths,
            Some(&table),
            |_| true,
            |data, order| {
                observed.push((data.to_vec(), order));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(observed, [(b"a".to_vec(), expected)]);
    }

    #[rstest]
    #[case::complete(&[], None)]
    #[case::trailing_bytes(&[0xa5, 0x5a], Some(2))]
    fn a_dense_attribute_ends_its_heap_object(
        #[case] tail: &[u8],
        #[case] trailing: Option<usize>,
        #[values(false, true)] streaming: bool,
    ) {
        let message = test_util::attribute::Attribute::new(
            "a",
            &datatype::f64_le(),
            &dataspace::scalar(),
            &1.5f64.to_le_bytes(),
        )
        .flags(test_util::attribute::Flags::NONE)
        .build();
        let (image, info, widths) =
            private_dense_record_fixture(&[message.as_slice(), tail].concat());
        let expected = match trailing {
            None => Ok(vec![parse(&message).unwrap()]),
            Some(trailing) => Err(FormatError::TrailingMetadataBytes {
                consumed: message.len(),
                frame_len: message.len() + trailing,
            }),
        };
        let read = if streaming {
            extract_dense_attributes(
                PhysicalView::with_format(
                    image.as_slice(),
                    ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
                ),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::ZERO,
                None,
                &mut |body, resolver| {
                    decode_attribute(body, AttributeContext::new(widths, resolver))
                },
            )
            .map(|attrs| attrs.into_iter().map(|attr| attr.message).collect())
        } else {
            extract_dense_attributes_from_bytes(
                source::zero_base_bytes(&image),
                AccessMode::ReadOnly,
                &info,
                StoredAddress::ZERO,
                widths,
                None,
            )
        };
        assert_eq!(read, expected);
    }

    fn private_dense_record_fixture(
        object: &[u8],
    ) -> (Vec<u8>, AttributeInfoMessage, FormatWidths) {
        let heap = heap_fixture::Header::new(DENSE_BLOCK_ADDRESS)
            .heap_id_length(8)
            .managed_object_count(1);
        let header = heap.build(WIDTHS);
        let mut image = vec![0; DENSE_BLOCK_ADDRESS as usize];
        image[..header.len()].copy_from_slice(&header);
        image.extend_from_slice(&heap.direct_block(0, object, WIDTHS));
        let id = heap.managed_id(
            u16::try_from(heap.direct_block_prefix_len(WIDTHS)).unwrap(),
            u8::try_from(object.len()).unwrap(),
        );
        let info = place_one_name_record(&mut image, &id, MessageFlags::NONE, None);
        (image, info, FormatWidths::from_sizes(8, 8).unwrap())
    }

    fn attribute_shared_table(heap_address: Option<StoredAddress>) -> SohmTable {
        SohmTable {
            indexes: vec![crate::sohm::SohmIndexHeader {
                message_type_flags: 1 << MessageType::ATTRIBUTE.to_u16(),
                min_message_size: 1,
                list_max: 50,
                btree_min: 40,
                message_count: 1,
                kind: hdf5_pure_format::__private::SohmIndexKind::List,
                index_address: None,
                heap_address,
            }],
        }
    }

    fn place_attribute_name_index(
        file: &mut [u8],
        header_at: usize,
        root_at: usize,
    ) -> Vec<NonEmptyRange<StoredAddress>> {
        let record = vec![0; usize::from(NAME_RECORD_SIZE)];
        let leaf = btree_v2::leaf(BTREE_V2_ATTRIBUTE_NAME, &[record]);
        let header = btree_v2::Header::new(
            BTREE_V2_ATTRIBUTE_NAME,
            NAME_RECORD_SIZE,
            u64::try_from(root_at).unwrap(),
            1,
        )
        .build(WIDTHS);
        file[header_at..header_at + header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);
        vec![
            NonEmptyRange::new(
                StoredAddress::new(u64::try_from(header_at).unwrap()),
                NonZeroU64::new(u64::try_from(header.len()).unwrap()).unwrap(),
            )
            .unwrap(),
            NonEmptyRange::new(
                StoredAddress::new(u64::try_from(root_at).unwrap()),
                NonZeroU64::new(NODE_SIZE).unwrap(),
            )
            .unwrap(),
        ]
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::userblock(512)]
    fn dense_attribute_storage_walk_uses_only_defined_indexes(
        #[case] base: usize,
        #[values(
            AttributeCreationOrderIndex::Absent,
            AttributeCreationOrderIndex::Undefined
        )]
        index: AttributeCreationOrderIndex,
    ) {
        let mut file = vec![0; 0x800];
        let expected = place_attribute_name_index(&mut file, 0x100, 0x200);
        let info = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            Some(1),
            DecodedStoredAddress::Defined(StoredAddress::new(0x80)),
            DecodedStoredAddress::Defined(StoredAddress::new(0x100)),
            index,
        )
        .unwrap();

        let mut physical = vec![0; base];
        physical.extend_from_slice(&file);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base as u64));
        let source = BytesSource::new(physical);
        let extents = collect_dense_attribute_index_storage_extents(
            &StoredView::for_test(&source, addresses),
            &info,
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap();

        assert_eq!(extents, expected);
    }

    /// A [`Source`] that records where each read started, so a walk can be asked
    /// how often it went back to a particular structure.
    struct CountingSource {
        inner: BytesSource<Vec<u8>>,
        reads: RefCell<Vec<u64>>,
        origin: u64,
    }

    impl CountingSource {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                inner: BytesSource::new(bytes),
                reads: RefCell::new(Vec::new()),
                origin: 0,
            }
        }
    }

    impl Source for CountingSource {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(self.origin)
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            self.reads.borrow_mut().push(offset);
            self.inner.read_at(offset, buf)
        }
    }

    /// A file whose root carries `count` attributes, each too large for a
    /// managed heap object, so every one of them resolves through the heap's
    /// huge-object B-tree.
    fn file_with_huge_attributes(count: usize) -> Vec<u8> {
        let mut builder = crate::FileBuilder::new();
        for i in 0..count {
            builder.set_attr(
                &format!("a{i}"),
                crate::AttrValue::StringArray(vec![format!("{i:0700}"); 100]),
            );
        }
        builder.create_dataset("x").with_f64_data(&[1.0]);
        builder.finish().unwrap()
    }

    /// A file whose root carries `count` attributes small enough to be managed
    /// heap objects, so the heap holds no huge object at all.
    fn file_with_managed_attributes(count: usize) -> Vec<u8> {
        let mut builder = crate::FileBuilder::new();
        for i in 0..count {
            builder.set_attr(&format!("a{i}"), crate::AttrValue::I64(i as i64));
        }
        builder.create_dataset("x").with_f64_data(&[1.0]);
        builder.finish().unwrap()
    }

    /// The root group's dense-attribute storage: its info message, its heap
    /// address, and the file's format widths.
    fn dense_attribute_info(bytes: &[u8]) -> (AttributeInfoMessage, StoredAddress, FormatWidths) {
        let crate::superblock::LocatedSuperblock {
            superblock, widths, ..
        } = crate::superblock::read(bytes).unwrap();
        let root = ObjectHeader::parse(
            bytes,
            AccessMode::ReadOnly,
            AddressMap::from_effective_base(superblock.base_address)
                .to_physical(superblock.root_group_address)
                .unwrap()
                .get()
                .to_usize()
                .unwrap(),
            widths,
        )
        .unwrap();
        let info = find_attribute_info(&root, widths.offsets)
            .unwrap()
            .expect("this many attributes are stored densely");
        let fh_addr = info
            .fractal_heap_address()
            .expect("dense storage names its heap");
        (info, fh_addr, widths)
    }

    #[test]
    fn a_dense_attribute_walk_requests_its_huge_index_once() {
        const COUNT: usize = 6;
        let bytes = file_with_huge_attributes(COUNT);
        let (info, fh_addr, widths) = dense_attribute_info(&bytes);
        let heap =
            FractalHeapHeader::parse_at(&bytes, fh_addr.get().to_usize().unwrap(), widths).unwrap();
        assert_eq!(heap.huge_objects_count, COUNT as u64);
        let source = ObservedSource::new(&bytes);
        let streamed = extract_dense_attributes(
            PhysicalView::for_test(
                &source,
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &info,
            fh_addr,
            None,
            &mut |body, resolver| decode_attribute(body, AttributeContext::new(widths, resolver)),
        )
        .unwrap();
        let walk_resident = || {
            extract_dense_attributes_from_bytes(
                source::zero_base_bytes(&bytes),
                AccessMode::ReadOnly,
                &info,
                fh_addr,
                widths,
                None,
            )
            .unwrap()
        };
        #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
        let buffered = {
            let (attrs, work) =
                test_util::allocation::measure("resident_dense_attributes", walk_resident);
            // Count allocations across the complete walk. Rebuilding the
            // tracker for each attribute can leave peak memory nearly unchanged.
            assert!((COUNT as u64..=72).contains(&work.blocks), "{work}");
            attrs
        };
        #[cfg(not(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let buffered = walk_resident();
        let streamed = streamed
            .into_iter()
            .map(|attr| attr.message)
            .collect::<Vec<_>>();
        assert_eq!(streamed.len(), COUNT);
        assert_eq!(streamed, buffered);
        assert_eq!(source.reads_at(heap.btree_huge_objects_address.get()), 1);
    }

    #[test]
    fn a_managed_dense_walk_ignores_an_unreadable_huge_tracker() {
        // Enough attributes to force dense storage, none of them large enough to
        // exceed the heap's managed-object limit.
        const COUNT: usize = 40;
        let mut bytes = file_with_managed_attributes(COUNT);
        let (info, fh_addr, widths) = dense_attribute_info(&bytes);
        let at = fh_addr.get().to_usize().unwrap();
        let mut heap = FractalHeapHeader::parse_at(&bytes, at, widths).unwrap();
        assert_eq!(heap.huge_objects_count, 0);
        let tracker = bytes.len() as u64;
        bytes.extend_from_slice(&[0; 64]);
        heap.btree_huge_objects_address = StoredAddress::new(tracker);
        let header = heap.serialize(widths.offsets, widths.lengths).unwrap();
        bytes[at..at + header.len()].copy_from_slice(&header);

        let buffered = extract_dense_attributes_from_bytes(
            source::zero_base_bytes(&bytes),
            AccessMode::ReadOnly,
            &info,
            fh_addr,
            widths,
            None,
        )
        .unwrap();
        let source = ObservedSource::new(&bytes);
        let streamed = extract_dense_attributes(
            PhysicalView::for_test(
                &source,
                ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
            ),
            AccessMode::ReadOnly,
            &info,
            fh_addr,
            None,
            &mut |body, resolver| decode_attribute(body, AttributeContext::new(widths, resolver)),
        )
        .unwrap();

        let streamed = streamed
            .into_iter()
            .map(|attr| attr.message)
            .collect::<Vec<_>>();
        assert_eq!(streamed.len(), COUNT);
        assert_eq!(streamed, buffered);
        for value in 0..COUNT as i64 {
            let name = format!("a{value}");
            let attribute = streamed.iter().find(|attr| attr.name == name).unwrap();
            assert_eq!(attribute.raw_data, value.to_le_bytes());
        }
        assert_eq!(source.reads_at(tracker), 0);
    }

    #[test]
    fn extract_attributes_from_header() {
        // Build a fake ObjectHeader with 3 attribute messages
        let mut msgs = Vec::new();
        for i in 0..3 {
            let name = format!("attr{}\0", i);
            let dt_bytes = datatype::f64_le();
            let ds_bytes = dataspace::scalar();

            let mut attr_data = Vec::new();
            attr_data.push(2); // version
            attr_data.push(0);
            attr_data.extend_from_slice(&(name.len() as u16).to_le_bytes());
            attr_data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
            attr_data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
            attr_data.extend_from_slice(name.as_bytes());
            attr_data.extend_from_slice(&dt_bytes);
            attr_data.extend_from_slice(&ds_bytes);
            attr_data.extend_from_slice(&((i as f64) * 1.0).to_le_bytes());

            msgs.push(crate::object_header::HeaderMessage {
                msg_type: MessageType::ATTRIBUTE,
                size: attr_data.len(),
                flags: MessageFlags::NONE,
                creation_order: None,
                data: attr_data,
            });
        }

        let header = ObjectHeader {
            version: ObjectHeaderVersion::Two,
            prefix: Some(ObjectHeaderPrefix::PLAIN),
            messages: msgs,
            reference_count: None,
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        };

        let attrs = extract_attributes(&header, crate::file_writer::WIDTHS).unwrap();
        assert_eq!(attrs.len(), 3);
        assert_eq!(attrs[0].name, "attr0");
        assert_eq!(attrs[1].name, "attr1");
        assert_eq!(attrs[2].name, "attr2");
    }

    #[test]
    fn read_as_f64_scalar() {
        let name = b"v\0";
        let dt_bytes = datatype::f64_le();
        let ds_bytes = dataspace::scalar();

        let mut data = Vec::new();
        data.push(2);
        data.push(0);
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(&3.14f64.to_le_bytes());

        let attr = parse(&data).unwrap();
        let vals = data_read::read_as_f64(&attr.raw_data, &attr.datatype).unwrap();
        assert_eq!(vals, vec![3.14]);
    }

    #[test]
    fn read_as_string_fixed() {
        let name = b"s\0";
        let dt_bytes = datatype::fixed_string(5);
        let ds_bytes = dataspace::scalar();

        let mut data = Vec::new();
        data.push(2);
        data.push(0);
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(b"world");

        let attr = parse(&data).unwrap();
        let strs = data_read::read_as_strings(&attr.raw_data, &attr.datatype).unwrap();
        assert_eq!(strs, vec!["world"]);
    }

    #[test]
    fn read_as_strings_array() {
        let name = b"arr\0";
        let dt_bytes = datatype::fixed_string(4);
        let ds_bytes = dataspace::v1(1, dataspace::Flags::NONE, &[2], None);

        let mut data = Vec::new();
        data.push(2);
        data.push(0);
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(name);
        data.extend_from_slice(&dt_bytes);
        data.extend_from_slice(&ds_bytes);
        data.extend_from_slice(b"abcdEFGH");

        let attr = parse(&data).unwrap();
        let strs = data_read::read_as_strings(&attr.raw_data, &attr.datatype).unwrap();
        assert_eq!(strs, vec!["abcd", "EFGH"]);
    }

    #[test]
    fn attribute_info_storage_inspection_distinguishes_compact_dense_and_malformed() {
        let compact = AttributeInfoMessage::compact(OffsetWidth::Eight, None, false);
        let mut compact_bytes = vec![0u8; compact.encoded_len()];
        compact.encode_into(&mut compact_bytes).unwrap();
        assert_eq!(
            inspect_attribute_info_storage(OffsetWidth::Eight, &compact_bytes).unwrap(),
            AttributeStorage::Compact
        );

        let dense = AttributeInfoMessage::new(
            OffsetWidth::Eight,
            None,
            DecodedStoredAddress::Defined(StoredAddress::new(0x400)),
            DecodedStoredAddress::Defined(StoredAddress::new(0x500)),
            AttributeCreationOrderIndex::Absent,
        )
        .unwrap();
        let mut dense_bytes = vec![0u8; dense.encoded_len()];
        dense.encode_into(&mut dense_bytes).unwrap();
        assert_eq!(
            inspect_attribute_info_storage(OffsetWidth::Eight, &dense_bytes).unwrap(),
            AttributeStorage::Dense
        );

        assert_eq!(
            inspect_attribute_info_storage(OffsetWidth::Eight, &[0xFF, 0]),
            Err(FormatError::InvalidAttributeInfoVersion(0xFF))
        );
    }

    #[test]
    fn attribute_collection_inspection_reports_typed_creation_order_errors() {
        let header_bytes = test_util::object_header::v2::Header::new()
            .flags(test_util::object_header::v2::HeaderFlags::TRACKS_CREATION_ORDER)
            .build();
        let header = ObjectHeader::parse(
            &header_bytes,
            AccessMode::ReadOnly,
            0,
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap();
        let name = b"a\0";
        let dt_bytes = datatype::fixed_string(4);
        let ds_bytes = dataspace::v1(0, dataspace::Flags::NONE, &[], None);
        let mut attr_bytes = vec![2, 0];
        attr_bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
        attr_bytes.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
        attr_bytes.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
        attr_bytes.extend_from_slice(name);
        attr_bytes.extend_from_slice(&dt_bytes);
        attr_bytes.extend_from_slice(&ds_bytes);
        attr_bytes.extend_from_slice(b"test");
        let scalar = parse(&attr_bytes).unwrap();
        assert_eq!(
            inspect_attribute_collection(
                &header,
                vec![StoredAttribute {
                    message: scalar.clone(),
                    creation_index: None,
                }],
                OffsetWidth::Eight,
            )
            .err(),
            Some(AttributeCollectionError::MissingCreationIndex)
        );
        assert_eq!(
            inspect_attribute_collection(
                &header,
                vec![StoredAttribute {
                    message: scalar,
                    creation_index: Some(u16::MAX),
                }],
                OffsetWidth::Eight,
            )
            .err(),
            Some(AttributeCollectionError::CreationCounterOverflow)
        );
    }

    fn parse(data: &[u8]) -> Result<AttributeMessage, FormatError> {
        decode_attribute(
            BorrowedBody::exact_object(data),
            AttributeContext::without_resolver(crate::file_writer::WIDTHS),
        )
    }
}
