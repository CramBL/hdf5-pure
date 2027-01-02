use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use hdf5_pure_core::__private::{NonEmptyRange, ReadAt};
use hdf5_pure_core::{
    Datatype, FormatError, MessageType, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::BTreeV2CollectionRoot;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::DenseAttrCreationOrder;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::SharedResolver;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::{AttributeContext, read};
use hdf5_pure_format::__private::{AttributeCreationOrderIndex, AttributeInfoMessage};
use hdf5_pure_format::__private::{BTREE_V2_ATTRIBUTE_CREATION_ORDER, BTREE_V2_ATTRIBUTE_NAME};
use hdf5_pure_format::__private::{
    DenseAttributeRecord, DenseAttributeTarget, FractalHeapIdLayout,
};

use crate::attribute_policy::{AttributePolicy, AttributeStorage};
use crate::btree_v2::{self, BTreeV2Source};
use crate::dense_storage::{self, DenseIndex};
use crate::fractal_heap::{self, HeapObjectReader, HeapSource};
use crate::shared_message::{SourceResolver, StoredResolver};
use crate::sohm;
use crate::view::{PhysicalView, StoredBytes};

/// Checked attribute metadata, storage kind, sorted messages, and creation-order state.
#[derive(Debug)]
pub struct InspectedAttributeCollection {
    /// The object header prefix, or [`ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS`] for
    /// version 1 headers.
    pub prefix: ObjectHeaderPrefix,
    /// The attribute phase-change policy derived from [`prefix`](Self::prefix).
    pub policy: AttributePolicy,
    /// Whether the object stores attributes in compact or dense storage.
    pub storage: AttributeStorage,
    /// Attribute messages sorted by name with duplicates rejected.
    pub messages: Vec<AttributeMessage>,
    /// The attribute creation-order tracking and indexing state aligned with
    /// [`messages`](Self::messages).
    pub creation: DenseAttrCreationOrder,
}

/// An error returned while checking an object's attribute collection and creation-order metadata.
#[derive(Debug, Eq, PartialEq)]
pub enum AttributeCollectionError {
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
pub fn inspect_attribute_info_storage(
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
/// Sorts `stored` by attribute name and rejects duplicate names. Uses
/// [`ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS`] for version 1 headers. When the
/// header prefix tracks creation order, checks that every attribute has a unique creation index
/// below the stored or derived next creation index.
///
/// # Errors
///
/// Returns [`AttributeCollectionError::CreationOrderMetadataMismatch`] if header prefix flags
/// index creation order without tracking it or disagree with the Attribute Info message,
/// [`AttributeCollectionError::MissingCreationIndex`] if a tracked attribute does not have a
/// creation index, [`AttributeCollectionError::CreationCounterOverflow`] if the derived next
/// creation index exceeds [`u16::MAX`], or [`AttributeCollectionError::Format`] for policy,
/// Attribute Info, duplicate-name, or creation-counter errors.
pub fn inspect_attribute_collection(
    header: &ObjectHeader,
    mut stored: Vec<StoredAttribute>,
    offset_width: OffsetWidth,
) -> Result<InspectedAttributeCollection, AttributeCollectionError> {
    let prefix = header
        .prefix
        .unwrap_or(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS);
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
        let max = match info
            .as_ref()
            .and_then(AttributeInfoMessage::max_creation_index)
        {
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
/// The version 0 Attribute Info message, defined in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec], identifies a fractal heap, a version 2 B-tree
/// name index, and optionally a creation-order index. The name index uses client type 8 and
/// the creation-order index uses client type 9. Only the two index allocations participate in
/// this ownership proof. The fractal heap remains outside it.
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
pub fn collect_dense_attribute_index_storage_extents(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    attr_info: &AttributeInfoMessage,
    widths: FormatWidths,
) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError> {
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

/// Finds and decodes the attribute named `name` in compact or dense storage from resident bytes.
///
/// Checks compact attribute messages in `header` by name without decoding non-matching messages.
/// When absent from compact storage and dense storage is present, searches the version 2 B-tree
/// name index by hash and compares raw name bytes on hash matches, falling back to a full index
/// scan when `name` contains the Unicode replacement character. Returns the decoded message with
/// its optional `creation_index` from the object-header or name-index record in a
/// [`StoredAttribute`].
///
/// Borrows heap and index metadata from the resident image. Read-write access requires full
/// direct-block checksum validation when reading a checksummed managed heap object.
///
/// # Errors
///
/// Returns [`FormatError::AttributeCreationOrderOutOfRange`] if creation order is tracked and the
/// matched dense record stores a creation order above [`u16::MAX`], or another [`FormatError`] if
/// attribute-name inspection, Attribute Info parsing, dense index traversal, heap reading,
/// shared-message resolution, or decoding the matched attribute fails.
pub fn find_attribute_from_bytes(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    widths: FormatWidths,
    sohm: Option<&SohmTable>,
    name: &str,
) -> Result<Option<StoredAttribute>, FormatError> {
    let resolver = StoredResolver::new(source, access_mode, widths, sohm);
    if let Some(attr) = find_compact_attribute(header, widths, &resolver, name)? {
        return Ok(Some(attr));
    }
    let Some(info) = find_attribute_info(header, widths.offsets)? else {
        return Ok(None);
    };
    let Some(fh_addr) = info.fractal_heap_address() else {
        return Ok(None);
    };
    let heap_source = HeapSource::resident(source);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;
    let btree_addr = info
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
    let id_layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let heap_id_length = fh.heap_id_length;
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths);
    let btree_source = BTreeV2Source::resident(source);
    let Some((attr_data, creation_order)) = search_dense_attribute_bytes(
        &btree_source,
        &btree_hdr,
        widths.offsets,
        heap_id_length,
        name,
        |record| match record.target(&id_layout)? {
            DenseAttributeTarget::Private(id) => heap.read(id.id()),
            DenseAttributeTarget::Shared(id) => sohm::read_heap_message(
                source,
                access_mode,
                sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                MessageType::ATTRIBUTE,
                id.bytes(),
                widths,
            ),
        },
    )?
    else {
        return Ok(None);
    };
    let creation_index = validated_dense_creation_index(&info, creation_order)?;
    let message = decode_attribute(
        BorrowedBody::exact_object(&attr_data),
        AttributeContext::new(widths, &resolver),
    )?;
    Ok(Some(StoredAttribute {
        message,
        creation_index,
    }))
}

/// Finds and decodes the attribute named `name` in compact or dense storage through `source`.
///
/// Resolves heap, index, and shared-message addresses using the address map of `source`. Searches
/// compact messages and the dense name index using the same rules as
/// [`find_attribute_from_bytes`], returning [`StoredAttribute`] with `creation_index`.
///
/// # Errors
///
/// Returns [`FormatError::AttributeCreationOrderOutOfRange`] if creation order is tracked and the
/// matched dense record stores a creation order above [`u16::MAX`], or another [`FormatError`] if
/// reading from `source` or parsing the inspected metadata or matched attribute fails.
pub fn find_attribute(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    sohm: Option<&SohmTable>,
    name: &str,
) -> Result<Option<StoredAttribute>, FormatError> {
    let widths = source.widths();
    let resolver = SourceResolver::new(source, access_mode, sohm);
    if let Some(attr) = find_compact_attribute(header, widths, &resolver, name)? {
        return Ok(Some(attr));
    }
    let Some(info) = find_attribute_info(header, widths.offsets)? else {
        return Ok(None);
    };
    let Some(fh_addr) = info.fractal_heap_address() else {
        return Ok(None);
    };
    let stored = source.stored();
    let heap_source = HeapSource::new(&stored);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;
    let btree_addr = info
        .btree_name_index_address()
        .ok_or(FormatError::UnexpectedEof {
            expected: 1,
            available: 0,
        })?;
    let btree_hdr = BTreeV2Header::parse_from_source(&stored, btree_addr, widths)?;
    if btree_hdr.tree_type != BTREE_V2_ATTRIBUTE_NAME {
        return Err(FormatError::InvalidBTreeNodeType(btree_hdr.tree_type));
    }
    let id_layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let heap_id_length = fh.heap_id_length;
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths);
    let btree_source = BTreeV2Source::new(&stored);
    let Some((attr_data, creation_order)) = search_dense_attribute_bytes(
        &btree_source,
        &btree_hdr,
        widths.offsets,
        heap_id_length,
        name,
        |record| match record.target(&id_layout)? {
            DenseAttributeTarget::Private(id) => heap.read(id.id()),
            DenseAttributeTarget::Shared(id) => sohm::read_heap_message_from_source(
                &stored,
                access_mode,
                sohm.ok_or(FormatError::UnsupportedSohmReference)?,
                MessageType::ATTRIBUTE,
                id.bytes(),
                widths,
            ),
        },
    )?
    else {
        return Ok(None);
    };
    let creation_index = validated_dense_creation_index(&info, creation_order)?;
    let message = decode_attribute(
        BorrowedBody::exact_object(&attr_data),
        AttributeContext::new(widths, &resolver),
    )?;
    Ok(Some(StoredAttribute {
        message,
        creation_index,
    }))
}

fn find_compact_attribute(
    header: &ObjectHeader,
    widths: FormatWidths,
    resolver: &dyn SharedResolver,
    name: &str,
) -> Result<Option<StoredAttribute>, FormatError> {
    for (msg, body) in header.message_bodies() {
        if msg.msg_type != MessageType::ATTRIBUTE {
            continue;
        }
        if msg.flags.is_shared() {
            let resolved = resolver.resolve_body(body, widths, MessageType::ATTRIBUTE)?;
            if attribute_matches_name(resolved.as_body().bytes(), name)? {
                let message =
                    decode_attribute(resolved.as_body(), AttributeContext::new(widths, resolver))?;
                return Ok(Some(StoredAttribute {
                    message,
                    creation_index: msg.creation_order,
                }));
            }
        } else if attribute_matches_name(body.bytes(), name)? {
            let message = decode_attribute(body, AttributeContext::new(widths, resolver))?;
            return Ok(Some(StoredAttribute {
                message,
                creation_index: msg.creation_order,
            }));
        }
    }
    Ok(None)
}

fn validated_dense_creation_index(
    info: &AttributeInfoMessage,
    creation_order: u32,
) -> Result<Option<u16>, FormatError> {
    if info.max_creation_index().is_none() {
        return Ok(None);
    }
    u16::try_from(creation_order)
        .map(Some)
        .map_err(|_error| FormatError::AttributeCreationOrderOutOfRange(creation_order))
}

fn attribute_matches_name(bytes: &[u8], target: &str) -> Result<bool, FormatError> {
    if !target.contains(char::REPLACEMENT_CHARACTER) {
        Ok(AttributeMessage::name_bytes(bytes)? == target.as_bytes())
    } else {
        Ok(AttributeMessage::parse_name(bytes)?.value() == target)
    }
}

fn search_dense_attribute_bytes(
    btree_source: &BTreeV2Source<'_, impl ReadAt<RelativeAddress> + ?Sized>,
    btree_hdr: &BTreeV2Header,
    offset_width: OffsetWidth,
    heap_id_length: u16,
    name: &str,
    mut read_record: impl FnMut(DenseAttributeRecord<'_>) -> Result<Vec<u8>, FormatError>,
) -> Result<Option<(Vec<u8>, u32)>, FormatError> {
    let layout = BTreeV2Layout::for_collection(btree_hdr, offset_width)?;
    if matches!(
        layout.collection_root(),
        BTreeV2CollectionRoot::Empty | BTreeV2CollectionRoot::LegacyEmpty
    ) {
        return Ok(None);
    }
    if !name.contains(char::REPLACEMENT_CHARACTER) {
        let wanted_hash = format::jenkins_lookup3(name.as_bytes());
        let mut matched = None;
        let found = btree_v2::search_btree_v2(btree_source, &layout, |raw_record| {
            let record =
                DenseAttributeRecord::parse(raw_record, BTREE_V2_ATTRIBUTE_NAME, heap_id_length)?;
            let hash = record.name_hash().ok_or_else(|| {
                FormatError::Internal(String::from(
                    "a type 8 dense attribute record has no name hash",
                ))
            })?;
            if hash != wanted_hash {
                return Ok(hash.cmp(&wanted_hash));
            }
            let data = read_record(record)?;
            let order = AttributeMessage::name_bytes(&data)?.cmp(name.as_bytes());
            if order == Ordering::Equal {
                matched = Some((data, record.creation_order()));
            }
            Ok(order)
        })?;
        if found.is_none() {
            return Ok(None);
        }
        return matched.map(Some).ok_or_else(|| {
            FormatError::Internal(String::from(
                "a matching B-tree record has no attribute message",
            ))
        });
    }
    let records =
        btree_v2::collect_btree_v2_records_from_source(btree_source, btree_hdr, offset_width)?;
    for raw_record in &records {
        let record =
            DenseAttributeRecord::parse(&raw_record.data, BTREE_V2_ATTRIBUTE_NAME, heap_id_length)?;
        let data = read_record(record)?;
        if AttributeMessage::parse_name(&data)?.value() == name {
            return Ok(Some((data, record.creation_order())));
        }
    }
    Ok(None)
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
#[derive(Clone, Debug, Eq, PartialEq)]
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
pub fn extract_stored_attributes_with(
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

/// Finds and parses the Attribute Info message in `header`.
///
/// # Errors
///
/// Returns [`FormatError`] if the Attribute Info message body is malformed.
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
pub(super) fn extract_dense_attributes_from_bytes(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: RelativeAddress,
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
    let heap_id_length = fh.heap_id_length;
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths)
        .with_direct_block_cache();
    let mut attrs = Vec::new();
    for record in &records {
        let record =
            DenseAttributeRecord::parse(&record.data, btree_hdr.tree_type, heap_id_length)?;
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

        // The data in the heap is a complete attribute message, and it refers to a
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
/// and dataspace references through `source`. Retains creation indexes from the
/// name-index record.
///
/// # Errors
///
/// Returns errors from [`visit_dense_attribute_messages_from_source`] or `parse`.
pub(super) fn extract_dense_attributes(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: RelativeAddress,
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
pub fn visit_dense_attribute_messages_from_source(
    source: &dyn ReadAt<RelativeAddress>,
    access_mode: AccessMode,
    attr_info: &AttributeInfoMessage,
    fh_addr: RelativeAddress,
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
    let heap_id_length = fh.heap_id_length;
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths)
        .with_direct_block_cache();
    for record in &records {
        let record =
            DenseAttributeRecord::parse(&record.data, btree_hdr.tree_type, heap_id_length)?;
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
pub fn decode_attribute<'a>(
    body: BorrowedBody<'a>,
    context: AttributeContext<'a>,
) -> Result<AttributeMessage, FormatError> {
    Ok(body
        .decode::<read::Attribute>(context)?
        .into_value()
        .into_message())
}
