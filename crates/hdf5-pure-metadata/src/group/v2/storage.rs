//! Group link inspection for symbol-table, compact, and dense storage.

use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{BaseAddressExt as _, FileRange, ReadAt, ResidentReadAt};
use hdf5_pure_core::{BaseAddress, FormatError, MessageType, RelativeAddress};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTREE_V2_LINK_CREATION_ORDER;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::BTreeV2LinkNameIndex;
use hdf5_pure_format::__private::BTreeV2Node;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED;
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapIdKind;
use hdf5_pure_format::__private::FractalHeapIdLayout;
use hdf5_pure_format::__private::FractalHeapLayout;
use hdf5_pure_format::__private::GROUP_HEAP_MAX_MANAGED_OBJECT;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessageView;
use hdf5_pure_format::__private::LinkProjectionError;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::LinkWireError;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::Parsed;
use hdf5_pure_format::__private::SharedResolver;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::SymbolTableMessage;

use crate::fractal_heap::{self, HeapObjectReader, HeapSource};
use crate::group::v1 as group_v1;
use crate::shared_message::{ResolvedBody, SourceResolver};
use crate::view::PhysicalView;

/// The checked link storage of a group and whether its header has a nonempty Filter Pipeline
/// message.
#[derive(Debug)]
pub struct GroupLinkInspection {
    /// The group's Link Info metadata and decoded links.
    pub storage: GroupLinkStorage,
    /// `true` when a compact modern group's object header contains a Filter Pipeline message with
    /// at least one filter.
    pub has_nonempty_filter_pipeline: bool,
}

/// An error returned while inspecting a group's link storage.
#[derive(Debug)]
pub enum GroupLinkInspectionError {
    /// A dense link heap or B-tree index error.
    Dense(DenseLinkInspectionError),
    /// A format or source-read error.
    Format(FormatError),
    /// The object header contains both a dense Link Info message and inline Link messages.
    MixedCompactAndDense,
    /// The object header mixes a Symbol Table message with Link, Link Info, or Group Info
    /// messages.
    MixedSymbolTableAndModern,
    /// A decoded compact link cannot be converted into an [`OwnedLink`].
    Projection(LinkProjectionError),
    /// The object header contains more than one Link Info message.
    RepeatedLinkInfo,
    /// A Link Info or link-collection invariant error.
    Storage(LinkStorageError),
}

impl From<DenseLinkInspectionError> for GroupLinkInspectionError {
    fn from(error: DenseLinkInspectionError) -> Self {
        Self::Dense(error)
    }
}

impl From<FormatError> for GroupLinkInspectionError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<LinkProjectionError> for GroupLinkInspectionError {
    fn from(error: LinkProjectionError) -> Self {
        Self::Projection(error)
    }
}

impl From<LinkStorageError> for GroupLinkInspectionError {
    fn from(error: LinkStorageError) -> Self {
        Self::Storage(error)
    }
}

/// An error returned while inspecting a dense group's fractal heap and B-tree indexes.
#[derive(Debug)]
pub enum DenseLinkInspectionError {
    /// The creation-order B-tree index has the wrong client type or record size.
    CreationIndexEncoding,
    /// The creation-order B-tree index omits at least one link from the name index.
    CreationIndexIncomplete,
    /// The creation-order B-tree index is out of order or disagrees with a link's creation index
    /// or heap ID.
    CreationIndexMismatch,
    /// Two links in the name index share a creation index.
    DuplicateCreationIndex,
    /// A format or source-read error.
    Format(FormatError),
    /// The fractal heap uses filters, huge objects, or tiny objects.
    HeapFeaturesUnsupported,
    /// The fractal heap sets flags outside [`FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED`].
    HeapFlagsUnsupported,
    /// The fractal heap's managed object count differs from the name index's link count.
    ManagedObjectCountMismatch,
    /// A decoded link message exceeds [`GROUP_HEAP_MAX_MANAGED_OBJECT`].
    ManagedObjectTooLarge,
    /// The Link Info message has no B-tree name index address.
    MissingNameIndex,
    /// The name B-tree index record size or fractal heap ID length is unsupported.
    NameIndexEncoding,
    /// A name index entry's hash or ordering disagrees with its decoded link.
    NameIndexInconsistent,
    /// A name index record references a non-managed fractal heap ID.
    NonManagedHeapId,
    /// A decoded wire link cannot be projected into an [`OwnedLink`].
    Projection(LinkProjectionError),
    /// A heap object is not a valid Link message frame.
    Wire(LinkWireError),
}

impl From<FormatError> for DenseLinkInspectionError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<LinkProjectionError> for DenseLinkInspectionError {
    fn from(error: LinkProjectionError) -> Self {
        Self::Projection(error)
    }
}

impl From<LinkWireError> for DenseLinkInspectionError {
    fn from(error: LinkWireError) -> Self {
        Self::Wire(error)
    }
}

/// Reads a group's links from symbol-table, compact, or dense storage and checks their metadata.
///
/// Resolves shared object-header messages through `sohm` and reads dense link structures through
/// [`read_dense`]. For compact modern groups, also records whether the object header contains a
/// nonempty Filter Pipeline message.
///
/// # Errors
///
/// Returns [`GroupLinkInspectionError::MixedSymbolTableAndModern`] if the header mixes a Symbol
/// Table message with modern link messages, [`GroupLinkInspectionError::RepeatedLinkInfo`] if
/// Link Info appears more than once, [`GroupLinkInspectionError::MixedCompactAndDense`] if a
/// dense Link Info message appears alongside inline Link messages,
/// [`GroupLinkInspectionError::Projection`] if a compact link cannot be converted into an
/// [`OwnedLink`], [`GroupLinkInspectionError::Dense`] for dense storage errors,
/// [`GroupLinkInspectionError::Storage`] for link-storage invariant errors, or
/// [`GroupLinkInspectionError::Format`] for parsing and source-read errors.
pub fn inspect_group_links<'a>(
    physical: PhysicalView<impl ResidentReadAt<'a>>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    group_leaf_node_k: Option<NonZeroU16>,
    sohm: Option<&'a SohmTable>,
) -> Result<GroupLinkInspection, GroupLinkInspectionError> {
    let widths = physical.widths();
    let resolver = SourceResolver::with_resident(physical, access_mode, sohm)?;
    let compact = LinkInfoMessage::compact(widths.offsets, None, false);
    if let Some(entry) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::SYMBOL_TABLE)
    {
        if header.messages.iter().any(|message| {
            matches!(
                message.msg_type,
                MessageType::LINK | MessageType::LINK_INFO | MessageType::GROUP_INFO
            )
        }) {
            return Err(GroupLinkInspectionError::MixedSymbolTableAndModern);
        }
        let symbol_table = resolve_message_body(&resolver, widths, entry)?
            .as_body()
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        let links = match physical.resident() {
            Some(bytes) => group_v1::resolve_v1_group_links_from_bytes(
                bytes,
                &symbol_table,
                widths,
                group_leaf_node_k,
            ),
            None => group_v1::resolve_v1_group_links(physical, &symbol_table, group_leaf_node_k),
        }?;
        return Ok(GroupLinkInspection {
            storage: GroupLinkStorage::new(&compact, links)?,
            has_nonempty_filter_pipeline: false,
        });
    }

    let mut links = Vec::new();
    let mut storage = None;
    for entry in header.message_bodies() {
        match entry.0.msg_type {
            MessageType::LINK_INFO => {
                if storage.is_some() {
                    return Err(GroupLinkInspectionError::RepeatedLinkInfo);
                }
                let body = resolve_message_body(&resolver, widths, entry)?;
                let bytes = body.as_body().bytes();
                let info = if header.version == ObjectHeaderVersion::One {
                    LinkInfoMessage::decode_prefix(bytes, widths.offsets).map(Parsed::into_value)
                } else {
                    LinkInfoMessage::decode_frame(bytes, widths.offsets)
                }
                .map_err(|error| {
                    if matches!(error, FormatError::TrailingMetadataBytes { .. }) {
                        GroupLinkInspectionError::Storage(LinkStorageError::TrailingBytes)
                    } else {
                        GroupLinkInspectionError::Format(error)
                    }
                })?;
                storage = Some(GroupLinkStorage::from_info(&info)?);
            }
            MessageType::LINK => {
                let body = resolve_message_body(&resolver, widths, entry)?;
                let bytes = body.as_body().bytes();
                let wire = if header.version == ObjectHeaderVersion::One {
                    LinkMessageView::decode_prefix(bytes, widths.offsets)
                        .map(Parsed::into_value)
                        .map_err(LinkWireError::from)
                } else {
                    LinkMessageView::decode_frame(bytes, widths.offsets)
                }
                .map_err(LinkStorageError::from)?;
                links.push(OwnedLink::try_from(&wire)?);
            }
            _ => {}
        }
    }

    let storage = match storage {
        Some(storage) => storage,
        None => GroupLinkStorage::from_info(&compact)?,
    };
    let info = storage.info();
    let mut has_nonempty_filter_pipeline = false;
    if let Some(heap) = info.fractal_heap_address() {
        if !links.is_empty() {
            return Err(GroupLinkInspectionError::MixedCompactAndDense);
        }
        links = read_dense(&physical.stored(), widths, &info, heap)?;
    } else {
        for entry in header.message_bodies() {
            if entry.0.msg_type == MessageType::FILTER_PIPELINE
                && !resolve_message_body(&resolver, widths, entry)?
                    .as_body()
                    .decode::<FilterPipeline>(())?
                    .into_value()
                    .filters()
                    .is_empty()
            {
                has_nonempty_filter_pipeline = true;
                break;
            }
        }
    }

    Ok(GroupLinkInspection {
        storage: storage.with_links(links)?,
        has_nonempty_filter_pipeline,
    })
}

/// Reads a dense group's links from its fractal heap and checks its name and creation-order
/// indexes.
///
/// Requires an unfiltered fractal heap with only managed objects, no flags other than
/// [`FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED`], seven-byte heap IDs, and encoded links of at most
/// [`GROUP_HEAP_MAX_MANAGED_OBJECT`] bytes. Checks the name index order and hashes, the heap's
/// managed object count, and any creation-order index against the decoded links.
///
/// # Errors
///
/// Returns a [`DenseLinkInspectionError`] variant if the fractal heap, name index, creation-order
/// index, or a link message is missing, unsupported, inconsistent, or malformed.
pub fn read_dense(
    source: &dyn ReadAt<RelativeAddress>,
    widths: FormatWidths,
    info: &LinkInfoMessage,
    heap_address: RelativeAddress,
) -> Result<Vec<OwnedLink>, DenseLinkInspectionError> {
    let heap_source = HeapSource::new(source);
    let (header, _) =
        fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
    if header.filtering.is_filtered()
        || header.huge_objects_count != 0
        || header.tiny_objects_count != 0
        || header.huge_objects_size != 0
        || header.tiny_objects_size != 0
        || !header
            .btree_huge_objects_address
            .is_undefined(widths.offsets)
    {
        return Err(DenseLinkInspectionError::HeapFeaturesUnsupported);
    }
    if header.flags & !FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED != 0 {
        return Err(DenseLinkInspectionError::HeapFlagsUnsupported);
    }
    FractalHeapLayout::new(&header, widths.offsets, widths.lengths)
        .map_err(|_error| FormatError::InvalidFractalHeapGeometry)?;
    let name_address = info
        .btree_name_index_address()
        .ok_or(DenseLinkInspectionError::MissingNameIndex)?;
    let name_header = BTreeV2Header::parse_from_source(source, name_address, widths)?;
    let index = BTreeV2LinkNameIndex::new(&name_header, widths.offsets, header.heap_id_length)?;
    if name_header.record_size != NAME_RECORD_SIZE || header.heap_id_length != LINK_HEAP_ID_LENGTH {
        return Err(DenseLinkInspectionError::NameIndexEncoding);
    }
    let ids = FractalHeapIdLayout::new(&header, widths.offsets, widths.lengths);
    let managed_objects_count = header.managed_objects_count;
    let mut heap = HeapObjectReader::new(
        heap_source,
        header,
        heap_address,
        AccessMode::ReadWrite,
        widths,
    )
    .with_direct_block_cache();
    let max_managed_object = GROUP_HEAP_MAX_MANAGED_OBJECT.to_usize()?;
    let mut links = Vec::new();
    let mut creation = BTreeMap::new();
    let mut previous_hash = None;
    walk_index(source, index.nodes(), |record| {
        let (hash, id) = index.record(record)?;
        let view = ids.parse(id)?;
        if !matches!(view.kind(), FractalHeapIdKind::Managed { .. }) {
            return Err(DenseLinkInspectionError::NonManagedHeapId);
        }
        let bytes = heap.read(view)?;
        let wire = LinkMessageView::decode_frame(&bytes, widths.offsets)?;
        let link = OwnedLink::try_from(&wire)?;
        if wire.consumed() > max_managed_object {
            return Err(DenseLinkInspectionError::ManagedObjectTooLarge);
        }
        if format::jenkins_lookup3(link.name()) != hash
            || previous_hash.zip(links.last()).is_some_and(
                |(previous_hash, previous): (u32, &OwnedLink)| {
                    (previous_hash, previous.name()) >= (hash, link.name())
                },
            )
        {
            return Err(DenseLinkInspectionError::NameIndexInconsistent);
        }
        previous_hash = Some(hash);
        if let Some(order) = link.creation_order()
            && creation.insert(order, id.to_vec()).is_some()
        {
            return Err(DenseLinkInspectionError::DuplicateCreationIndex);
        }
        links.push(link);
        Ok(())
    })?;
    if managed_objects_count != links.len().to_u64() {
        return Err(DenseLinkInspectionError::ManagedObjectCountMismatch);
    }
    if let Some(address) = info.creation_order_index().defined_address() {
        read_creation_index(source, widths, address, creation)?;
    }
    Ok(links)
}

fn resolve_message_body<'m>(
    resolver: &dyn SharedResolver,
    widths: FormatWidths,
    (msg, body): (&HeaderMessage, BorrowedBody<'m>),
) -> Result<ResolvedBody<'m>, FormatError> {
    if !msg.flags.is_shared() {
        return Ok(ResolvedBody::Inline(body));
    }
    Ok(ResolvedBody::Shared(resolver.resolve_body(
        body,
        widths,
        msg.msg_type,
    )?))
}

fn read_creation_index(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    widths: FormatWidths,
    address: RelativeAddress,
    mut creation: BTreeMap<u64, Vec<u8>>,
) -> Result<(), DenseLinkInspectionError> {
    let header = BTreeV2Header::parse_from_source(source, address, widths)?;
    if header.tree_type != BTREE_V2_LINK_CREATION_ORDER
        || header.record_size != CREATION_RECORD_SIZE
    {
        return Err(DenseLinkInspectionError::CreationIndexEncoding);
    }
    let mut previous = None;
    let layout = BTreeV2Layout::new(&header, widths.offsets)?;
    walk_index(source, &layout, |record| {
        let (index, id) = record
            .split_first_chunk::<LINK_CREATION_ORDER_LENGTH>()
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        let index = u64::from_le_bytes(*index);
        if previous.is_some_and(|previous| previous >= index)
            || creation.remove(&index).as_deref() != Some(id)
        {
            return Err(DenseLinkInspectionError::CreationIndexMismatch);
        }
        previous = Some(index);
        Ok(())
    })?;
    if !creation.is_empty() {
        return Err(DenseLinkInspectionError::CreationIndexIncomplete);
    }
    Ok(())
}

fn walk_index(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    layout: &BTreeV2Layout,
    mut read_record: impl FnMut(&[u8]) -> Result<(), DenseLinkInspectionError>,
) -> Result<(), DenseLinkInspectionError> {
    if let Some(root) = layout.root() {
        IndexReader {
            source,
            visited: BTreeSet::new(),
        }
        .walk(root, &mut read_record)?;
    }
    Ok(())
}

struct IndexReader<'a, S: ReadAt<RelativeAddress> + ?Sized> {
    source: &'a S,
    visited: BTreeSet<RelativeAddress>,
}

impl<S: ReadAt<RelativeAddress> + ?Sized> IndexReader<'_, S> {
    fn walk(
        &mut self,
        node: BTreeV2Node<'_>,
        read_record: &mut impl FnMut(&[u8]) -> Result<(), DenseLinkInspectionError>,
    ) -> Result<u64, DenseLinkInspectionError> {
        let Self { source, visited } = self;
        if !visited.insert(node.address()) {
            return Err(FormatError::InvalidBTreeV2Signature.into());
        }
        let length = node.encoded_len()?;
        let start = BaseAddress::new(source.metadata_origin()?.get()).resolve(node.address())?;
        FileRange::new(start, length.to_u64())?;
        let bytes = source.read_metadata(node.address(), length)?;
        let view = node.parse(&bytes)?;
        let mut count = 0u64;
        for record in 0..view.record_count() {
            if let Some(child) = view.child(record)? {
                count = count
                    .checked_add(self.walk(child, read_record)?)
                    .ok_or(FormatError::InvalidBTreeV2Signature)?;
            }
            read_record(view.record(record)?)?;
            count = count
                .checked_add(1)
                .ok_or(FormatError::InvalidBTreeV2Signature)?;
        }
        if let Some(child) = view.child(view.record_count())? {
            count = count
                .checked_add(self.walk(child, read_record)?)
                .ok_or(FormatError::InvalidBTreeV2Signature)?;
        }
        if count != node.total_records() {
            return Err(FormatError::InvalidBTreeV2Signature.into());
        }
        Ok(count)
    }
}

// "Version 2 B-trees" in the format specification, version 4.0, defines seven-byte heap IDs
// in type 5 and type 6 records.
const LINK_HEAP_ID_LENGTH: u16 = 7;
// "Version 2 B-trees" in the format specification, version 4.0, defines a four-byte name hash
// before the heap ID in type 5 records.
const NAME_RECORD_SIZE: u16 = 4 + LINK_HEAP_ID_LENGTH;
// "Version 2 B-trees" in the format specification, version 4.0, defines an eight-byte creation
// index before the heap ID in type 6 records.
const CREATION_RECORD_SIZE: u16 = 8 + LINK_HEAP_ID_LENGTH;
// "Version 2 B-trees" in the format specification, version 4.0, defines eight-byte creation
// indexes in type 6 records.
const LINK_CREATION_ORDER_LENGTH: usize = 8;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::{CharacterSet, OffsetWidth};
    use hdf5_pure_format::__private::DenseLinkPlan;
    use hdf5_pure_format::__private::Encode as _;
    use hdf5_pure_format::__private::LinkCreationOrderIndex;
    use hdf5_pure_format::__private::LinkInfoMessage;
    use hdf5_pure_format::__private::OwnedLink;
    use hdf5_pure_format::__private::OwnedLinkTarget;
    use test_util::btree::v2 as btree_v2;
    use test_util::checksum as test_checksum;
    use test_util::fractal_heap as heap_fixture;
    use test_util::image::Image;
    use test_util::link_message::HardLink;
    use test_util::object_header::v2 as v2_header;
    use test_util::object_header::{Message, MessageType as WireMessageType};
    use test_util::widths::Widths;

    use super::*;
    use crate::address::{AddressMap, ImageFormat};
    use crate::object_header;

    #[test]
    fn dense_link_inspection_reads_links_through_portable_reader() {
        let (bytes, info, heap_address) = dense_group_fixture();
        let view = PhysicalView::with_format(bytes.as_slice(), image_format());
        let links = read_dense(&view.stored(), widths(), &info, heap_address).unwrap();
        assert_eq!(links.len(), 2);
        assert_eq!(links[0].name(), b"alpha");
        assert_eq!(links[1].name(), b"beta");
    }

    #[test]
    fn dense_link_inspection_rejects_missing_name_index() {
        let (bytes, _, heap_address) = dense_group_fixture();
        let info = LinkInfoMessage::new(
            OffsetWidth::Eight,
            None,
            Some(heap_address),
            None,
            LinkCreationOrderIndex::Absent,
        )
        .unwrap();
        let view = PhysicalView::with_format(bytes.as_slice(), image_format());
        let error = read_dense(&view.stored(), widths(), &info, heap_address).unwrap_err();
        assert!(
            matches!(error, DenseLinkInspectionError::MissingNameIndex),
            "{error:?}"
        );
    }

    #[test]
    fn dense_link_inspection_rejects_unsupported_heap_flags() {
        let (mut bytes, info, heap_address) = dense_group_fixture();
        let start = heap_address.get() as usize;
        let header_len = heap_fixture::Header::new(0xFFFF).build(Widths::EIGHT).len();
        bytes[start + 9] |= 0x04;
        test_checksum::restamp(&mut bytes, start, header_len);
        let view = PhysicalView::with_format(bytes.as_slice(), image_format());
        let error = read_dense(&view.stored(), widths(), &info, heap_address).unwrap_err();
        assert!(
            matches!(error, DenseLinkInspectionError::HeapFlagsUnsupported),
            "{error:?}"
        );
    }

    #[test]
    fn dense_link_inspection_rejects_mismatched_managed_object_count() {
        let (mut bytes, info, heap_address) = dense_group_fixture();
        let start = heap_address.get() as usize;
        let header_len = heap_fixture::Header::new(0xFFFF).build(Widths::EIGHT).len();
        bytes[start + 70..start + 78].copy_from_slice(&99u64.to_le_bytes());
        test_checksum::restamp(&mut bytes, start, header_len);
        let view = PhysicalView::with_format(bytes.as_slice(), image_format());
        let error = read_dense(&view.stored(), widths(), &info, heap_address).unwrap_err();
        assert!(
            matches!(error, DenseLinkInspectionError::ManagedObjectCountMismatch),
            "{error:?}"
        );
    }

    #[test]
    fn dense_link_inspection_rejects_unsupported_creation_index_encoding() {
        let (mut bytes, info, heap_address) = dense_group_fixture();
        let creation_address = info.creation_order_index().defined_address().unwrap();
        let wrong_header =
            btree_v2::Header::new(btree_v2::LINK_NAME_TYPE, NAME_RECORD_SIZE, 0x1000, 0)
                .build(Widths::EIGHT);
        let start = creation_address.get() as usize;
        bytes[start..start + wrong_header.len()].copy_from_slice(&wrong_header);
        let view = PhysicalView::with_format(bytes.as_slice(), image_format());
        let error = read_dense(&view.stored(), widths(), &info, heap_address).unwrap_err();
        assert!(
            matches!(error, DenseLinkInspectionError::CreationIndexEncoding),
            "{error:?}"
        );
    }

    #[test]
    fn group_link_inspection_reads_compact_links_and_reports_filter_pipeline() {
        let link = HardLink::new("child", 0x400).build(Widths::EIGHT);
        let header_bytes = v2_header::Header::new()
            .message(Message::new(WireMessageType::LINK, &link))
            .message(Message::new(
                WireMessageType::FILTER_PIPELINE,
                &[2, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0],
            ))
            .build();
        let image = Image::starting_with(&header_bytes).build();
        let header = object_header::parse(&image, AccessMode::ReadOnly, 0, widths()).unwrap();
        let view = PhysicalView::with_format(image.as_slice(), image_format());
        let inspection =
            inspect_group_links(view, AccessMode::ReadOnly, &header, None, None).unwrap();
        assert!(inspection.has_nonempty_filter_pipeline);
        assert_eq!(inspection.storage.links().len(), 1);
        assert_eq!(inspection.storage.links()[0].name(), b"child");
    }

    #[test]
    fn group_link_inspection_rejects_repeated_link_info() {
        let info = LinkInfoMessage::compact(OffsetWidth::Eight, None, false);
        let mut info_bytes = vec![0u8; info.encoded_len()];
        info.encode_into(&mut info_bytes).unwrap();
        let header_bytes = v2_header::Header::new()
            .message(Message::new(WireMessageType::LINK_INFO, &info_bytes))
            .message(Message::new(WireMessageType::LINK_INFO, &info_bytes))
            .build();
        let image = Image::starting_with(&header_bytes).build();
        let header = object_header::parse(&image, AccessMode::ReadOnly, 0, widths()).unwrap();
        let view = PhysicalView::with_format(image.as_slice(), image_format());
        let error = inspect_group_links(view, AccessMode::ReadOnly, &header, None, None)
            .err()
            .unwrap();
        assert!(
            matches!(error, GroupLinkInspectionError::RepeatedLinkInfo),
            "{error:?}"
        );
    }

    fn dense_group_fixture() -> (Vec<u8>, LinkInfoMessage, RelativeAddress) {
        let links = vec![
            OwnedLink::new(
                b"alpha".to_vec(),
                CharacterSet::Utf8,
                OwnedLinkTarget::Hard {
                    object_header_address: RelativeAddress::new(0x1000),
                },
                Some(0),
            )
            .unwrap(),
            OwnedLink::new(
                b"beta".to_vec(),
                CharacterSet::Utf8,
                OwnedLinkTarget::Hard {
                    object_header_address: RelativeAddress::new(0x2000),
                },
                Some(1),
            )
            .unwrap(),
        ];
        let info = LinkInfoMessage::compact(OffsetWidth::Eight, Some(2), true);
        let storage = GroupLinkStorage::new(&info, links).unwrap();
        let plan = DenseLinkPlan::new(&storage, widths().lengths).unwrap();
        let heap_address = RelativeAddress::new(0x100);
        let image = plan.serialize(heap_address).unwrap();
        let mut bytes = vec![0u8; 0x100];
        bytes.extend_from_slice(&image.bytes);
        (bytes, image.info, heap_address)
    }

    fn image_format() -> ImageFormat {
        ImageFormat::new(widths(), AddressMap::from_effective_base(BaseAddress::ZERO))
    }

    fn widths() -> FormatWidths {
        FormatWidths::from_sizes(8, 8).unwrap()
    }
}
