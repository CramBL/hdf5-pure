use alloc::string::{String, ToString as _};
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{NonEmptyRange, ReadAt};
use hdf5_pure_core::{
    FormatError, Link, MessageType, OffsetWidth, PhysicalAddress, RelativeAddress, Superblock,
};
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2LinkNameIndex;
use hdf5_pure_format::__private::BTreeV2LinkRecordContext;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapIdLayout;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkMessageView;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::LinkTargetView;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::SymbolTableMessage;
use hdf5_pure_format::__private::SymbolicLinkTarget;
use hdf5_pure_format::__private::{BTREE_V2_LINK_CREATION_ORDER, BTREE_V2_LINK_NAME};

use crate::address::AddressMap;
use crate::btree_v2::{self, BTreeV2Source};
use crate::dense_storage::{self, DenseIndex};
use crate::fractal_heap::{self, HeapObjectReader, HeapSource};
use crate::group::v1::{self as group_v1, GroupEntry};
use crate::object_header;
use crate::object_path::{ObjectPath, ObjectPathBuf, PathComponent, SoftLinkPath};
use crate::view::{PhysicalBytes, PhysicalView, StoredBytes};

/// Distinguishes missing components and intermediate non-group objects from format errors.
#[derive(Debug)]
pub enum ResolveError {
    /// A malformed structure, invalid target, or unsupported link.
    Format(FormatError),
    /// The root-relative path of an intermediate object that is not a group.
    NotAGroup(String),
    /// The root-relative path through the first missing component or user-defined link.
    NotFound(String),
}

impl From<FormatError> for ResolveError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

/// Returns the physical object-header position reached through hard and soft links.
///
/// Resolves `path` from the root using the address map captured in `physical`.
///
/// # Errors
///
/// Returns errors from address resolution, [`resolve_link_path`], and group metadata parsing.
pub fn resolve_read_path_any_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    superblock: &Superblock,
    widths: FormatWidths,
    path: &ObjectPath<'_>,
) -> Result<u64, ResolveError> {
    let addresses = physical.address_map();
    let root = addresses
        .to_physical(superblock.root_group_address())?
        .get();
    resolve_link_path(root, root, &ObjectPathBuf::root(), path, |address, name| {
        find_child_target_from_bytes(
            physical,
            access_mode,
            address,
            widths,
            group_v1::group_leaf_node_k(superblock),
            name,
        )
    })
}

/// Returns the physical object-header position reached through hard and soft links in `source`.
///
/// Resolves `path` from the root using the address map captured in `source` and reads
/// metadata through its [`ReadAt`].
///
/// # Errors
///
/// Returns errors from address resolution, [`resolve_link_path`], group metadata parsing, and
/// source metadata reads.
pub fn resolve_read_path_any(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    superblock: &Superblock,
    path: &ObjectPath<'_>,
) -> Result<u64, ResolveError> {
    let addresses = source.address_map();
    let root = addresses
        .to_physical(superblock.root_group_address())?
        .get();
    resolve_link_path(root, root, &ObjectPathBuf::root(), path, |address, name| {
        find_child_target(
            source,
            access_mode,
            address,
            group_v1::group_leaf_node_k(superblock),
            name,
        )
    })
}

/// Resolves `path` from `start`, or from `root` for an absolute path.
///
/// `H5G__traverse_slink` resolves relative targets from their containing group, and
/// `H5G__traverse_real` resolves absolute targets from the root group (`H5Gtraverse.c`,
/// HDF5 1.14.6).
///
/// `base` is the root-relative path of `start`, used to report errors. At most 64 soft links
/// are followed.
///
/// # Errors
///
/// Returns [`ResolveError::NotFound`] for a missing component or a user-defined link, and
/// [`ResolveError::NotAGroup`] for an intermediate non-group object. Returns
/// [`FormatError::DanglingSoftLink`] for a missing target component,
/// [`FormatError::SoftLinkTraversalLimit`] on exceeding the traversal limit, and
/// [`FormatError::ExternalLinkUnsupported`] for an external link.
/// Returns errors from `lookup` for malformed group metadata or link targets.
pub fn resolve_link_path(
    root: u64,
    start: u64,
    base: &ObjectPathBuf,
    path: &ObjectPath<'_>,
    lookup: impl FnMut(u64, PathComponent<'_>) -> Result<ChildLookup, FormatError>,
) -> Result<u64, ResolveError> {
    LinkResolver {
        root,
        traversed: 0,
        lookup,
    }
    .resolve(start, base, path)
}

/// Resolves nested soft targets with a shared traversal count.
struct LinkResolver<F> {
    root: u64,
    traversed: u32,
    lookup: F,
}

impl<F: FnMut(u64, PathComponent<'_>) -> Result<ChildLookup, FormatError>> LinkResolver<F> {
    fn resolve(
        &mut self,
        start: u64,
        base: &ObjectPathBuf,
        path: &ObjectPath<'_>,
    ) -> Result<u64, ResolveError> {
        let root_path = ObjectPathBuf::root();
        let (mut address, base) = if path.is_absolute() {
            (self.root, &root_path)
        } else {
            (start, base)
        };
        for (walked, &name) in path.components().iter().enumerate() {
            address = match (self.lookup)(address, name)? {
                ChildLookup::Found(ChildTarget::Hard(address)) => address.get(),
                ChildLookup::Found(ChildTarget::Soft(target)) => {
                    if self.traversed == SOFT_LINK_TRAVERSAL_LIMIT {
                        return Err(FormatError::SoftLinkTraversalLimit {
                            path: base.join_path(&path.prefix(walked + 1)).to_string(),
                            limit: SOFT_LINK_TRAVERSAL_LIMIT,
                        }
                        .into());
                    }
                    self.traversed += 1;
                    match self.resolve(
                        address,
                        &base.join_path(&path.prefix(walked)),
                        &target.as_path(),
                    ) {
                        Err(ResolveError::NotFound(_)) => {
                            return Err(FormatError::DanglingSoftLink {
                                path: base.join_path(&path.prefix(walked + 1)).to_string(),
                                target: target.to_string(),
                            }
                            .into());
                        }
                        result => result?,
                    }
                }
                ChildLookup::Found(ChildTarget::External {
                    filename,
                    object_path,
                }) => {
                    return Err(FormatError::ExternalLinkUnsupported {
                        path: base.join_path(&path.prefix(walked + 1)).to_string(),
                        filename,
                        object_path,
                    }
                    .into());
                }
                ChildLookup::Absent | ChildLookup::Found(ChildTarget::UserDefined) => {
                    return Err(ResolveError::NotFound(
                        base.join_path(&path.prefix(walked + 1)).to_string(),
                    ));
                }
                ChildLookup::NotAGroup => {
                    return Err(ResolveError::NotAGroup(
                        base.join_path(&path.prefix(walked)).to_string(),
                    ));
                }
            };
        }
        Ok(address)
    }
}

const SOFT_LINK_TRAVERSAL_LIMIT: u32 = 64;

/// Returns a dense group's version 2 B-tree allocations in stored-address order.
///
/// Reads each index through [`ReadAt::read_metadata`] using the captured effective base.
/// Returns an empty vector if the group has no fractal heap or name index.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeNodeType`] if either index has the wrong client type. Returns
/// the structural error from the version 2 B-tree storage walker if an index cannot be enumerated
/// completely. Returns [`FormatError::InvalidBTreeV2Signature`] if the two indexes overlap or an
/// index allocation contains the fractal-heap header address. Returns errors from address
/// resolution and source metadata reads.
pub fn collect_dense_group_index_storage_extents(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    link_info: &LinkInfoMessage,
    widths: FormatWidths,
) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError> {
    let Some(fractal_heap_address) = link_info.fractal_heap_address() else {
        return Ok(Vec::new());
    };
    let Some(name_address) = link_info.btree_name_index_address() else {
        return Ok(Vec::new());
    };

    let mut indexes = Vec::with_capacity(2);
    indexes.push(DenseIndex::new(name_address, BTREE_V2_LINK_NAME));
    if let Some(address) = link_info.creation_order_index().defined_address() {
        indexes.push(DenseIndex::new(address, BTREE_V2_LINK_CREATION_ORDER));
    }
    dense_storage::collect_dense_index_storage_extents_from_source(
        source,
        fractal_heap_address,
        indexes,
        widths,
    )
}

/// Returns one entry per hard link of a version 2 group.
///
/// Borrows dense metadata from `physical` using its captured effective base. Each entry holds
/// the child's stored object-header address.
///
/// # Errors
///
/// Returns [`FormatError::MissingDenseLinkNameIndex`] if a dense group does not store a B-tree
/// name index address, and the [`FormatError`] of the first structure that does not parse. Returns
/// errors from [`PhysicalBytes::stored`] when constructing the stored view.
pub(super) fn resolve_v2_group_entries_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    widths: FormatWidths,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let link_info = find_link_info(object_header, widths.offsets)?;

    if let Some(fh_addr) = link_info.fractal_heap_address() {
        resolve_dense_entries(
            physical.stored()?,
            access_mode,
            &link_info,
            fh_addr,
            widths,
            projection,
        )
    } else {
        resolve_compact_entries(object_header, widths.offsets, projection)
    }
}

/// Returns one entry per hard link stored directly in the object header.
///
/// # Errors
///
/// Returns the Link message errors of the selected [`GroupEntryProjection`].
fn resolve_compact_entries(
    object_header: &ObjectHeader,
    offset_width: OffsetWidth,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let mut entries = Vec::new();
    for msg in &object_header.messages {
        if msg.msg_type == MessageType::LINK
            && let Some(entry) = projection.read_link(&msg.data, offset_width)?
        {
            entries.push(entry);
        }
    }
    Ok(entries)
}

/// Selects how a group walk reads hard links from Link messages.
#[derive(Clone, Copy, Debug)]
pub enum GroupEntryProjection {
    /// Reads hard addresses and converts their names with replacement for invalid UTF-8.
    Discovery,
    /// Parses each complete message, checks soft-link UTF-8, skips non-hard links, and converts
    /// hard-link names with replacement for invalid UTF-8.
    Text,
}

impl GroupEntryProjection {
    fn read_link(
        self,
        data: &[u8],
        offsets: OffsetWidth,
    ) -> Result<Option<GroupEntry>, FormatError> {
        Ok(match self {
            Self::Discovery => LinkMessage::discover_hard_link(data, offsets)?.map(
                |(name, object_header_address)| GroupEntry {
                    name: String::from_utf8_lossy(name).into_owned(),
                    object_header_address,
                },
            ),
            Self::Text => {
                let view = LinkMessageView::parse_prefix(data, offsets)?;
                match view.target() {
                    LinkTargetView::Hard {
                        object_header_address,
                        ..
                    } => Some(GroupEntry {
                        name: String::from_utf8_lossy(view.name_bytes()).into_owned(),
                        object_header_address,
                    }),
                    LinkTargetView::Soft { target_path } => {
                        core::str::from_utf8(target_path)
                            .map_err(|source| FormatError::InvalidSoftLinkEncoding { source })?;
                        None
                    }
                    LinkTargetView::External { .. } | LinkTargetView::UserDefined { .. } => None,
                }
            }
        })
    }
}

/// The result of looking up one link name in an object.
///
/// The caller supplies the path used to report an absent child or a non-group object.
#[derive(Debug)]
pub enum ChildLookup {
    /// The link is absent from the group.
    Absent,
    /// The named link's parsed target.
    Found(ChildTarget),
    /// The object searched is not a group at all, in either form.
    NotAGroup,
}

impl ChildLookup {
    /// Parses a soft target or converts a stored hard link address to a physical position.
    ///
    /// Returns [`ChildLookup::Absent`] if `target` is [`None`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum of the stored address and effective base
    /// exceeds [`u64::MAX`], and [`FormatError::InvalidSoftLinkTarget`] for an invalid soft target.
    fn of(addresses: AddressMap, target: Option<NamedLinkTarget>) -> Result<Self, FormatError> {
        Ok(match target {
            Some(NamedLinkTarget::Hard(object_header_address)) => Self::Found(ChildTarget::Hard(
                addresses.to_physical(object_header_address)?,
            )),
            Some(NamedLinkTarget::Soft(target_path)) => {
                Self::Found(ChildTarget::Soft(SoftLinkPath::parse(&target_path)?))
            }
            Some(NamedLinkTarget::External {
                filename,
                object_path,
            }) => Self::Found(ChildTarget::External {
                filename,
                object_path,
            }),
            Some(NamedLinkTarget::UserDefined) => Self::Found(ChildTarget::UserDefined),
            None => Self::Absent,
        })
    }
}

/// The target of a looked-up link.
#[derive(Debug)]
pub enum ChildTarget {
    /// A file name and object path in another file.
    External {
        filename: String,
        object_path: String,
    },
    /// The physical position of an object header.
    Hard(PhysicalAddress),
    /// A path resolved from its containing group or the root group.
    Soft(SoftLinkPath),
    /// An application-defined link whose payload is not interpreted.
    UserDefined,
}

/// A link target read from a group before resolving hard addresses or parsing soft paths.
#[derive(Debug, Eq, PartialEq)]
pub(super) enum NamedLinkTarget {
    External {
        filename: String,
        object_path: String,
    },
    Hard(RelativeAddress),
    Soft(String),
    UserDefined,
}

impl From<LinkTarget> for NamedLinkTarget {
    fn from(target: LinkTarget) -> Self {
        match target {
            LinkTarget::Hard {
                object_header_address,
            } => Self::Hard(object_header_address),
            LinkTarget::Indirect(target) => match *target {
                SymbolicLinkTarget::Soft { target_path } => Self::Soft(target_path),
                SymbolicLinkTarget::External {
                    filename,
                    object_path,
                } => Self::External {
                    filename,
                    object_path,
                },
            },
        }
    }
}

/// Returns the parsed target of the child named `name` in the resident image.
///
/// `group_address` is relative to the original image's start. Resolves hard targets using the
/// address map captured in `physical` and borrows dense metadata from its stored view.
///
/// # Errors
///
/// Returns errors from address resolution, group metadata parsing, or link target parsing.
pub fn find_child_target_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    group_address: u64,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    name: PathComponent<'_>,
) -> Result<ChildLookup, FormatError> {
    let file_data = physical.bytes();
    let addresses = physical.address_map();
    let mut saw_link = false;
    let header = {
        let mut wanted = wanted_link_only(name, &mut saw_link);
        object_header::parse_filtered(
            file_data,
            access_mode,
            group_address.to_usize()?,
            widths,
            addresses.effective_base(),
            MessageFilter::Only(&mut wanted),
        )?
    };
    if !filtered_is_group(&header, saw_link) {
        return Ok(ChildLookup::NotAGroup);
    }
    if holds_compact_links(&header, widths.offsets)? {
        return ChildLookup::of(
            addresses,
            scan_compact_links(&header, widths.offsets, name)?,
        );
    }
    ChildLookup::of(
        addresses,
        find_noncompact_link_from_bytes(
            physical,
            access_mode,
            &header,
            widths,
            group_leaf_node_k,
            name,
        )?,
    )
}

/// Returns the parsed target of the child named `name` through `source`.
///
/// `group_address` is relative to the start of `source`. Resolves hard targets using the
/// address map captured in `source` and reads metadata through its [`ReadAt`].
///
/// # Errors
///
/// Returns errors from address resolution, source metadata reads, group metadata parsing, or
/// link target parsing.
pub fn find_child_target(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    group_address: u64,
    group_leaf_node_k: Option<NonZeroU16>,
    name: PathComponent<'_>,
) -> Result<ChildLookup, FormatError> {
    let widths = source.widths();
    let addresses = source.address_map();
    let mut saw_link = false;
    let header = {
        let mut wanted = wanted_link_only(name, &mut saw_link);
        object_header::parse_from_source_filtered(
            &source,
            access_mode,
            group_address,
            widths,
            addresses.effective_base(),
            MessageFilter::Only(&mut wanted),
        )?
    };
    if !filtered_is_group(&header, saw_link) {
        return Ok(ChildLookup::NotAGroup);
    }
    if holds_compact_links(&header, widths.offsets)? {
        return ChildLookup::of(
            addresses,
            scan_compact_links(&header, widths.offsets, name)?,
        );
    }
    ChildLookup::of(
        addresses,
        find_noncompact_link(source, access_mode, &header, group_leaf_node_k, name)?,
    )
}

/// Returns a message filter that retains non-Link messages and Link messages named `name`.
///
/// Sets `saw_link` to `true` whenever the filter inspects a Link message, including messages it
/// drops. Because [`ObjectHeader::is_v2_group`] recognizes a compact group without a Link Info
/// message from its Link messages, [`filtered_is_group`] combines `saw_link` with
/// [`ObjectHeader::is_group`] to match an unfiltered parse.
fn wanted_link_only<'a>(
    name: PathComponent<'a>,
    saw_link: &'a mut bool,
) -> impl FnMut(MessageType, BorrowedBody<'_>) -> bool + 'a {
    move |ty, body| {
        if ty != MessageType::LINK {
            return true;
        }
        *saw_link = true;
        format::link_is_named(body.bytes(), name.as_str())
    }
}

/// Returns whether the group stores its links as messages in the object header.
///
/// `header` must describe a group accepted by [`filtered_is_group`].
///
/// Returns `false` for a header containing a Symbol Table message, even if a Link Info message
/// is also present, matching [`resolve_group_entries_from_bytes`].
///
/// # Errors
///
/// Returns the [`FormatError`] from parsing the Link Info message.
pub(super) fn holds_compact_links(
    header: &ObjectHeader,
    offset_width: OffsetWidth,
) -> Result<bool, FormatError> {
    Ok(!header.is_v1_group()
        && find_link_info(header, offset_width)?
            .fractal_heap_address()
            .is_none())
}

/// Returns `true` if `header` describes a group, accounting for Link messages dropped by
/// [`wanted_link_only`].
///
/// When [`wanted_link_only`] drops every Link message from a compact group that does not contain a
/// Link Info message, [`ObjectHeader::is_group`] returns `false` on the filtered header. Combining
/// `saw_link` with `header.is_group()` matches [`ObjectHeader::is_group`] on an unfiltered header.
pub(super) fn filtered_is_group(header: &ObjectHeader, saw_link: bool) -> bool {
    saw_link || header.is_group()
}

/// Parses the target of the compact link named `name`.
///
/// Every retained Link message is inspected so that an unreadable prefix is reported
/// regardless of its position. Only matching targets are parsed.
///
/// # Errors
///
/// Returns the errors of [`LinkMessageView::target_if_named`], and
/// [`FormatError::InvalidSoftLinkEncoding`] for a matching soft link whose target path is not
/// valid UTF-8.
pub(super) fn scan_compact_links(
    object_header: &ObjectHeader,
    offset_width: OffsetWidth,
    name: PathComponent<'_>,
) -> Result<Option<NamedLinkTarget>, FormatError> {
    let mut found = None;
    for msg in &object_header.messages {
        if msg.msg_type != MessageType::LINK {
            continue;
        }
        let target = read_named_target(&msg.data, offset_width, name)?;
        found = found.or(target);
    }
    Ok(found)
}

/// Looks up a link in a version 1 symbol table or resident dense storage.
///
/// Searches a version 1 symbol table when a Symbol Table message is present. For dense storage,
/// searches the name index or scans its records if `name` contains a Unicode replacement
/// character. Resolves symbol-table addresses with the captured address map and reads dense metadata
/// through the stored view.
///
/// # Errors
///
/// Returns [`FormatError::MissingDenseLinkNameIndex`] if a dense group does not store a name index,
/// [`FormatError::InvalidBTreeNodeType`] if the name index's client type is not 5, and
/// [`FormatError::InvalidBTreeV2Signature`] if a record is too short for its hash and heap ID.
/// Returns errors from address resolution, group metadata parsing, heap access, or link target
/// parsing.
pub(super) fn find_noncompact_link_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    name: PathComponent<'_>,
) -> Result<Option<NamedLinkTarget>, FormatError> {
    if let Some((_, body)) = header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let table = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        return group_v1::find_link_from_bytes(physical, &table, widths, group_leaf_node_k, name)
            .map(|target| target.map(NamedLinkTarget::from));
    }
    let info = find_link_info(header, widths.offsets)?;
    let Some(heap_address) = info.fractal_heap_address() else {
        return Ok(None);
    };
    let stored = physical.stored()?;
    let file_data = stored.metadata_frame().bytes();
    let heap_source = HeapSource::resident(stored);
    let (heap_header, _) =
        fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
    let index = info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree = BTreeV2Header::parse_at(file_data, index.get().to_usize()?, widths)?;
    let index = BTreeV2LinkNameIndex::new(&btree, widths.offsets, heap_header.heap_id_length)?;
    let layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
    if !name.as_str().contains(char::REPLACEMENT_CHARACTER) {
        let mut heap =
            HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths);
        return find_indexed_dense_link(&stored, &index, widths.offsets, name, |id| {
            heap.read(layout.parse(id)?)
        });
    }
    let records = btree_v2::collect_btree_v2_records(stored, &btree, widths.offsets)?;
    let mut heap =
        HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths)
            .with_direct_block_cache();
    let mut found = None;
    for record in &records {
        let (_, id) = index.record(&record.data)?;
        let data = heap.read(layout.parse(id)?)?;
        found = found.or(read_named_target(&data, widths.offsets, name)?);
    }
    Ok(found)
}

/// Looks up a link in a version 1 symbol table or dense storage through `source`.
///
/// Searches the same storage as [`find_noncompact_link_from_bytes`]. Reads metadata through the
/// [`ReadAt`] of `source`, preserving its ownership, physical ranges, and cache.
///
/// # Errors
///
/// Returns the errors of [`find_noncompact_link_from_bytes`] and source metadata reads.
pub(super) fn find_noncompact_link(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    header: &ObjectHeader,
    group_leaf_node_k: Option<NonZeroU16>,
    name: PathComponent<'_>,
) -> Result<Option<NamedLinkTarget>, FormatError> {
    let widths = source.widths();
    if let Some((_, body)) = header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let table = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        return group_v1::find_link(source, &table, group_leaf_node_k, name)
            .map(|target| target.map(NamedLinkTarget::from));
    }
    let info = find_link_info(header, widths.offsets)?;
    let Some(heap_address) = info.fractal_heap_address() else {
        return Ok(None);
    };
    let stored = source.stored();
    let heap_source = HeapSource::new(&stored);
    let (heap_header, _) =
        fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
    let index = info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree = BTreeV2Header::parse_from_source(&BTreeV2Source::new(&stored), index, widths)?;
    let index = BTreeV2LinkNameIndex::new(&btree, widths.offsets, heap_header.heap_id_length)?;
    let layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
    if !name.as_str().contains(char::REPLACEMENT_CHARACTER) {
        let mut heap =
            HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths);
        return find_indexed_dense_link(&stored, &index, widths.offsets, name, |id| {
            heap.read(layout.parse(id)?)
        });
    }
    let records = btree_v2::collect_btree_v2_records_from_source(
        &BTreeV2Source::new(&stored),
        &btree,
        widths.offsets,
    )?;
    let mut heap =
        HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths)
            .with_direct_block_cache();
    let mut found = None;
    for record in &records {
        let (_, id) = index.record(&record.data)?;
        let data = heap.read(layout.parse(id)?)?;
        found = found.or(read_named_target(&data, widths.offsets, name)?);
    }
    Ok(found)
}

/// Parses a link target after matching the name hash and raw stored name bytes.
///
/// Reads index nodes in stored coordinates through [`ReadAt::read_metadata`]. `read_heap`
/// reads link-message bytes for an encoded heap ID. On hash equality, compares the stored name
/// bytes with `name` before decoding the matching target.
///
/// # Errors
///
/// Returns the [`FormatError`] from index traversal, heap access, name parsing, or target parsing.
pub(super) fn find_indexed_dense_link(
    reader: &(impl ReadAt<RelativeAddress> + ?Sized),
    index: &BTreeV2LinkNameIndex,
    offset_width: OffsetWidth,
    name: PathComponent<'_>,
    read_heap: impl FnMut(&[u8]) -> Result<Vec<u8>, FormatError>,
) -> Result<Option<NamedLinkTarget>, FormatError> {
    let Some(data) =
        find_indexed_dense_link_bytes(reader, index, name.as_str().as_bytes(), read_heap)?
    else {
        return Ok(None);
    };
    read_named_target(&data, offset_width, name)
}

fn find_indexed_dense_link_bytes(
    reader: &(impl ReadAt<RelativeAddress> + ?Sized),
    index: &BTreeV2LinkNameIndex,
    name: &[u8],
    mut read_heap: impl FnMut(&[u8]) -> Result<Vec<u8>, FormatError>,
) -> Result<Option<Vec<u8>>, FormatError> {
    let wanted_hash = format::jenkins_lookup3(name);
    let mut matched = None;
    let record = btree_v2::search_btree_v2(reader, index.nodes(), |record| {
        let (hash, id) = index.record(record)?;
        if hash != wanted_hash {
            return Ok(hash.cmp(&wanted_hash));
        }
        let data = read_heap(id)?;
        let order = LinkMessage::name_bytes(&data)?.cmp(name);
        if order == Ordering::Equal {
            matched = Some(data);
        }
        Ok(order)
    })?;
    if record.is_none() {
        return Ok(None);
    }
    matched
        .ok_or_else(|| {
            FormatError::Internal(String::from("a matching B-tree record has no link message"))
        })
        .map(Some)
}

fn read_named_target(
    data: &[u8],
    offset_width: OffsetWidth,
    name: PathComponent<'_>,
) -> Result<Option<NamedLinkTarget>, FormatError> {
    let Some(target) = LinkMessageView::target_if_named(data, offset_width, name.as_str())? else {
        return Ok(None);
    };
    Ok(Some(match target {
        LinkTargetView::Hard {
            object_header_address,
            ..
        } => NamedLinkTarget::Hard(object_header_address),
        LinkTargetView::Soft { target_path } => {
            let path = core::str::from_utf8(target_path)
                .map_err(|source| FormatError::InvalidSoftLinkEncoding { source })?;
            NamedLinkTarget::Soft(String::from(path))
        }
        LinkTargetView::External {
            filename,
            object_path,
        } => NamedLinkTarget::External {
            filename: String::from_utf8_lossy(filename).into_owned(),
            object_path: String::from_utf8_lossy(object_path).into_owned(),
        },
        LinkTargetView::UserDefined { .. } => NamedLinkTarget::UserDefined,
    }))
}

/// Returns one entry per hard link in resident dense storage.
///
/// Borrows heap and index metadata from the stored view, retaining its physical origin.
/// Each entry holds the child's stored object-header address.
///
/// # Errors
///
/// Returns [`FormatError::MissingDenseLinkNameIndex`] if the link info does not store a B-tree
/// name index address,
/// [`FormatError::InvalidBTreeNodeType`] if the name index's client type is not 5, and
/// [`FormatError::InvalidBTreeV2Signature`] if a record is too short for its hash and heap ID.
/// Returns the [`FormatError`] of the first dense-storage structure that does not parse.
pub(super) fn resolve_dense_entries(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    link_info: &LinkInfoMessage,
    fh_addr: RelativeAddress,
    widths: FormatWidths,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let file_data = source.metadata_frame().bytes();
    let heap_source = HeapSource::resident(source);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;

    let btree_addr = link_info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree_hdr = BTreeV2Header::parse_at(file_data, btree_addr.get().to_usize()?, widths)?;
    let context = BTreeV2LinkRecordContext::for_name_index(&btree_hdr, fh.heap_id_length)?;
    let records = btree_v2::collect_btree_v2_records(source, &btree_hdr, widths.offsets)?;

    let layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths)
        .with_direct_block_cache();
    let mut entries = Vec::new();
    for record in &records {
        let id_bytes = context.record(&record.data)?.heap_id();

        let link_data = heap.read(layout.parse(id_bytes)?)?;

        if let Some(entry) = projection.read_link(&link_data, widths.offsets)? {
            entries.push(entry);
        }
    }

    Ok(entries)
}

/// Parses the Link Info message, or returns compact-storage defaults when it is absent.
///
/// # Errors
///
/// Returns errors from decoding [`LinkInfoMessage`].
pub(super) fn find_link_info(
    object_header: &ObjectHeader,
    offset_width: OffsetWidth,
) -> Result<LinkInfoMessage, FormatError> {
    for (msg, body) in object_header.message_bodies() {
        if msg.msg_type == MessageType::LINK_INFO {
            return Ok(body.decode::<LinkInfoMessage>(offset_width)?.into_value());
        }
    }
    Ok(LinkInfoMessage::compact(offset_width, None, false))
}

/// Returns the physical object-header position reached through hard links.
///
/// Resolves `path` from the root using the address map captured in `physical`. Reports
/// soft, external, and user-defined links as missing components.
///
/// # Errors
///
/// Returns the structural and address errors of the group lookup, and
/// [`ResolveError::NotAGroup`] if an intermediate path component is not a group.
pub fn resolve_path_any_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    superblock: &Superblock,
    widths: FormatWidths,
    path: &ObjectPath<'_>,
) -> Result<u64, ResolveError> {
    let addresses = physical.address_map();
    let mut current_addr = addresses
        .to_physical(superblock.root_group_address())?
        .get();

    for (walked, &name) in path.components().iter().enumerate() {
        match find_child_target_from_bytes(
            physical,
            access_mode,
            current_addr,
            widths,
            group_v1::group_leaf_node_k(superblock),
            name,
        )? {
            ChildLookup::Found(ChildTarget::Hard(abs_addr)) => current_addr = abs_addr.get(),
            ChildLookup::Absent | ChildLookup::Found(_) => {
                return Err(FormatError::PathNotFound(path.prefix(walked + 1).to_string()).into());
            }
            ChildLookup::NotAGroup => {
                return Err(ResolveError::NotAGroup(path.prefix(walked).to_string()));
            }
        }
    }

    Ok(current_addr)
}

/// Returns one entry per hard link in a version 1 or version 2 group.
///
/// Resolves stored addresses with the address map captured in `physical`. Reads version 1 storage
/// if the header contains a Symbol Table message, and compact or dense storage otherwise.
/// Each entry holds the child's stored object-header address.
///
/// # Errors
///
/// Returns [`FormatError::ObjectHeaderNotAGroup`] if the header does not describe a group, and the
/// [`FormatError`] of the first structure of the group that does not parse.
pub fn resolve_group_entries_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    if let Some((_, body)) = object_header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let stm = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        group_v1::resolve_v1_group_entries_from_bytes(physical, &stm, widths, group_leaf_node_k)
    } else if object_header.is_v2_group() {
        resolve_v2_group_entries_from_bytes(
            physical,
            access_mode,
            object_header,
            widths,
            projection,
        )
    } else {
        Err(FormatError::ObjectHeaderNotAGroup)
    }
}

/// Returns the physical object-header position reached through hard links in `source`.
///
/// Resolves `path` from the root using the address map captured in `source` and reads
/// metadata through its [`ReadAt`]. Reports soft, external, and user-defined links as missing
/// components.
///
/// # Errors
///
/// Returns the errors of [`resolve_path_any_from_bytes`], and the error `source` reports if a structure
/// cannot be read.
pub fn resolve_path_any(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    superblock: &Superblock,
    path: &ObjectPath<'_>,
) -> Result<u64, ResolveError> {
    let addresses = source.address_map();
    let mut current_addr = addresses
        .to_physical(superblock.root_group_address())?
        .get();

    for (walked, &name) in path.components().iter().enumerate() {
        match find_child_target(
            source,
            access_mode,
            current_addr,
            group_v1::group_leaf_node_k(superblock),
            name,
        )? {
            ChildLookup::Found(ChildTarget::Hard(abs_addr)) => current_addr = abs_addr.get(),
            ChildLookup::Absent | ChildLookup::Found(_) => {
                return Err(FormatError::PathNotFound(path.prefix(walked + 1).to_string()).into());
            }
            ChildLookup::NotAGroup => {
                return Err(ResolveError::NotAGroup(path.prefix(walked).to_string()));
            }
        }
    }

    Ok(current_addr)
}

/// Returns one entry per hard link through `source`.
///
/// Selects storage as [`resolve_group_entries_from_bytes`] does. Resolves stored addresses with the
/// address map captured in `source` and reads metadata through its [`ReadAt`].
/// Each entry holds the child's stored object-header address.
///
/// # Errors
///
/// Returns the errors of [`resolve_group_entries_from_bytes`], and the error `source` reports for
/// a structure it cannot read.
pub fn resolve_group_entries(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    group_leaf_node_k: Option<NonZeroU16>,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let widths = source.widths();
    if let Some((_, body)) = object_header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let stm = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        group_v1::resolve_v1_group_entries(source, &stm, group_leaf_node_k)
    } else if object_header.is_v2_group() {
        resolve_v2_group_entries(source, access_mode, object_header, projection)
    } else {
        Err(FormatError::ObjectHeaderNotAGroup)
    }
}

/// Returns one entry per hard link of the version 2 group in `object_header`.
///
/// Reads dense metadata through the [`ReadAt`] of `source` using its captured
/// effective base. Parses compact links directly from `object_header`.
///
/// # Errors
///
/// Returns [`FormatError::MissingDenseLinkNameIndex`] if a dense group does not store a B-tree
/// name index address, and the [`FormatError`] of the first structure that does not parse or cannot
/// be read from `source`.
fn resolve_v2_group_entries(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let widths = source.widths();
    let link_info = find_link_info(object_header, widths.offsets)?;
    if let Some(fh_addr) = link_info.fractal_heap_address() {
        let stored = source.stored();
        resolve_dense_entries_from_source(
            &stored,
            access_mode,
            &link_info,
            fh_addr,
            widths,
            projection,
        )
    } else {
        resolve_compact_entries(object_header, widths.offsets, projection)
    }
}

/// Returns one entry per hard link in dense storage through stored-coordinate metadata reads.
///
/// Reads through [`ReadAt::read_metadata`], preserving the source's ownership, physical ranges,
/// and cache behavior. Each entry holds the child's stored object-header address.
///
/// # Errors
///
/// Returns the errors of `resolve_dense_entries`, and the error `source` reports for
/// a dense-storage structure it cannot read.
pub fn resolve_dense_entries_from_source(
    source: &dyn ReadAt<RelativeAddress>,
    access_mode: AccessMode,
    link_info: &LinkInfoMessage,
    fh_addr: RelativeAddress,
    widths: FormatWidths,
    projection: GroupEntryProjection,
) -> Result<Vec<GroupEntry>, FormatError> {
    let heap_source = HeapSource::new(source);
    let (fh, _) = fractal_heap::read_header_and_range_from_source(&heap_source, fh_addr, widths)?;

    let btree_addr = link_info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree_hdr =
        BTreeV2Header::parse_from_source(&BTreeV2Source::new(source), btree_addr, widths)?;
    let context = BTreeV2LinkRecordContext::for_name_index(&btree_hdr, fh.heap_id_length)?;
    let records = btree_v2::collect_btree_v2_records_from_source(
        &BTreeV2Source::new(source),
        &btree_hdr,
        widths.offsets,
    )?;

    let layout = FractalHeapIdLayout::new(&fh, widths.offsets, widths.lengths);
    let mut heap = HeapObjectReader::new(heap_source, fh, fh_addr, access_mode, widths)
        .with_direct_block_cache();
    let mut entries = Vec::new();
    for record in &records {
        let id_bytes = context.record(&record.data)?.heap_id();
        let link_data = heap.read(layout.parse(id_bytes)?)?;
        if let Some(entry) = projection.read_link(&link_data, widths.offsets)? {
            entries.push(entry);
        }
    }

    Ok(entries)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private group link lookup behind #[doc(hidden)] __private"
)]
pub fn find_group_link_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    name: &[u8],
) -> Result<Option<Link>, FormatError> {
    if let Some((_, body)) = object_header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let table = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        group_v1::find_v1_group_link_from_bytes(physical, &table, widths, group_leaf_node_k, name)
    } else if object_header.is_v2_group() {
        find_v2_group_link_from_bytes(physical, access_mode, object_header, widths, name)
    } else {
        Err(FormatError::ObjectHeaderNotAGroup)
    }
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private group link lookup behind #[doc(hidden)] __private"
)]
pub fn find_group_link(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    group_leaf_node_k: Option<NonZeroU16>,
    name: &[u8],
) -> Result<Option<Link>, FormatError> {
    let widths = source.widths();
    if let Some((_, body)) = object_header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
    {
        let table = body
            .decode::<SymbolTableMessage>(widths.offsets)?
            .into_value();
        group_v1::find_v1_group_link(source, &table, group_leaf_node_k, name)
    } else if object_header.is_v2_group() {
        find_v2_group_link(source, access_mode, object_header, name)
    } else {
        Err(FormatError::ObjectHeaderNotAGroup)
    }
}

fn find_v2_group_link_from_bytes(
    physical: PhysicalBytes<'_>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    widths: FormatWidths,
    name: &[u8],
) -> Result<Option<Link>, FormatError> {
    let link_info = find_link_info(object_header, widths.offsets)?;
    let Some(heap_address) = link_info.fractal_heap_address() else {
        return scan_compact_group_link(object_header, widths.offsets, name);
    };
    let stored = physical.stored()?;
    let file_data = stored.metadata_frame().bytes();
    let heap_source = HeapSource::resident(stored);
    let (heap_header, _) =
        fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
    let index_address = link_info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree = BTreeV2Header::parse_at(file_data, index_address.get().to_usize()?, widths)?;
    let index = BTreeV2LinkNameIndex::new(&btree, widths.offsets, heap_header.heap_id_length)?;
    let layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
    let mut heap =
        HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths);
    let Some(data) =
        find_indexed_dense_link_bytes(&stored, &index, name, |id| heap.read(layout.parse(id)?))?
    else {
        return Ok(None);
    };
    Ok(Some(
        LinkMessageView::parse_prefix(&data, widths.offsets)?.to_link(),
    ))
}

fn find_v2_group_link(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    access_mode: AccessMode,
    object_header: &ObjectHeader,
    name: &[u8],
) -> Result<Option<Link>, FormatError> {
    let widths = source.widths();
    let link_info = find_link_info(object_header, widths.offsets)?;
    let Some(heap_address) = link_info.fractal_heap_address() else {
        return scan_compact_group_link(object_header, widths.offsets, name);
    };
    let stored = source.stored();
    let heap_source = HeapSource::new(&stored);
    let (heap_header, _) =
        fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
    let index_address = link_info
        .btree_name_index_address()
        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
    let btree =
        BTreeV2Header::parse_from_source(&BTreeV2Source::new(&stored), index_address, widths)?;
    let index = BTreeV2LinkNameIndex::new(&btree, widths.offsets, heap_header.heap_id_length)?;
    let layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
    let mut heap =
        HeapObjectReader::new(heap_source, heap_header, heap_address, access_mode, widths);
    let Some(data) =
        find_indexed_dense_link_bytes(&stored, &index, name, |id| heap.read(layout.parse(id)?))?
    else {
        return Ok(None);
    };
    Ok(Some(
        LinkMessageView::parse_prefix(&data, widths.offsets)?.to_link(),
    ))
}

fn scan_compact_group_link(
    object_header: &ObjectHeader,
    offset_width: OffsetWidth,
    name: &[u8],
) -> Result<Option<Link>, FormatError> {
    let mut found = None;
    for msg in &object_header.messages {
        if msg.msg_type != MessageType::LINK {
            continue;
        }
        if LinkMessage::name_bytes(&msg.data)? == name && found.is_none() {
            found = Some(LinkMessageView::parse_prefix(&msg.data, offset_width)?.to_link());
        }
    }
    Ok(found)
}
