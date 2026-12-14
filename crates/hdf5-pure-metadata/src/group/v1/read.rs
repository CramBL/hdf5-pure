use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{FileRegion, ReadAt};
use hdf5_pure_core::{
    CharacterSet, FormatError, OffsetWidth, PhysicalAddress, RelativeAddress, Superblock,
};
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::LocalHeap;
use hdf5_pure_format::__private::LocalHeapDataSegment;
use hdf5_pure_format::__private::LocalHeapLocator;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::__private::SymbolTableEntry;
use hdf5_pure_format::__private::SymbolTableMessage;
use hdf5_pure_format::__private::SymbolTableNode;
use hdf5_pure_format::__private::SymbolTableNodeLocator;

use crate::address::AddressMap;
use crate::btree_v1;
use crate::object_path::LinkName;
use crate::view::{PhysicalBytes, PhysicalView, RangeReader};

/// A resolved group entry (child name + object header address).
#[derive(Debug, Clone)]
pub struct GroupEntry {
    /// Name of the child object.
    pub name: String,
    /// Address of the child's object header.
    pub object_header_address: RelativeAddress,
}

/// Returns one entry per child using validated file widths.
///
/// Reads the group through `visit_v1_group_links_from_bytes` using the address map in `physical`.
/// A symbolic link (`SYMBOLIC_LINK`) has no object header in this file and is passed
/// over once its value parses, as a version 2 group's soft links are. `group_leaf_node_k` is the
/// value [`group_leaf_node_k`] returns for the file's superblock.
///
/// # Errors
///
/// Returns [`FormatError::InvalidSymbolTableCacheType`] if an entry's cache type is not 0, 1, or
/// 2. Returns errors from address resolution, group metadata parsing, and B-tree traversal.
pub fn resolve_v1_group_entries_from_bytes(
    physical: PhysicalBytes<'_>,
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
) -> Result<Vec<GroupEntry>, FormatError> {
    let mut entries = Vec::new();
    visit_v1_group_links_from_bytes(physical, sym_table_msg, widths, group_leaf_node_k, |link| {
        entries.extend(link.into_group_entry()?);
        Ok(())
    })
    .map(|()| entries)
}

/// Returns one entry per child from `source` using validated file widths.
///
/// Reads the group through `visit_v1_group_links` using the view's captured
/// address map. Each entry holds the child's stored object-header address.
///
/// # Errors
///
/// Returns the errors of [`resolve_v1_group_entries_from_bytes`], and the error `source` reports
/// for a structure it cannot read.
pub fn resolve_v1_group_entries(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    sym_table_msg: &SymbolTableMessage,
    group_leaf_node_k: Option<NonZeroU16>,
) -> Result<Vec<GroupEntry>, FormatError> {
    let mut entries = Vec::new();
    visit_v1_group_links(source, sym_table_msg, group_leaf_node_k, |link| {
        entries.extend(link.into_group_entry()?);
        Ok(())
    })
    .map(|()| entries)
}

/// Returns one link per entry of the version 1 group `sym_table_msg` describes, hard or soft.
///
/// Reads the group through `visit_v1_group_links_from_bytes` using the address map in `physical`.
/// Each link has the ASCII character set and no creation index. `group_leaf_node_k` is the value
/// [`group_leaf_node_k`] returns for the file's superblock.
///
/// # Errors
///
/// Returns [`LinkStorageError::Format`] for address-resolution, group-parsing, or B-tree traversal
/// errors, [`LinkStorageError::UndefinedAddress`] for a hard link to the undefined address, and
/// the errors of [`OwnedLink::new`] for a name or a target it rejects.
pub fn resolve_v1_group_links_from_bytes(
    physical: PhysicalBytes<'_>,
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
) -> Result<Vec<OwnedLink>, LinkStorageError> {
    let mut links = Vec::new();
    visit_v1_group_links_from_bytes(physical, sym_table_msg, widths, group_leaf_node_k, |link| {
        links.push(link.into_owned_link(widths.offsets)?);
        Ok(())
    })
    .map(|()| links)
}

/// Returns one link per entry of the version 1 group `sym_table_msg` describes, read from
/// `source`.
///
/// Reads through `visit_v1_group_links` using the view's captured address map.
/// Each link has the ASCII character set and no creation index.
///
/// # Errors
///
/// Returns the errors of [`resolve_v1_group_links_from_bytes`], and the error `source` reports for a
/// structure it cannot read.
pub fn resolve_v1_group_links(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    sym_table_msg: &SymbolTableMessage,
    group_leaf_node_k: Option<NonZeroU16>,
) -> Result<Vec<OwnedLink>, LinkStorageError> {
    let widths = source.widths();
    let mut links = Vec::new();
    visit_v1_group_links(source, sym_table_msg, group_leaf_node_k, |link| {
        links.push(link.into_owned_link(widths.offsets)?);
        Ok(())
    })
    .map(|()| links)
}

/// Returns the target of the version 1 group link named `name`, or [`None`] if absent.
///
/// Reads the group using the address map in `physical`. Parses every entry's name and
/// cache type, and parses a symbolic target only for the first matching link.
///
/// # Errors
///
/// Returns the errors of `visit_v1_group_links_from_bytes` and, for a matching symbolic link, of
/// `SoftValue::path`.
pub fn find_link_from_bytes(
    physical: PhysicalBytes<'_>,
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    name: LinkName<'_>,
) -> Result<Option<LinkTarget>, FormatError> {
    let mut found = None;
    visit_v1_group_links_from_bytes(physical, sym_table_msg, widths, group_leaf_node_k, |link| {
        if found.is_none() && link.name == name.as_str() {
            found = Some(link.target.to_link_target()?);
        }
        Ok(())
    })
    .map(|()| found)
}

/// Returns the target of the version 1 group link named `name` through `source`.
///
/// Returns [`None`] if the link is absent. Reads the group using the view's captured address map.
/// Parses every entry's name and cache type, and parses a symbolic target only for the first
/// matching link.
///
/// # Errors
///
/// Returns the errors of `visit_v1_group_links` and, for a matching symbolic link,
/// of `SoftValue::path`.
pub fn find_link(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    sym_table_msg: &SymbolTableMessage,
    group_leaf_node_k: Option<NonZeroU16>,
    name: LinkName<'_>,
) -> Result<Option<LinkTarget>, FormatError> {
    let mut found = None;
    visit_v1_group_links(source, sym_table_msg, group_leaf_node_k, |link| {
        if found.is_none() && link.name == name.as_str() {
            found = Some(link.target.to_link_target()?);
        }
        Ok(())
    })
    .map(|()| found)
}

/// Returns the "Group Leaf Node K" field of `superblock`, or `None` where the field is absent or 0.
///
/// A version 2 or 3 superblock does not have the field.
pub fn group_leaf_node_k(superblock: &Superblock) -> Option<NonZeroU16> {
    superblock.group_leaf_node_k().and_then(NonZeroU16::new)
}

/// Calls `visit` with each link in a resident version 1 group.
///
/// Resolves B-tree, local-heap, and symbol-table addresses with the address map in
/// `physical`. Parses B-tree nodes in the complete original image, and the local heap and symbol
/// table nodes in physical ranges.
///
/// # Errors
///
/// Returns the errors of [`visit_links`] and of [`btree_v1::collect_symbol_table_nodes`].
pub(super) fn visit_v1_group_links_from_bytes<E: From<FormatError>>(
    physical: PhysicalBytes<'_>,
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    group_leaf_node_k: Option<NonZeroU16>,
    visit: impl FnMut(LinkRef<'_>) -> Result<(), E>,
) -> Result<(), E> {
    visit_links(
        physical.bytes(),
        sym_table_msg,
        widths,
        physical.address_map(),
        group_leaf_node_k,
        || btree_v1::collect_symbol_table_nodes(physical, sym_table_msg.btree_address, widths),
        visit,
    )
}

/// Calls `visit` with each link of the version 1 group `sym_table_msg` describes, read from
/// `source` through the group's B-tree.
///
/// Reads B-tree nodes through the stored view from [`PhysicalView::stored`] and parses the
/// local heap and symbol table nodes in physical coordinates. Uses the view's captured address map
/// for both. Metadata reads preserve the original source's ownership, physical ranges, and cache
/// behavior.
///
/// # Errors
///
/// Returns the errors of [`visit_links`] and of
/// [`btree_v1::collect_symbol_table_nodes_from_source`].
pub(super) fn visit_v1_group_links<E: From<FormatError>>(
    source: PhysicalView<impl ReadAt<PhysicalAddress> + Copy>,
    sym_table_msg: &SymbolTableMessage,
    group_leaf_node_k: Option<NonZeroU16>,
    visit: impl FnMut(LinkRef<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let widths = source.widths();
    visit_links(
        &source,
        sym_table_msg,
        widths,
        source.address_map(),
        group_leaf_node_k,
        || {
            btree_v1::collect_symbol_table_nodes_from_source(
                &source.stored(),
                sym_table_msg.btree_address,
                widths,
            )
        },
        visit,
    )
}

/// Calls `visit` with each link of the version 1 group `sym_table_msg` describes, read from
/// `file`.
///
/// `symbol_table_nodes` returns the addresses of the group's symbol table nodes. The name and the
/// cache type of each entry are parsed before `visit` is called with it. A symbolic link's value
/// is parsed by [`SoftValue::path`].
///
/// # Errors
///
/// Returns the [`FormatError`] of the first group structure that does not parse, the error
/// `symbol_table_nodes` or `visit` returns, and the errors of [`RangeReader::read_range`].
fn visit_links<E: From<FormatError>>(
    file: &(impl RangeReader + ?Sized),
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    addresses: AddressMap,
    group_leaf_node_k: Option<NonZeroU16>,
    symbol_table_nodes: impl FnOnce() -> Result<Vec<RelativeAddress>, FormatError>,
    mut visit: impl FnMut(LinkRef<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let heap = read_local_heap(file, sym_table_msg, widths, addresses)?;
    let range = heap.data_segment_range();
    let bytes = file.read_range(range)?;
    let names = heap.data_segment(FileRegion::new(range, &bytes)?)?;

    for address in symbol_table_nodes()? {
        let node = read_symbol_table_node(file, widths, addresses, group_leaf_node_k, address)?;
        for entry in &node.entries {
            visit(LinkRef::parse(names, entry)?)?;
        }
    }
    Ok(())
}

/// A link of a version 1 group, with its name borrowed from the local heap's data segment.
#[derive(Clone, Copy, Debug)]
pub(super) struct LinkRef<'a> {
    pub(super) name: &'a str,
    pub(super) target: TargetRef<'a>,
}

impl<'a> LinkRef<'a> {
    /// Parses `entry` into a link, with the name at its link name offset in `names`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSymbolTableCacheType`] if the cache type of `entry` is not
    /// [`UNCACHED`], [`CACHED_GROUP`], or [`SYMBOLIC_LINK`], and the errors of
    /// [`LocalHeapDataSegment::name`] for the link name.
    fn parse(
        names: LocalHeapDataSegment<'a>,
        entry: &SymbolTableEntry,
    ) -> Result<Self, FormatError> {
        let name = names.name(entry.link_name_offset)?;
        let target = match entry.cache_type {
            UNCACHED | CACHED_GROUP => TargetRef::Hard(entry.object_header_address),
            SYMBOLIC_LINK => {
                // The first four scratch-pad bytes store the local-heap offset of the link value,
                // as defined in "Symbol Table Entry" of the format specification, version 4.0.
                let [a, b, c, d, ..] = entry.scratch_pad;
                TargetRef::Soft(SoftValue {
                    names,
                    offset: u64::from(u32::from_le_bytes([a, b, c, d])),
                })
            }
            other => return Err(FormatError::InvalidSymbolTableCacheType(other)),
        };
        Ok(Self { name, target })
    }

    /// Returns the child entry of a hard link, or `None` for a symbolic link whose value parses.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`SoftValue::path`] for a symbolic link.
    fn into_group_entry(self) -> Result<Option<GroupEntry>, FormatError> {
        let Self { name, target } = self;
        Ok(match target {
            TargetRef::Hard(object_header_address) => Some(GroupEntry {
                name: String::from(name),
                object_header_address,
            }),
            TargetRef::Soft(value) => {
                value.path()?;
                None
            }
        })
    }

    // `H5G__ent_to_link` in `H5Gent.c` (HDF5 1.14.6 and 2.2.0) gives a symbol table entry's link
    // the ASCII character set and no creation index.
    fn into_owned_link(self, offset_width: OffsetWidth) -> Result<OwnedLink, LinkStorageError> {
        let Self { name, target } = self;
        let target = match target {
            TargetRef::Hard(address) if address.is_undefined(offset_width) => {
                return Err(LinkStorageError::UndefinedAddress);
            }
            TargetRef::Hard(object_header_address) => OwnedLinkTarget::Hard {
                object_header_address,
            },
            TargetRef::Soft(value) => OwnedLinkTarget::soft(value.path()?.as_bytes().to_vec()),
        };
        OwnedLink::new(name.as_bytes().to_vec(), CharacterSet::Ascii, target, None)
    }
}

/// The target of a version 1 group link.
#[derive(Clone, Copy, Debug)]
pub(super) enum TargetRef<'a> {
    /// The object header address the symbol table entry stores.
    Hard(RelativeAddress),
    /// The value of a symbolic link.
    Soft(SoftValue<'a>),
}

impl TargetRef<'_> {
    /// Returns the owned [`LinkTarget`], with the value of a symbolic link parsed.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`SoftValue::path`] for a symbolic link.
    pub(super) fn to_link_target(self) -> Result<LinkTarget, FormatError> {
        Ok(match self {
            Self::Hard(object_header_address) => LinkTarget::Hard {
                object_header_address,
            },
            Self::Soft(value) => LinkTarget::soft(String::from(value.path()?)),
        })
    }
}

/// The value of a symbolic link, at `offset` in the local heap's data segment `names`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SoftValue<'a> {
    names: LocalHeapDataSegment<'a>,
    offset: u64,
}

impl<'a> SoftValue<'a> {
    /// Returns the path the symbolic link points to.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`LocalHeapDataSegment::name`].
    fn path(self) -> Result<&'a str, FormatError> {
        self.names.name(self.offset)
    }
}

/// Reads the header of the local heap `sym_table_msg` locates from `file`, and parses it.
///
/// # Errors
///
/// Returns the errors of [`LocalHeapLocator::parse`] and of [`RangeReader::read_range`].
fn read_local_heap(
    file: &(impl RangeReader + ?Sized),
    sym_table_msg: &SymbolTableMessage,
    widths: FormatWidths,
    addresses: AddressMap,
) -> Result<LocalHeap, FormatError> {
    let locator = LocalHeapLocator::new(
        widths,
        addresses.effective_base(),
        sym_table_msg.local_heap_address,
    );
    let range = locator.parse_range()?;
    locator.parse(FileRegion::new(range, &file.read_range(range)?)?)
}

/// Reads the symbol table node at `address` from `file`, its prefix and then its entries in use,
/// and parses it.
///
/// # Errors
///
/// Returns the errors of [`SymbolTableNodeLocator::parse`], of
/// [`SymbolTableEntriesRef::parse`](hdf5_pure_format::__private::SymbolTableEntriesRef::parse),
/// and of [`RangeReader::read_range`].
fn read_symbol_table_node(
    file: &(impl RangeReader + ?Sized),
    widths: FormatWidths,
    addresses: AddressMap,
    group_leaf_node_k: Option<NonZeroU16>,
    address: RelativeAddress,
) -> Result<SymbolTableNode, FormatError> {
    let locator = SymbolTableNodeLocator::new(
        widths,
        addresses.effective_base(),
        address,
        group_leaf_node_k,
    );
    let range = locator.parse_range()?;
    let entries = locator.parse(FileRegion::new(range, &file.read_range(range)?)?)?;
    let range = entries.parse_range();
    entries.parse(FileRegion::new(range, &file.read_range(range)?)?)
}

/// The symbol table entry cache type for an entry without cached metadata.
///
/// Defined in "Symbol Table Entry" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltableentry
const UNCACHED: u32 = 0;

/// The symbol table entry cache type for an entry with cached group metadata.
///
/// Defined in "Symbol Table Entry" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltableentry
pub(super) const CACHED_GROUP: u32 = 1;

/// The symbol table entry cache type of a symbolic link. Its object header address is the
/// undefined address and its scratch pad holds the local heap offset of the link's value, so the
/// entry has no object header in this file. libhdf5 calls this cache type
/// `H5G_CACHED_SLINK`.
///
/// The cache types are defined in "Symbol Table Entry" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltableentry
pub(super) const SYMBOLIC_LINK: u32 = 2;
