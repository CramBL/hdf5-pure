use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::MetadataFrame;
use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::BTreeV2CollectionRoot;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::BTreeV2Layout;
use hdf5_pure_format::__private::BTreeV2Node;
use hdf5_pure_format::__private::BTreeV2NodeView;
use hdf5_pure_format::__private::BTreeV2Record;
use hdf5_pure_format::__private::DecodeFrame;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow;

use crate::view::StoredBytes;

use super::visit::{V2TreeVisitState, V2WalkKind};

/// A metadata source for version 2 B-trees with stored-coordinate offsets.
///
/// With [`Self::new`], the reader delegates metadata reads to the stored view. With
/// [`Self::resident`], it borrows the resident image and reports EOF bounds in stored coordinates.
/// The reader preserves the physical ranges of returned [`MetadataBytes`].
pub struct BTreeV2Source<'a, R: ReadAt<RelativeAddress> + ?Sized> {
    backing: BTreeV2Backing<'a, R>,
}

impl<'a, R: ReadAt<RelativeAddress> + ?Sized> BTreeV2Source<'a, R> {
    /// Borrows a stored view and preserves its metadata read operations.
    pub fn new(source: &'a R) -> Self {
        Self {
            backing: BTreeV2Backing::Stored(source),
        }
    }
}

impl<'a> BTreeV2Source<'a, StoredBytes<'a>> {
    /// Creates a resident reader with stored-coordinate EOF bounds.
    pub fn resident(source: StoredBytes<'a>) -> Self {
        Self {
            backing: BTreeV2Backing::Resident(source.metadata_frame()),
        }
    }
}

impl<R: ReadAt<RelativeAddress> + ?Sized> ReadAt<RelativeAddress> for BTreeV2Source<'_, R> {
    fn len(&self) -> u64 {
        match &self.backing {
            BTreeV2Backing::Stored(source) => source.len(),
            BTreeV2Backing::Resident(frame) => ReadAt::len(frame),
        }
    }

    fn read_into(&self, address: RelativeAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        match &self.backing {
            BTreeV2Backing::Stored(source) => source.read_into(address, buffer),
            BTreeV2Backing::Resident(frame) => {
                ReadAt::read_into(frame, PhysicalAddress::new(address.get()), buffer)
            }
        }
    }

    fn read_metadata_bytes(
        &self,
        address: RelativeAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        match &self.backing {
            BTreeV2Backing::Stored(source) => source.read_metadata_bytes(address, length),
            BTreeV2Backing::Resident(frame) => {
                ReadAt::read_metadata_bytes(frame, PhysicalAddress::new(address.get()), length)
            }
        }
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        match &self.backing {
            BTreeV2Backing::Stored(source) => source.metadata_origin(),
            BTreeV2Backing::Resident(frame) => ReadAt::metadata_origin(frame),
        }
    }

    fn read_metadata(
        &self,
        address: RelativeAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        match &self.backing {
            BTreeV2Backing::Stored(source) => source.read_metadata(address, length),
            BTreeV2Backing::Resident(frame) => {
                ReadAt::read_metadata(frame, PhysicalAddress::new(address.get()), length)
            }
        }
    }
}

enum BTreeV2Backing<'a, R: ReadAt<RelativeAddress> + ?Sized> {
    Resident(MetadataFrame<'a>),
    Stored(&'a R),
}

/// Returns a copy of the matching record along one binary-search path.
///
/// `compare` orders each borrowed record relative to the sought key. Records must be ordered
/// consistently with `compare`. An equal record in an internal node is a match. Returns [`None`]
/// for an empty tree or an absent key. Reads each visited node through
/// [`ReadAt::read_metadata`].
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeV2Signature`] for a repeated node address, and errors from
/// address resolution, metadata reads, node parsing, or `compare`.
pub fn search_btree_v2(
    reader: &(impl ReadAt<RelativeAddress> + ?Sized),
    layout: &BTreeV2Layout,
    compare: impl FnMut(&[u8]) -> Result<Ordering, FormatError>,
) -> Result<Option<Vec<u8>>, FormatError> {
    search_nodes(
        layout,
        |node| {
            let start =
                BaseAddress::new(reader.metadata_origin()?.get()).resolve(node.address())?;
            let length = node.encoded_len()?;
            FileRange::new(start, length.to_u64())?;
            reader.read_metadata(node.address(), length)
        },
        compare,
    )
}

fn search_nodes<'layout, 'reader>(
    layout: &'layout BTreeV2Layout,
    mut read_node: impl FnMut(BTreeV2Node<'layout>) -> Result<MetadataBytes<'reader>, FormatError>,
    mut compare: impl FnMut(&[u8]) -> Result<Ordering, FormatError>,
) -> Result<Option<Vec<u8>>, FormatError> {
    let Some(mut node) = layout.root() else {
        return Ok(None);
    };
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(node.address()) {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let bytes = read_node(node)?;
        let view = BTreeV2NodeView::decode_frame(&bytes, node)?;
        let mut left = 0;
        let mut right = view.record_count();
        while left < right {
            let middle = left + (right - left) / 2;
            match compare(view.record(middle)?)? {
                Ordering::Less => left = middle + 1,
                Ordering::Equal => return Ok(Some(view.record(middle)?.to_vec())),
                Ordering::Greater => right = middle,
            }
        }
        let Some(child) = view.child(left)? else {
            return Ok(None);
        };
        node = child;
    }
}

/// Returns the header and full node allocations in stored-address order.
///
/// Reads metadata through [`ReadAt::read_metadata`]. The returned addresses are relative to
/// the opened image's effective base.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeV2Signature`] for repeated nodes or overlapping allocations,
/// [`FormatError::ResourceLimit`] when the traversal work allowance is exceeded, and errors from
/// metadata reads, checked allocation bounds, and parsing the header or a node.
pub fn collect_btree_v2_storage_extents(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    header_address: RelativeAddress,
    widths: FormatWidths,
) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError> {
    // "Node Size" applies to BTIN and BTLF nodes. BTHD has its own layout and encoded length.
    let header_len =
        hdf5_pure_format::__private::btree_v2_header_size(widths.offsets, widths.lengths);
    let header_extent = extent_in_source(source, header_address, header_len.to_u64())?;
    let header_bytes = source.read_metadata(header_address, header_len)?;
    let header = BTreeV2Header::decode_frame(&header_bytes, widths)?;
    // BTIN and BTLF both have a 6-byte signature/version/type prefix and a 4-byte checksum.
    if header.node_size < 10 {
        return Err(FormatError::UnexpectedEof {
            expected: 10,
            available: u64::from(header.node_size).to_usize()?,
        });
    }

    let mut extents = Vec::with_capacity(1);
    extents.push(header_extent);
    if !storage_header_has_root(&header, widths.offsets)? {
        return Ok(extents);
    }

    let layout = BTreeV2Layout::for_collection(&header, widths.offsets)?;
    let root = layout.root().ok_or(FormatError::InvalidBTreeV2Signature)?;
    walk_nodes(root, widths.offsets, V2WalkKind::Storage, |node| {
        let extent = extent_in_source(source, node.address(), u64::from(header.node_size))?;
        let bytes =
            source.read_metadata(node.address(), u64::from(header.node_size).to_usize()?)?;
        extents.push(extent);
        Ok(bytes)
    })?;

    extents.sort_unstable();
    for pair in extents.windows(2) {
        if pair[0].end() > pair[1].start() {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
    }
    Ok(extents)
}

/// Proves the root fields agree with whether a B-tree has records.
///
/// "Version 2 B-trees" of the [format specification, version 4.0][spec] requires the root address
/// to be undefined for a tree with no records. A non-empty tree requires a defined root address
/// for the structural walk to start from. Requiring the root's record count to be zero for an
/// empty tree also prevents contradictory header state from being accepted merely because there is
/// no node to visit.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
fn storage_header_has_root(
    header: &BTreeV2Header,
    offset_width: OffsetWidth,
) -> Result<bool, FormatError> {
    let root_is_undefined = header.root_node_address.is_undefined(offset_width);
    let valid = if header.total_records == 0 {
        root_is_undefined && header.num_records_in_root == 0
    } else {
        !root_is_undefined
    };
    if !valid {
        return Err(FormatError::InvalidBTreeV2Signature);
    }
    Ok(!root_is_undefined)
}

/// Returns a checked extent after proving its complete byte range lies within `source`.
fn extent_in_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    address: RelativeAddress,
    length: u64,
) -> Result<NonEmptyRange<RelativeAddress>, FormatError> {
    debug_assert!(length > 0, "storage extents are non-empty");
    let positive_length = NonZeroU64::new(length).ok_or(FormatError::OffsetOverflow {
        offset: address.get(),
        length,
    })?;
    let extent = NonEmptyRange::new(address, positive_length)?;
    if extent.end() > RelativeAddress::new(source.len()) {
        return Err(FormatError::UnexpectedSourceEof {
            expected: extent.end().get(),
            available: source.len(),
        });
    }
    Ok(extent)
}

/// Reads all records in tree order from the resident image at stored addresses.
///
/// Checks the root fields with [`BTreeV2Layout::for_collection`] before reading nodes. Returns
/// an empty vector for an undefined empty root or a defined zero-record root accepted for
/// compatibility. Parses each visited node with the header's type and geometry.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeV2Signature`] for contradictory root fields or repeated node
/// addresses, [`FormatError::ResourceLimit`] when the traversal work allowance is exceeded, and
/// errors from address conversion or B-tree parsing.
pub fn collect_btree_v2_records(
    source: StoredBytes<'_>,
    header: &BTreeV2Header,
    offset_width: OffsetWidth,
) -> Result<Vec<BTreeV2Record>, FormatError> {
    let layout = BTreeV2Layout::for_collection(header, offset_width)?;
    let root = match layout.collection_root() {
        BTreeV2CollectionRoot::Empty | BTreeV2CollectionRoot::LegacyEmpty => return Ok(Vec::new()),
        BTreeV2CollectionRoot::NonEmpty(root) => root,
    };
    walk_nodes(root, offset_width, V2WalkKind::Records, |node| {
        let file_data = source.metadata_frame().bytes();
        let start = node.address().get().to_usize()?;
        hdf5_pure_format::__private::ensure_len(file_data, start, 0)?;
        Ok(&file_data[start..])
    })
}

/// Reads all records in tree order through a stored-coordinate view.
///
/// Checks the root fields with [`BTreeV2Layout::for_collection`] before reading nodes. Returns
/// an empty vector for an undefined empty root or a defined zero-record root accepted for
/// compatibility. Parses each node with the header's type and geometry, preserving the source's
/// metadata ownership and physical ranges.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeV2Signature`] for contradictory root fields or a repeated
/// node address, [`FormatError::ResourceLimit`] when the traversal work allowance is exceeded,
/// and errors from metadata reads or B-tree parsing.
pub fn collect_btree_v2_records_from_source(
    source: &BTreeV2Source<'_, impl ReadAt<RelativeAddress> + ?Sized>,
    header: &BTreeV2Header,
    offset_width: OffsetWidth,
) -> Result<Vec<BTreeV2Record>, FormatError> {
    let layout = BTreeV2Layout::for_collection(header, offset_width)?;
    let root = match layout.collection_root() {
        BTreeV2CollectionRoot::Empty | BTreeV2CollectionRoot::LegacyEmpty => return Ok(Vec::new()),
        BTreeV2CollectionRoot::NonEmpty(root) => root,
    };
    walk_nodes(root, offset_width, V2WalkKind::Records, |node| {
        let address = node.address();
        let node_len = u64::from(header.node_size)
            .min(
                RelativeAddress::new(source.len())
                    .checked_distance_from(address)
                    .unwrap_or(0),
            )
            .to_usize()?;
        source.read_metadata(address, node_len)
    })
}

/// Acquires each node once through `read_node` with a shared traversal work allowance.
///
/// # Errors
///
/// Returns errors from [`V2TreeVisitState::walk`], including `read_node` errors.
fn walk_nodes<'layout, B: AsRef<[u8]>>(
    root: BTreeV2Node<'layout>,
    offset_width: OffsetWidth,
    kind: V2WalkKind,
    read_node: impl FnMut(BTreeV2Node<'layout>) -> Result<B, FormatError>,
) -> Result<Vec<BTreeV2Record>, FormatError> {
    V2TreeVisitState::new(root, offset_width, kind).walk(read_node)
}
