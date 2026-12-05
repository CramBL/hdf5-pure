use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::AddressRange;
use hdf5_pure_format::__private::BTreeV1ChunkKey;
use hdf5_pure_format::__private::BTreeV1ChunkNode;
use hdf5_pure_format::__private::BTreeV1ChunkNodeBytes;
use hdf5_pure_format::__private::BTreeV2ChunkRecordContext;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::FilteredSingleChunk;
use hdf5_pure_format::__private::LayoutVersion;
use hdf5_pure_space::__private::Extent;

use crate::address::StoredAddress;
use crate::btree::v1::visit::{AdmittedV1Node, V1InternalNode, V1NodeLevel, V1TreeVisitState};
use crate::btree::v2 as btree_v2;
use crate::btree::v2::BTreeV2Source;
use crate::chunk_grid;
use crate::chunk_grid::{ChunkGrid, ChunkGridSlot, GridOrder};
use crate::chunk_window::ChunkWindow;
use crate::convert::Narrow;
use crate::data_layout::{ChunkIndexLayout, DataLayout};
use crate::dataspace::Dataspace;
use crate::error::FormatError;
use crate::extensible_array;
use crate::fixed_array;
use crate::source::StoredBytes;
use crate::width::{FormatWidths, OffsetWidth};

use super::descriptors::{
    ChunkDimensions, ChunkInfo, ChunkedLayout, ChunkedStorageSpans, StoredChunkSize,
};

/// Returns chunk records in version 1 B-tree traversal order.
///
/// Reads `file_data` in stored coordinates and acquires each complete node header before
/// interpreting it. `ndims` is the dataset rank plus one, including each key's trailing
/// within-element offset.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeSignature`] for a repeated or undefined node address or
/// an incorrect child level, [`FormatError::BTreeV1ChunkKeyOrder`] if an internal node stores
/// a child's left key greater than or equal to its right key, [`FormatError::ResourceLimit`]
/// if the traversal exceeds its work limit, and [`FormatError::AddressTooLarge`] if a node
/// address exceeds the offset width. Returns errors from [`BTreeV1ChunkNode::parse_at`] and
/// entry decoding.
#[cfg(any(doc, test))]
pub(crate) fn collect_chunk_info_from_slice(
    file_data: &[u8],
    btree_address: StoredAddress,
    ndims: usize,
    offset_width: OffsetWidth,
) -> Result<Vec<ChunkInfo>, FormatError> {
    collect_chunk_records(
        |address| {
            BTreeV1ChunkNode::parse_at(file_data, address.get().to_usize()?, offset_width, ndims)
                .map(ChunkNodeBytes::Borrowed)
        },
        offset_width,
        btree_address,
    )
}

/// Returns candidate stored-coordinate ranges for every node in a version 1 chunk B-tree.
///
/// Includes internal and leaf nodes. Chunk payloads are enumerated separately by
/// [`collect_chunk_info_from_slice`]. Each range covers the header, entries in use, and trailing key.
/// Unused node capacity is excluded. The caller establishes exclusive ownership before
/// reclaiming these ranges.
///
/// Returns ranges only after the complete traversal succeeds. `ndims` is the dataset rank
/// plus one, including each key's trailing within-element offset.
///
/// # Errors
///
/// Returns [`FormatError::OffsetOverflow`] if a node's exclusive end exceeds [`u64::MAX`].
/// Returns admission, key-order, node-reading, and parsing errors as in
/// [`collect_chunk_info`].
pub(crate) fn collect_chunk_btree_node_spans<S: ReadAt<StoredAddress> + ?Sized>(
    source: &S,
    btree_address: StoredAddress,
    ndims: usize,
    offset_width: OffsetWidth,
) -> Result<Vec<AddressRange<StoredAddress>>, FormatError> {
    collect_chunk_tree(
        |address| {
            BTreeV1ChunkNodeBytes::read_from_source(source, address, offset_width, ndims)
                .map(ChunkNodeBytes::Source)
        },
        |address, node, spans| {
            spans.push(AddressRange::new(
                address,
                node.node().stored_len().to_u64(),
            )?);
            Ok(())
        },
        |_, _| true,
        offset_width,
        btree_address,
    )
}

/// Returns chunk records through stored-coordinate metadata reads in traversal order.
///
/// The [`ReadAt`] counterpart of [`collect_chunk_info_from_slice`]. Reads each node's complete
/// header before interpreting it, then reads its body through [`ReadAt::read_metadata`].
/// Retains the body's metadata owner while consuming the node and queuing its children.
///
/// # Errors
///
/// Returns the admission and key-order errors of [`collect_chunk_info_from_slice`], and errors
/// from [`ReadAt`] reads, node parsing, or entry decoding.
#[cfg(any(doc, test))]
pub(crate) fn collect_chunk_info<S: ReadAt<StoredAddress> + ?Sized>(
    source: &S,
    btree_address: StoredAddress,
    ndims: usize,
    offset_width: OffsetWidth,
) -> Result<Vec<ChunkInfo>, FormatError> {
    collect_chunk_records(
        |address| {
            BTreeV1ChunkNodeBytes::read_from_source(source, address, offset_width, ndims)
                .map(ChunkNodeBytes::Source)
        },
        offset_width,
        btree_address,
    )
}

/// Walks a version 1 chunk B-tree through `source` and returns validated in-extent chunks.
///
/// If `window` is `Some`, the traversal skips internal subtrees whose key ranges do not intersect
/// `window` and returns only in-extent chunks contained in `window`. If `window` is `None`, it
/// returns every in-extent chunk in the tree.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `chunk_dimensions` is empty or its spatial rank
/// differs from `dataspace`, [`FormatError::InvalidChunkGeometry`] if a chunk dimension is zero or
/// a visited leaf entry is malformed, [`FormatError::BTreeV1ChunkKeyOrder`] if an internal node
/// stores a child's left key greater than or equal to its right key, and errors from [`ReadAt`]
/// reads, tree admission, or node parsing.
pub(crate) fn collect_btree_v1_chunks(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    btree_address: StoredAddress,
    chunk_dimensions: &[u64],
    dataspace: &Dataspace,
    offset_width: OffsetWidth,
    window: Option<&ChunkWindow>,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let ndims = chunk_dimensions.len();
    collect_btree_v1_chunks_with(
        |address| {
            BTreeV1ChunkNodeBytes::read_from_source(source, address, offset_width, ndims)
                .map(ChunkNodeBytes::Source)
        },
        btree_address,
        chunk_dimensions,
        dataspace,
        offset_width,
        window,
    )
}

fn collect_btree_v1_chunks_with<'a>(
    read: impl FnMut(StoredAddress) -> Result<ChunkNodeBytes<'a>, FormatError>,
    btree_address: StoredAddress,
    chunk_dimensions: &[u64],
    dataspace: &Dataspace,
    offset_width: OffsetWidth,
    window: Option<&ChunkWindow>,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let extent = ChunkDimensions::parse(chunk_dimensions)?.match_dataspace(dataspace)?;
    let chunk_dims = extent.chunk_dims();
    let ds_dims = extent.dataset_dims();
    if chunk_dims.contains(&0) {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk dimension must be nonzero",
        ));
    }
    collect_chunk_tree(
        read,
        |_, node, chunks| {
            if let CheckedChunkNode::Leaf(node) = node {
                ChunkInfo::append_validated_v1_leaf_chunks(
                    chunks, *node, chunk_dims, ds_dims, window,
                )?;
            }
            Ok(())
        },
        |left, right| {
            window.is_none_or(|window| window.intersects_key_range(left.offsets(), right.offsets()))
        },
        offset_width,
        btree_address,
    )
}

/// Walks `index` through the resident `source` view and reports chunks in index order.
///
/// Returns an empty vector if the index address is undefined, as it is before the dataset's
/// storage is allocated. [`collect_chunks_for_layout`] walks an index the same way
/// through [`ReadAt`].
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `chunk_dimensions` is empty or the chunk geometry
/// is invalid, and the errors of reading a malformed index.
pub(crate) fn collect_resident_chunks_for_layout(
    source: StoredBytes<'_>,
    index: ChunkIndexLayout,
    chunk_dimensions: &[u64],
    dataspace: &Dataspace,
    elem_size: u64,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let file_data = source.metadata_frame();
    let dimensions = ChunkDimensions::parse(chunk_dimensions)?;
    let Some(addr) = index.address() else {
        return Ok(Vec::new());
    };
    match index {
        ChunkIndexLayout::BTreeV1 { .. } => collect_btree_v1_chunks_with(
            |address| {
                BTreeV1ChunkNode::parse_at(
                    file_data.bytes(),
                    address.get().to_usize()?,
                    widths.offsets,
                    dimensions.ndims(),
                )
                .map(ChunkNodeBytes::Borrowed)
            },
            addr,
            chunk_dimensions,
            dataspace,
            widths.offsets,
            None,
        ),
        ChunkIndexLayout::SingleChunk { filtered, .. } => {
            collect_single_chunk(addr, filtered, dimensions, elem_size)
        }
        ChunkIndexLayout::Implicit { .. } => generate_implicit_chunks(
            addr,
            &index_grid(dataspace, dimensions.spatial(), GridOrder::RowMajor)?,
            elem_size,
        ),
        ChunkIndexLayout::FixedArray { .. } => collect_fixed_array_chunks(
            &source,
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
        ChunkIndexLayout::ExtensibleArray { .. } => collect_extensible_array_chunks(
            &source,
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
        ChunkIndexLayout::BTreeV2 { .. } => collect_btree_v2_chunks(
            &BTreeV2Source::resident(source),
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
    }
}

/// Walks `index` and reports one [`ChunkInfo`] per chunk the file holds.
///
/// Reads the index through `source` in stored coordinates.
/// Returns an empty vector for an index with no address, which is a dataset
/// whose storage was never allocated.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] for invalid layout rank,
/// [`FormatError::InvalidChunkGeometry`] for a zero chunk dimension or malformed version 1
/// leaf entry, [`FormatError::BTreeV1ChunkKeyOrder`] if a version 1 internal node stores a
/// child's left key greater than or equal to its right key, and propagates what the index
/// walkers report for malformed structures.
pub(crate) fn collect_chunks_for_layout(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    index: ChunkIndexLayout,
    chunk_dimensions: &[u64],
    dataspace: &Dataspace,
    elem_size: u64,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let dimensions = ChunkDimensions::parse(chunk_dimensions)?;
    // An undefined index address means no storage is allocated yet, so there is
    // no index to walk and no chunk to report.
    let Some(addr) = index.address() else {
        return Ok(Vec::new());
    };
    match index {
        ChunkIndexLayout::BTreeV1 { .. } => collect_btree_v1_chunks(
            source,
            addr,
            chunk_dimensions,
            dataspace,
            widths.offsets,
            None,
        ),
        ChunkIndexLayout::SingleChunk { filtered, .. } => {
            collect_single_chunk(addr, filtered, dimensions, elem_size)
        }
        ChunkIndexLayout::Implicit { .. } => generate_implicit_chunks(
            addr,
            &index_grid(dataspace, dimensions.spatial(), GridOrder::RowMajor)?,
            elem_size,
        ),
        ChunkIndexLayout::FixedArray { .. } => collect_fixed_array_chunks(
            source,
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
        ChunkIndexLayout::ExtensibleArray { .. } => collect_extensible_array_chunks(
            source,
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
        ChunkIndexLayout::BTreeV2 { .. } => collect_btree_v2_chunks(
            &BTreeV2Source::new(source),
            addr,
            dimensions.spatial(),
            dataspace,
            elem_size,
            widths,
        ),
    }
}

/// Reports each allocated chunk's stored address, size, filter mask, and logical offsets.
///
/// Reads the index described by `layout` through the stored-coordinate `source` view using
/// [`collect_chunks_for_layout`].
///
/// Returns an empty vector when the index address is undefined.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `layout` is not chunked, its chunk dimensions are
/// empty, or its element size is zero, and errors from [`collect_chunks_for_layout`].
pub(crate) fn enumerate_chunks(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    layout: &DataLayout,
    dataspace: &Dataspace,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let chunked = ChunkedLayout::parse(layout, "enumerate_chunks")?;
    let elem_size = ChunkDimensions::parse(chunked.chunk_dimensions())?.nonzero_element_size()?;
    collect_chunks_for_layout(
        source,
        chunked.index(),
        chunked.chunk_dimensions(),
        dataspace,
        elem_size.get(),
        widths,
    )
}

/// Returns the stored-coordinate ranges of a chunked dataset's allocated chunks and index blocks.
///
/// The in-place editor uses these ranges to reclaim the dataset's storage on delete.
///
/// Returns both halves empty when the index address is undefined. The caller checks mutual
/// overlap and file bounds before reclaiming these ranges.
///
/// Chunk data spans come from the same index walkers the reader uses
/// ([`collect_chunks_for_layout`]). Index-structure spans come from
/// [`collect_chunk_index_spans`]. `widths` are the address and length widths from the
/// superblock.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `layout` is not chunked or its chunk dimensions
/// are invalid, or [`FormatError::OffsetOverflow`] if a chunk's exclusive end exceeds
/// [`u64::MAX`]. Propagates index walker errors.
pub(crate) fn collect_chunked_storage_spans(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    layout: &DataLayout,
    dataspace: &Dataspace,
    widths: FormatWidths,
) -> Result<ChunkedStorageSpans, FormatError> {
    let chunked = ChunkedLayout::parse(layout, "collect_chunked_storage_spans")?;
    let chunk_index = chunked.index();
    let chunk_dimensions = chunked.chunk_dimensions();
    // An undefined index address means no storage is allocated yet.
    if chunk_index.address().is_none() {
        return Ok(ChunkedStorageSpans {
            data: Vec::new(),
            index: Vec::new(),
        });
    }
    let dimensions = ChunkDimensions::parse(chunk_dimensions)?;
    let elem_size = dimensions.nonzero_element_size()?.get();

    let mut data: Vec<AddressRange<StoredAddress>> = Vec::new();

    if let ChunkIndexLayout::FixedArray {
        address: Some(address),
    } = chunk_index
    {
        let chunk_bytes = chunk_grid::chunk_byte_size(dimensions.spatial(), elem_size)?;
        fixed_array::read_chunks(source, widths, address, chunk_bytes, |_, record| {
            if record.stored_size != 0 {
                data.push(AddressRange::new(record.address, record.stored_size)?);
            }
            Ok(())
        })?;
        let index = collect_chunk_index_spans(source, chunk_index, dimensions.ndims(), widths)?;
        return Ok(ChunkedStorageSpans { data, index });
    }

    // Chunk data blocks (the walkers omit unallocated chunks). Build checked ranges before the
    // caller can admit any of them to returned-space state.
    for ci in collect_chunks_for_layout(
        source,
        chunk_index,
        chunk_dimensions,
        dataspace,
        elem_size,
        widths,
    )? {
        if let Some(range) = ci.non_empty_stored_range()? {
            data.push(range);
        }
    }

    // The chunk index's own structure blocks.
    let index = collect_chunk_index_spans(source, chunk_index, dimensions.ndims(), widths)?;
    Ok(ChunkedStorageSpans { data, index })
}

/// Returns the stored-coordinate ranges of the index blocks described by `layout`.
///
/// The editor uses these ranges to determine whether it can rebuild the index in one contiguous
/// region. Returns an empty vector for an undefined index address, a single-chunk index, or an
/// implicit index.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if `layout` is not chunked. Propagates errors from
/// [`collect_chunk_index_spans`].
pub(crate) fn chunk_index_spans(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    layout: &DataLayout,
    widths: FormatWidths,
) -> Result<Vec<AddressRange<StoredAddress>>, FormatError> {
    let chunked = ChunkedLayout::parse(layout, "chunk_index_spans")?;
    collect_chunk_index_spans(
        source,
        chunked.index(),
        chunked.chunk_dimensions().len(),
        widths,
    )
}

#[cfg(any(doc, test))]
fn collect_chunk_records<'a>(
    read: impl FnMut(StoredAddress) -> Result<ChunkNodeBytes<'a>, FormatError>,
    width: OffsetWidth,
    root: StoredAddress,
) -> Result<Vec<ChunkInfo>, FormatError> {
    collect_chunk_tree(
        read,
        |_, node, chunks| {
            if let CheckedChunkNode::Leaf(node) = node {
                ChunkInfo::append_leaf_chunks(chunks, *node)?;
            }
            Ok(())
        },
        |_, _| true,
        width,
        root,
    )
}

/// Collects results from one admitted traversal.
///
/// Calls `consume` for every decoded node before queuing internal children that `include_child`
/// selects.
///
/// # Errors
///
/// Returns [`FormatError::BTreeV1ChunkKeyOrder`] if an internal node stores a child's left key
/// greater than or equal to its right key, and admission, node-reading, level-checking, or
/// consumer errors.
fn collect_chunk_tree<'a, T>(
    mut read: impl FnMut(StoredAddress) -> Result<ChunkNodeBytes<'a>, FormatError>,
    mut consume: impl FnMut(
        StoredAddress,
        &CheckedChunkNode<'_>,
        &mut Vec<T>,
    ) -> Result<(), FormatError>,
    mut include_child: impl FnMut(BTreeV1ChunkKey<'_>, BTreeV1ChunkKey<'_>) -> bool,
    width: OffsetWidth,
    root: StoredAddress,
) -> Result<Vec<T>, FormatError> {
    let mut visits = V1TreeVisitState::new(root, width);
    let mut result = Vec::new();
    while let Some(admitted) = visits.next()? {
        let address = admitted.address();
        let bytes = read(address)?;
        let node = CheckedChunkNode::parse(bytes.node(), admitted)?;
        consume(address, &node, &mut result)?;
        if let CheckedChunkNode::Internal { level, node } = node {
            let children = node.child_ranges().filter_map(|range| match range {
                Ok((left, child, right)) => {
                    if left.offsets().cmp(right.offsets()) != Ordering::Less {
                        return Some(Err(FormatError::BTreeV1ChunkKeyOrder));
                    }
                    include_child(left, right).then_some(Ok(child))
                }
                Err(error) => Some(Err(error)),
            });
            visits.push_children(level, children)?;
        }
    }
    Ok(result)
}

/// A borrowed resident node or an owned metadata buffer read through [`ReadAt`].
enum ChunkNodeBytes<'a> {
    Borrowed(BTreeV1ChunkNode<'a>),
    Source(BTreeV1ChunkNodeBytes<'a>),
}

impl ChunkNodeBytes<'_> {
    fn node(&self) -> BTreeV1ChunkNode<'_> {
        match self {
            Self::Borrowed(node) => *node,
            Self::Source(bytes) => bytes.node(),
        }
    }
}

/// A chunk node with a checked level for this traversal.
enum CheckedChunkNode<'a> {
    Internal {
        level: V1InternalNode,
        node: BTreeV1ChunkNode<'a>,
    },
    Leaf(BTreeV1ChunkNode<'a>),
}

impl<'a> CheckedChunkNode<'a> {
    fn parse(node: BTreeV1ChunkNode<'a>, admitted: AdmittedV1Node) -> Result<Self, FormatError> {
        Ok(match admitted.parse_level(node.node_level())? {
            V1NodeLevel::Internal(level) => Self::Internal { level, node },
            V1NodeLevel::Leaf => Self::Leaf(node),
        })
    }

    fn node(&self) -> BTreeV1ChunkNode<'_> {
        match self {
            Self::Internal { node, .. } | Self::Leaf(node) => *node,
        }
    }
}

/// Returns one [`ChunkInfo`] per chunk in the current extent of `grid`, under an Implicit index
/// whose array of chunks starts at `data_address`.
///
/// An Implicit index is an array of chunks in slot order: the chunk at slot `n` of the maximum
/// chunk grid starts `n` chunk sizes past `data_address`. The index is defined in "The Implicit
/// Index" of the [format specification, version 4.0][spec], which counts the chunks along each
/// dimension from
/// the current extent. libhdf5 counts them from the maximum extent, in
/// `H5D__none_idx_get_addr` (`H5Dnone.c`, HDF5 2.2.0).
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the byte size of a chunk, the offset of a chunk in
/// the array, or the address of a chunk does not fit in a `u64`, and propagates the errors of
/// [`ChunkGrid::slots_in_extent`].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_implicit
fn generate_implicit_chunks(
    data_address: StoredAddress,
    grid: &ChunkGrid,
    element_size: u64,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let chunk_byte_size = grid.chunk_byte_size(element_size)?;
    let slots = grid.slots_in_extent()?;
    let mut chunks = Vec::with_capacity(slots.len());
    for ChunkGridSlot { slot, offsets } in slots {
        let byte_offset = slot.checked_mul(chunk_byte_size).ok_or_else(|| {
            FormatError::ChunkedReadError(
                "implicit chunk slot resolves past the addressable data block".into(),
            )
        })?;
        let address = data_address.checked_add(byte_offset).map_err(|_error| {
            FormatError::ChunkedReadError(
                "implicit chunk address resolves past the addressable file".into(),
            )
        })?;
        chunks.push(ChunkInfo {
            chunk_size: StoredChunkSize::v4(chunk_byte_size),
            filter_mask: 0,
            offsets,
            address,
        });
    }
    Ok(chunks)
}

/// The chunk grid a dataset's positional index numbers its slots over.
///
/// Built from the dataspace's *maximum* extent, falling back to its current
/// one, because that is what the slot numbering is taken over. `order` specifies
/// whether the index rotates an unlimited dimension to the front. See
/// [`crate::chunk_grid`] for the rule itself.
fn index_grid(
    dataspace: &Dataspace,
    spatial_chunk_dims: &[u64],
    order: GridOrder,
) -> Result<ChunkGrid, FormatError> {
    ChunkGrid::new(
        spatial_chunk_dims,
        dataspace.dimensions(),
        dataspace.max_dimensions(),
        order,
    )
}

/// Builds the single [`ChunkInfo`] entry for a single-chunk index at `address`.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the logical chunk byte size overflows [`u64`].
fn collect_single_chunk(
    address: StoredAddress,
    filtered: Option<FilteredSingleChunk>,
    dimensions: ChunkDimensions<'_>,
    elem_size: u64,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let chunk_byte_size = chunk_grid::chunk_byte_size(dimensions.spatial(), elem_size)?;
    let (chunk_size, filter_mask) = match filtered {
        Some(filtered) => (filtered.filtered_size, filtered.filter_mask),
        None => (chunk_byte_size, 0),
    };
    Ok(vec![ChunkInfo {
        chunk_size: StoredChunkSize::v4(chunk_size),
        filter_mask,
        offsets: vec![0u64; dimensions.rank()],
        address,
    }])
}

/// Reads every allocated in-extent chunk record from the Fixed Array at `address`.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] for invalid chunk geometry or out-of-range slot
/// offsets, and propagates errors from [`fixed_array::read_chunks`].
fn collect_fixed_array_chunks(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    address: StoredAddress,
    spatial_dims: &[u64],
    dataspace: &Dataspace,
    elem_size: u64,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let grid = index_grid(dataspace, spatial_dims, GridOrder::RowMajor)?;
    let mut chunks = Vec::new();
    fixed_array::read_chunks(
        source,
        widths,
        address,
        grid.chunk_byte_size(elem_size)?,
        |slot, record| {
            chunks.extend(ChunkInfo::in_extent(&grid, slot, record)?);
            Ok(())
        },
    )?;
    Ok(chunks)
}

/// Reads every allocated in-extent chunk record from the Extensible Array at `address`.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] for invalid chunk geometry or out-of-range slot
/// offsets, and propagates errors from [`extensible_array::read_chunks`].
fn collect_extensible_array_chunks(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    address: StoredAddress,
    spatial_dims: &[u64],
    dataspace: &Dataspace,
    elem_size: u64,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    let grid = index_grid(dataspace, spatial_dims, GridOrder::UnlimitedFirst)?;
    let mut chunks = Vec::new();
    extensible_array::read_chunks(
        source,
        widths,
        address,
        grid.chunk_byte_size(elem_size)?,
        |slot, record| {
            chunks.extend(ChunkInfo::in_extent(&grid, slot, record)?);
            Ok(())
        },
    )?;
    Ok(chunks)
}

/// Decodes every allocated chunk record in a version 2 B-tree.
fn collect_btree_v2_chunks(
    source: &BTreeV2Source<'_, impl ReadAt<StoredAddress> + ?Sized>,
    header_address: StoredAddress,
    chunk_dims: &[u64],
    dataspace: &Dataspace,
    elem_size: u64,
    widths: FormatWidths,
) -> Result<Vec<ChunkInfo>, FormatError> {
    if dataspace.dimensions().len() != chunk_dims.len() {
        return Err(FormatError::ChunkedReadError(format!(
            "rank mismatch: dataspace has {} dims, layout has {} chunk dims",
            dataspace.dimensions().len(),
            chunk_dims.len()
        )));
    }

    let fixed_chunk_size = NonZeroU64::new(chunk_grid::chunk_byte_size(chunk_dims, elem_size)?)
        .ok_or(FormatError::InvalidChunkGeometry(
            "version 2 B-tree chunks must have a non-zero logical size",
        ))?;
    let header = BTreeV2Header::parse_from_source(source, header_address, widths)?;
    if u64::from(header.num_records_in_root) > header.total_records {
        return Err(FormatError::ChunkedReadError(
            "version 2 B-tree root record count exceeds the total record count".into(),
        ));
    }
    let context = BTreeV2ChunkRecordContext::new(
        header.tree_type,
        widths.offsets,
        chunk_dims.len(),
        fixed_chunk_size,
        LayoutVersion::Four,
    )?;
    context.require_record_size(header.record_size)?;

    let records = btree_v2::collect_btree_v2_records_from_source(source, &header, widths.offsets)?;
    let expected_records = header.total_records.to_usize()?;
    if records.len() != expected_records {
        return Err(FormatError::ChunkedReadError(format!(
            "version 2 B-tree header declares {expected_records} records but traversal returned \
             {}",
            records.len()
        )));
    }

    let mut chunks = Vec::with_capacity(records.len());
    for raw in records {
        let record = context.decode(&raw)?;
        let offsets = chunk_grid::offsets_from_scaled(chunk_dims, &record.scaled_offsets)?;
        let end = record.address.checked_add(record.stored_size)?;
        if end.get() > source.len() {
            return Err(FormatError::ChunkedReadError(format!(
                "version 2 B-tree chunk at {} with size {} extends past the source length {}",
                record.address.get(),
                record.stored_size,
                source.len()
            )));
        }
        if offsets
            .iter()
            .zip(dataspace.dimensions())
            .any(|(offset, dimension)| offset >= dimension)
        {
            continue;
        }
        chunks.push(ChunkInfo {
            chunk_size: StoredChunkSize::v4(record.stored_size),
            filter_mask: record.filter_mask,
            offsets,
            address: record.address,
        });
    }
    Ok(chunks)
}

/// Returns the stored-coordinate ranges of a chunked dataset's index *structure*
/// (not its chunk data): the B-tree v1 nodes, fixed-array header and data block,
/// or extensible-array header, index, super, and data blocks, by index type.
/// Single-chunk and implicit indexes have no separate structure (their footprint is the chunk
/// data alone), so they return an empty vector. Version 2 B-trees use the generic storage walker,
/// which returns the exact `BTHD`, `BTIN`, and `BTLF` allocations.
///
/// `ndims` is `chunk_dimensions.len()` (rank + 1), as [`collect_chunk_info_from_slice`]
/// takes. Shared by [`collect_chunked_storage_spans`] and kept separate so the
/// per-type dispatch lives next to the chunk-data dispatch it mirrors.
///
/// # Errors
///
/// Propagates errors from the selected index walker.
fn collect_chunk_index_spans(
    source: &(impl ReadAt<StoredAddress> + ?Sized),
    index: ChunkIndexLayout,
    ndims: usize,
    widths: FormatWidths,
) -> Result<Vec<AddressRange<StoredAddress>>, FormatError> {
    // An undefined index address means the index structure was never written.
    let Some(index_addr) = index.address() else {
        return Ok(Vec::new());
    };
    match index {
        ChunkIndexLayout::BTreeV1 { .. } => {
            collect_chunk_btree_node_spans(source, index_addr, ndims, widths.offsets)
        }
        // Single chunk and implicit indexes have no separate index structure.
        ChunkIndexLayout::SingleChunk { .. } | ChunkIndexLayout::Implicit { .. } => Ok(Vec::new()),
        ChunkIndexLayout::FixedArray { .. } => fixed_array::index_spans(source, widths, index_addr),
        ChunkIndexLayout::ExtensibleArray { .. } => {
            extensible_array::index_spans(source, widths, index_addr)
        }
        ChunkIndexLayout::BTreeV2 { .. } => {
            btree_v2::collect_btree_v2_storage_extents(source, index_addr, widths)
                .map(|extents| extents.into_iter().map(Extent::range).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use rstest::rstest;

    use crate::address::{StoredAddress, StoredAddressExt};
    use crate::chunk_grid::{ChunkGrid, GridOrder};
    use crate::dataspace::MaxExtent;

    #[rstest]
    #[case::one_dimensional(
        vec![100],
        None,
        vec![20],
        8,
        vec![
            (0x1000, vec![0], 160),
            (0x10a0, vec![20], 160),
            (0x1140, vec![40], 160),
            (0x11e0, vec![60], 160),
            (0x1280, vec![80], 160),
        ],
    )]
    #[case::two_dimensional(
        vec![10, 6],
        None,
        vec![4, 3],
        4,
        vec![
            (0x1000, vec![0, 0], 48),
            (0x1030, vec![0, 3], 48),
            (0x1060, vec![4, 0], 48),
            (0x1090, vec![4, 3], 48),
            (0x10c0, vec![8, 0], 48),
            (0x10f0, vec![8, 3], 48),
        ],
    )]
    #[case::partial_edge(
        vec![25],
        None,
        vec![10],
        8,
        vec![
            (0x1000, vec![0], 80),
            (0x1050, vec![10], 80),
            (0x10a0, vec![20], 80),
        ],
    )]
    #[case::large_element_width(
        vec![1],
        None,
        vec![1],
        u64::from(u32::MAX) + 1,
        vec![(0x1000, vec![0], u64::from(u32::MAX) + 1)],
    )]
    #[case::maximum_extent_stride(
        vec![4, 4],
        Some(vec![MaxExtent::Fixed(4), MaxExtent::Fixed(8)]),
        vec![2, 2],
        4,
        vec![
            (0x1000, vec![0, 0], 16),
            (0x1010, vec![0, 2], 16),
            (0x1040, vec![2, 0], 16),
            (0x1050, vec![2, 2], 16),
        ],
    )]
    fn implicit_chunks_follow_the_index_grid(
        #[case] dims: Vec<u64>,
        #[case] max_dims: Option<Vec<MaxExtent>>,
        #[case] chunk_dims: Vec<u64>,
        #[case] element_size: u64,
        #[case] expected: Vec<(u64, Vec<u64>, u64)>,
    ) {
        let grid =
            ChunkGrid::new(&chunk_dims, &dims, max_dims.as_deref(), GridOrder::RowMajor).unwrap();
        let chunks =
            super::generate_implicit_chunks(StoredAddress::new(0x1000), &grid, element_size)
                .unwrap();
        let actual: Vec<_> = chunks
            .into_iter()
            .map(|chunk| (chunk.address.get(), chunk.offsets, chunk.chunk_size.get()))
            .collect();
        assert_eq!(actual, expected);
    }
}
