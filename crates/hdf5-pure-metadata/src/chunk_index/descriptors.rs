use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use hdf5_pure_core::{AddressRange, FormatError, RelativeAddress};
use hdf5_pure_format::__private::BTreeV1ChunkNode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::Dataspace;
use hdf5_pure_format::__private::Narrow;

use crate::chunk_grid::ChunkGrid;
use crate::chunk_window::ChunkWindow;

/// Whether a read runs a chunk's bytes through the filter pipeline, with the filter mask of a
/// filtered chunk.
///
/// A writer stores the mask in the chunk's index record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkFiltering {
    /// The pipeline produced the stored bytes, and this mask holds the filters
    /// it skipped for this chunk.
    Filtered { filter_mask: u32 },
    /// The stored bytes are the chunk's data.
    Unfiltered,
}

impl ChunkFiltering {
    /// Returns how `chunk` is stored, from the layout flags and the chunk's
    /// place in the dataset.
    ///
    /// Under [`ChunkedLayoutFlags::partial_edge_chunks_stored_unfiltered`] a chunk
    /// that extends past the dataset's extent is [`Self::Unfiltered`]. Every other
    /// chunk is [`Self::Filtered`], with the mask its index record stores.
    pub fn for_chunk(
        flags: ChunkedLayoutFlags,
        chunk_dims: &[u64],
        ds_dims: &[u64],
        chunk: &ChunkInfo,
    ) -> Self {
        Self::for_extent(
            flags,
            chunk_dims,
            ds_dims,
            &chunk.offsets,
            chunk.filter_mask,
        )
    }

    /// Returns how a chunk at `offsets` is stored, from the layout flags and the dataset extent.
    ///
    /// Under [`ChunkedLayoutFlags::partial_edge_chunks_stored_unfiltered`] a chunk that extends
    /// past `ds_dims` is [`Self::Unfiltered`]. Every other chunk is [`Self::Filtered`] with
    /// `filter_mask`.
    pub fn for_extent(
        flags: ChunkedLayoutFlags,
        chunk_dims: &[u64],
        ds_dims: &[u64],
        offsets: &[u64],
        filter_mask: u32,
    ) -> Self {
        if flags.partial_edge_chunks_stored_unfiltered()
            && extends_past_extent(chunk_dims, ds_dims, offsets)
        {
            return Self::Unfiltered;
        }
        Self::Filtered { filter_mask }
    }

    /// Returns `true` if the chunk is stored without filtering.
    pub const fn is_unfiltered(self) -> bool {
        matches!(self, Self::Unfiltered)
    }
}

/// Returns `true` if the chunk at `offsets` extends past the dataset's extent.
///
/// `H5D__chunk_is_partial_edge_chunk` in `H5Dchunk.c` (HDF5 1.14.6) tests the
/// same condition on the scaled chunk coordinate, against the dataset's current
/// extent. A version 1 B-tree's offset vector holds a trailing element offset
/// beyond the dataset's dimensions, so the zip stops at the dataset's rank.
/// An overflowing coordinate sum counts as past the extent.
pub fn extends_past_extent(chunk_dims: &[u64], ds_dims: &[u64], offsets: &[u64]) -> bool {
    chunk_dims
        .iter()
        .zip(ds_dims)
        .zip(offsets)
        .any(|((&chunk_dim, &ds_dim), &offset)| {
            offset.checked_add(chunk_dim).is_none_or(|end| end > ds_dim)
        })
}

/// Information about a single chunk in a chunked dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkInfo {
    /// Size of chunk data in the file (after compression).
    pub chunk_size: StoredChunkSize,
    /// Mask of filters skipped for this chunk (0 means every filter ran).
    pub filter_mask: u32,
    /// N-dimensional offset of this chunk in dataset space.
    pub offsets: Vec<u64>,
    /// Address of the chunk data, as the chunk index stores it.
    ///
    /// A caller that reads the bytes from a source that is not framed at the base address adds
    /// the base first.
    pub address: RelativeAddress,
}

impl ChunkInfo {
    /// Appends the chunk records of a version 1 B-tree leaf.
    ///
    /// # Errors
    ///
    /// Returns errors from [`BTreeV1ChunkNode::entries`].
    pub(super) fn append_leaf_chunks(
        chunks: &mut Vec<Self>,
        node: BTreeV1ChunkNode<'_>,
    ) -> Result<(), FormatError> {
        chunks.reserve(usize::from(node.entries_used()));
        for entry in node.entries() {
            let (key, address) = entry?;
            chunks.push(Self {
                chunk_size: StoredChunkSize::btree_v1(key.chunk_size),
                filter_mask: key.filter_mask,
                offsets: key.offsets().collect(),
                address,
            });
        }
        Ok(())
    }

    /// Appends validated, in-extent chunk records from a version 1 B-tree leaf.
    ///
    /// Validates every entry in `node` against `chunk_dims` and `ds_dims`. Appends each entry
    /// whose origin lies within `ds_dims` and that `window` contains, or every in-extent entry
    /// when `window` is `None`.
    ///
    /// # Errors
    ///
    /// Returns errors from [`BTreeV1ChunkNode::entries`] and [`validate_v1_leaf_entry`].
    pub(super) fn append_validated_v1_leaf_chunks(
        chunks: &mut Vec<Self>,
        node: BTreeV1ChunkNode<'_>,
        chunk_dims: &[u64],
        ds_dims: &[u64],
        window: Option<&ChunkWindow>,
    ) -> Result<(), FormatError> {
        if window.is_none() {
            chunks.reserve(usize::from(node.entries_used()));
        }
        for entry in node.entries() {
            let (key, address) = entry?;
            let chunk_size = StoredChunkSize::btree_v1(key.chunk_size);
            let in_extent = validate_v1_leaf_entry(key.offsets(), chunk_size, chunk_dims, ds_dims)?;
            if in_extent && window.is_none_or(|window| window.contains_chunk(key.offsets())) {
                chunks.push(Self {
                    chunk_size,
                    filter_mask: key.filter_mask,
                    offsets: key.offsets().collect(),
                    address,
                });
            }
        }
        Ok(())
    }

    /// Returns the chunk `record` describes at `slot` of `grid`, or `None` where the slot is
    /// outside the extent of the dataset.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `grid` has a dimension of no chunks, or if
    /// `slot` resolves past the offsets a `u64` holds.
    pub(super) fn in_extent(
        grid: &ChunkGrid,
        slot: u64,
        ChunkRecord {
            address,
            stored_size,
            filter_mask,
        }: ChunkRecord,
    ) -> Result<Option<Self>, FormatError> {
        Ok(grid.offsets_in_extent(slot)?.map(|offsets| Self {
            chunk_size: StoredChunkSize::v4(stored_size),
            filter_mask,
            offsets,
            address,
        }))
    }

    /// Returns the chunk's stored-coordinate address range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the range end exceeds [`u64::MAX`].
    pub fn stored_range(&self) -> Result<AddressRange<RelativeAddress>, FormatError> {
        AddressRange::new(self.address, self.chunk_size.get())
    }

    /// Returns the chunk's stored-coordinate address range, or `None` if its stored size is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the range end exceeds [`u64::MAX`].
    pub fn non_empty_stored_range(
        &self,
    ) -> Result<Option<AddressRange<RelativeAddress>>, FormatError> {
        if self.chunk_size.is_zero() {
            return Ok(None);
        }
        self.stored_range().map(Some)
    }
}

/// The stored byte size of a chunk, distinguished by its index format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredChunkSize {
    /// A version 1 B-tree stores the chunk size in a four-byte field.
    BTreeV1(u32),
    /// A version 4 chunk index stores the chunk size in a variable-width field.
    V4(u64),
}

impl StoredChunkSize {
    /// Wraps the stored chunk size from a version 1 B-tree record.
    pub const fn btree_v1(size: u32) -> Self {
        Self::BTreeV1(size)
    }

    /// Wraps the stored chunk size from a version 4 chunk index.
    pub const fn v4(size: u64) -> Self {
        Self::V4(size)
    }

    /// Returns the stored chunk size as a `u64`.
    pub const fn get(self) -> u64 {
        match self {
            Self::BTreeV1(size) => size as u64,
            Self::V4(size) => size,
        }
    }

    /// Returns `true` if the stored chunk size is zero.
    pub const fn is_zero(self) -> bool {
        self.get() == 0
    }

    /// Converts the stored chunk size to `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the size is larger
    /// than this platform can address.
    pub fn to_usize(self) -> Result<usize, FormatError> {
        self.get().to_usize()
    }
}

/// A chunked dataset's on-disk footprint, split by the two kinds of structure it
/// occupies: `data` holds the chunk data blocks and `index` holds the chunk
/// index's own structure blocks. Callers that only need the whole footprint can
/// concatenate the two.
///
/// The split describes storage structure. A caller reclaiming these spans separately establishes
/// the PAGE class appropriate to each index kind and its proven placement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChunkedStorageSpans {
    pub data: Vec<AddressRange<RelativeAddress>>,
    pub index: Vec<AddressRange<RelativeAddress>>,
}

/// Checked chunk dimensions split into spatial extents and trailing element size.
///
/// A chunked data layout stores the dataset's spatial chunk dimensions followed by one trailing
/// element-size entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkDimensions<'a> {
    spatial: &'a [u64],
    element_size: u64,
}

impl<'a> ChunkDimensions<'a> {
    /// Splits a layout's chunk dimensions into spatial extents and trailing element size.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `chunk_dimensions` is empty.
    pub fn parse(chunk_dimensions: &'a [u64]) -> Result<Self, FormatError> {
        let Some((&element_size, spatial)) = chunk_dimensions.split_last() else {
            return Err(FormatError::ChunkedReadError(
                "chunked layout has no dimensions".into(),
            ));
        };
        Ok(Self {
            spatial,
            element_size,
        })
    }

    /// Returns the total dimension count, including the trailing element-size entry.
    pub const fn ndims(self) -> usize {
        self.spatial.len() + 1
    }

    /// Returns the spatial rank, excluding the trailing element-size entry.
    pub const fn rank(self) -> usize {
        self.spatial.len()
    }

    /// Returns the spatial chunk dimensions.
    pub const fn spatial(self) -> &'a [u64] {
        self.spatial
    }

    /// Returns the trailing element size as a non-zero byte count.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the element size is zero.
    pub fn nonzero_element_size(self) -> Result<NonZeroU64, FormatError> {
        NonZeroU64::new(self.element_size).ok_or_else(|| {
            FormatError::ChunkedReadError("chunked layout has a zero element size".into())
        })
    }

    /// Checks that `dataspace` has the same rank and returns the paired [`ChunkedExtent`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the dataspace rank differs from
    /// [`Self::rank`].
    pub fn match_dataspace(
        self,
        dataspace: &'a Dataspace,
    ) -> Result<ChunkedExtent<'a>, FormatError> {
        let ds_dims = dataspace.dimensions();
        if ds_dims.len() != self.rank() {
            return Err(FormatError::ChunkedReadError(format!(
                "rank mismatch: dataspace has {} dims, layout has {} chunk dims (rank={})",
                ds_dims.len(),
                self.ndims(),
                self.rank()
            )));
        }
        Ok(ChunkedExtent {
            chunk_dims: self.spatial,
            dataset_dims: ds_dims,
        })
    }
}

/// Spatial chunk dimensions paired with a rank-matched dataspace extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkedExtent<'a> {
    chunk_dims: &'a [u64],
    dataset_dims: &'a [u64],
}

impl<'a> ChunkedExtent<'a> {
    /// Returns the spatial chunk dimensions.
    pub const fn chunk_dims(self) -> &'a [u64] {
        self.chunk_dims
    }

    /// Returns the dataset's current dimensions.
    pub const fn dataset_dims(self) -> &'a [u64] {
        self.dataset_dims
    }
}

/// Borrowed chunk dimensions and index layout extracted from a chunked [`DataLayout`].
#[derive(Clone, Copy, Debug)]
pub(super) struct ChunkedLayout<'a> {
    chunk_dimensions: &'a [u64],
    index: ChunkIndexLayout,
}

impl<'a> ChunkedLayout<'a> {
    /// Extracts the chunk dimensions and index layout from `layout`.
    ///
    /// `operation` identifies the caller in the error message when `layout` is not chunked.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `layout` is not [`DataLayout::Chunked`].
    pub(super) fn parse(layout: &'a DataLayout, operation: &str) -> Result<Self, FormatError> {
        let DataLayout::Chunked {
            chunk_dimensions,
            index,
            ..
        } = layout
        else {
            return Err(FormatError::ChunkedReadError(format!(
                "{operation} called on a non-chunked layout"
            )));
        };
        Ok(Self {
            chunk_dimensions,
            index: *index,
        })
    }

    /// Returns the raw chunk dimensions slice, including the trailing element-size entry.
    pub(super) const fn chunk_dimensions(self) -> &'a [u64] {
        self.chunk_dimensions
    }

    /// Returns the chunk index layout.
    pub(super) const fn index(self) -> ChunkIndexLayout {
        self.index
    }
}

/// Validates a version 1 B-tree leaf entry and returns `true` if its origin lies within `ds_dims`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_size` is zero, `offsets` has fewer
/// coordinates than `chunk_dims`, any chunk dimension is zero, an offset is not a multiple of
/// its chunk dimension, or any trailing coordinate is nonzero.
fn validate_v1_leaf_entry(
    offsets: impl IntoIterator<Item = u64>,
    chunk_size: StoredChunkSize,
    chunk_dims: &[u64],
    ds_dims: &[u64],
) -> Result<bool, FormatError> {
    if chunk_size.is_zero() {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk stored size must be nonzero",
        ));
    }
    let mut offsets = offsets.into_iter();
    let mut in_extent = true;
    for (&chunk_dim, &extent) in chunk_dims.iter().zip(ds_dims) {
        let Some(offset) = offsets.next() else {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk key has fewer offsets than the dataset rank",
            ));
        };
        let chunk_dim = NonZeroU64::new(chunk_dim).ok_or(FormatError::InvalidChunkGeometry(
            "chunk dimension must be nonzero",
        ))?;
        if !offset.is_multiple_of(chunk_dim.get()) {
            return Err(FormatError::InvalidChunkGeometry(
                "chunk offset is not a multiple of the chunk dimension",
            ));
        }
        in_extent &= offset < extent;
    }
    if offsets.any(|trailing| trailing != 0) {
        return Err(FormatError::InvalidChunkGeometry(
            "chunk key trailing element offset must be zero",
        ));
    }
    Ok(in_extent)
}
