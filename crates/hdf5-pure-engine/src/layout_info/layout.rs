//! Dataset storage layout, chunk index, and per-chunk inspection types.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::__private::Dims;
use hdf5_pure_core::__private::PipelineFilterMask;
use hdf5_pure_core::FilterMask;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::ChunkIndexLayout;

use super::Filter;
use crate::PartialEdgeFiltering;

/// How a dataset's raw data is arranged on disk.
///
/// An enumeration of HDF5 layout classes (`H5Pget_layout`), normalized into
/// the per-class facts needed to locate or size the data without decoding it.
/// Obtain it with `Dataset::layout`.
///
/// Use it to choose a reading strategy: a [`Contiguous`](Layout::Contiguous)
/// dataset is a single seek-and-read, while a [`Chunked`](Layout::Chunked)
/// dataset is read (and, for an appendable index, grown) one chunk at a time.
/// Enumerate its chunks with `Dataset::chunks`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Layout {
    /// Stored inline in the dataset's object header, as used for tiny datasets.
    /// The bytes are already resident once the header is read, so there is no
    /// separate file region to seek to. `size` is the inline byte count.
    Compact {
        /// The number of raw bytes stored inline.
        size: u64,
    },
    /// Stored as one contiguous run of bytes.
    Contiguous {
        /// Where the contiguous run is stored, or whether it is unallocated.
        storage: ContiguousStorage,
        /// The length of the run in bytes.
        size: u64,
    },
    /// Stored as a grid of independently located (and optionally filtered)
    /// chunks. Filtered datasets are always chunked.
    Chunked {
        /// The chunk edge lengths, one per dataset dimension, in the same order
        /// as `Dataset::shape`. This is the value returned by
        /// `Dataset::chunk_shape`. The on-disk
        /// element-size dimension is stripped.
        chunk_shape: Vec<u64>,
        /// The index that maps chunk coordinates to file addresses, which
        /// governs append eligibility (see [`ChunkIndex`]).
        index: ChunkIndex,
        /// Whether partial edge chunks pass through the filter pipeline.
        partial_edge_filtering: PartialEdgeFiltering,
    },
    /// A virtual dataset whose data is mapped from other datasets. Only the
    /// classification is exposed. The source mappings are not decoded.
    Virtual,
}

/// The backing storage state of a [`Layout::Contiguous`] dataset.
///
/// Distinguishes in-file allocation, external file storage, and unallocated storage. External
/// storage is declared by an external data files message, defined in "The Data Storage - External
/// Data Files Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_external
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContiguousStorage {
    /// Stored inside this HDF5 file at the given [`PhysicalAddress`].
    Allocated(PhysicalAddress),
    /// Stored in external files declared by an external data files message.
    External,
    /// Not allocated in the file. Reading an unallocated committed dataset returns its fill value.
    Unallocated,
}

/// The kind of index a chunked dataset uses to locate its chunks.
///
/// An enumeration naming HDF5 chunk-index types (`H5D_CHUNK_IDX_*`). The index kind is fixed
/// at dataset creation by the shape and its extensibility, and it indicates
/// whether the index structure supports in-place growth: see
/// [`supports_inplace_append`](ChunkIndex::supports_inplace_append).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChunkIndex {
    /// A version-1 B-tree indexes the chunks, the classic layout used for any
    /// rank and any number of unlimited dimensions in older files.
    BTreeV1,
    /// A single chunk holds the entire dataset. There is no separate index
    /// structure.
    SingleChunk,
    /// Chunk addresses are computed arithmetically from each chunk's position
    /// (a fixed dataspace with every chunk allocated). There is no separate
    /// index structure.
    Implicit,
    /// A fixed array indexes a fixed number of chunks for a dataset with
    /// finite maximum dimensions and more than one chunk.
    FixedArray,
    /// An extensible array indexes chunks along a single unlimited dimension.
    ExtensibleArray,
    /// A version-2 B-tree indexes the chunks for several unlimited dimensions. The reader
    /// enumerates and reads this index, but the editor does not create or mutate it.
    BTreeV2,
}

impl ChunkIndex {
    /// Returns `true` if this index kind supports in-place growth with
    /// `Dataset::append`.
    ///
    /// Returns `true` for [`SingleChunk`](ChunkIndex::SingleChunk),
    /// [`FixedArray`](ChunkIndex::FixedArray), and
    /// [`ExtensibleArray`](ChunkIndex::ExtensibleArray).
    ///
    /// This check reflects the index structure alone. An actual append also requires
    /// a rank-1 dataset, compatible datatypes, and a maximum first dimension that
    /// accommodates the new elements (see `Dataset::maxshape`).
    /// An extensible array requires an unlimited maximum. A single chunk or fixed
    /// array requires a finite maximum that accommodates the appended elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::ChunkIndex;
    ///
    /// assert!(ChunkIndex::SingleChunk.supports_inplace_append());
    /// assert!(ChunkIndex::FixedArray.supports_inplace_append());
    /// assert!(ChunkIndex::ExtensibleArray.supports_inplace_append());
    /// assert!(!ChunkIndex::BTreeV1.supports_inplace_append());
    /// assert!(!ChunkIndex::BTreeV2.supports_inplace_append());
    /// assert!(!ChunkIndex::Implicit.supports_inplace_append());
    /// ```
    #[must_use]
    pub const fn supports_inplace_append(self) -> bool {
        matches!(
            self,
            ChunkIndex::SingleChunk | ChunkIndex::FixedArray | ChunkIndex::ExtensibleArray
        )
    }
}

/// Crate-internal layout conversions for [`ChunkIndex`].
pub trait ChunkIndexExt: Sized {
    /// Converts a decoded [`ChunkIndexLayout`] into a [`ChunkIndex`].
    fn from_layout(index: ChunkIndexLayout) -> Self;
}

impl ChunkIndexExt for ChunkIndex {
    fn from_layout(index: ChunkIndexLayout) -> Self {
        match index {
            ChunkIndexLayout::BTreeV1 { .. } => ChunkIndex::BTreeV1,
            ChunkIndexLayout::SingleChunk { .. } => ChunkIndex::SingleChunk,
            ChunkIndexLayout::Implicit { .. } => ChunkIndex::Implicit,
            ChunkIndexLayout::FixedArray { .. } => ChunkIndex::FixedArray,
            ChunkIndexLayout::ExtensibleArray { .. } => ChunkIndex::ExtensibleArray,
            ChunkIndexLayout::BTreeV2 { .. } => ChunkIndex::BTreeV2,
        }
    }
}

/// The location and on-disk footprint of one stored chunk.
///
/// Obtain chunks from `Dataset::chunks`, which reads the chunk index and filter metadata without
/// reading chunk data. Coordinates for datasets up to rank 4 are stored inline without a separate
/// heap allocation. Each chunk retains the originating dataset's ordered pipeline.
/// [`Self::filters`] reports which filters were applied, skipped, or bypassed for an unfiltered
/// partial edge chunk. [`Self::filter_mask`] returns the recorded bits separately.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Chunk {
    offset: ChunkOffset,
    address: PhysicalAddress,
    storage_size: u64,
    filter_mask: PipelineFilterMask,
    pub(super) filters: Arc<[Filter]>,
    bypasses_pipeline: bool,
}

impl Chunk {
    /// Returns the logical coordinates of this chunk's first element within the dataset.
    ///
    /// Contains one coordinate per dataset dimension in row-major order, measured in elements.
    /// The origin chunk is all zeros.
    #[must_use]
    pub fn offset(&self) -> &[u64] {
        self.offset.as_slice()
    }

    /// Returns the absolute file address of this chunk's stored bytes.
    #[must_use]
    pub const fn address(&self) -> PhysicalAddress {
        self.address
    }

    /// Returns the number of bytes stored at [`address`](Self::address).
    ///
    /// Reports the filtered byte count for a filtered chunk, or the unfiltered chunk byte count
    /// otherwise.
    #[must_use]
    pub const fn storage_size(&self) -> u64 {
        self.storage_size
    }

    /// Returns the recorded skip bits for interoperability and inspection.
    ///
    /// Use [`Self::filters`] for filter dispositions. A zero mask may accompany an unfiltered chunk
    /// whose layout bypasses the pipeline.
    #[must_use]
    pub const fn filter_mask(&self) -> FilterMask {
        self.filter_mask.recorded_mask()
    }

    /// Returns filter dispositions bound to this chunk's originating pipeline.
    #[must_use]
    pub fn filters(&self) -> ChunkFilterView<'_> {
        ChunkFilterView {
            filters: &self.filters,
            mask: self.filter_mask,
            bypasses_pipeline: self.bypasses_pipeline,
        }
    }
}

/// Crate-internal construction for [`Chunk`].
pub trait ChunkExt: Sized {
    /// Builds a [`Chunk`] from its pipeline, location, stored size, and recorded filter mask.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFilterPipelineField`] if `filters` has more than 32 entries.
    fn new(
        filters: Arc<[Filter]>,
        offset: &[u64],
        address: PhysicalAddress,
        storage_size: u64,
        recorded_mask: u32,
        bypasses_pipeline: bool,
    ) -> Result<Self, FormatError>;
}

impl ChunkExt for Chunk {
    fn new(
        filters: Arc<[Filter]>,
        offset: &[u64],
        address: PhysicalAddress,
        storage_size: u64,
        recorded_mask: u32,
        bypasses_pipeline: bool,
    ) -> Result<Self, FormatError> {
        Ok(Self {
            filter_mask: PipelineFilterMask::from_raw_bits(recorded_mask, filters.len())?,
            filters,
            offset: ChunkOffset::from_slice(offset),
            address,
            storage_size,
            bypasses_pipeline,
        })
    }
}

/// The ordered filters and decoding dispositions of one stored chunk.
///
/// Obtain this view through [`Chunk::filters`]. The chunk retains its dataset's pipeline, so
/// the filter order is preserved after the dataset is dropped. Unfiltered partial edge chunks
/// report [`FilterDisposition::PipelineBypassed`] for every filter, independently of the recorded
/// mask.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkFilterView<'a> {
    filters: &'a [Filter],
    mask: PipelineFilterMask,
    bypasses_pipeline: bool,
}

impl<'a> ChunkFilterView<'a> {
    /// Iterates over the dataset's filters and their dispositions in application order.
    pub fn dispositions(
        self,
    ) -> impl DoubleEndedIterator<Item = (&'a Filter, FilterDisposition)> + ExactSizeIterator + 'a
    {
        self.filters
            .iter()
            .zip(self.mask.positions())
            .map(move |(filter, (_, skipped))| (filter, self.disposition(skipped)))
    }

    /// Returns the filter and disposition at `index`, or `None` outside the pipeline.
    ///
    /// The index is a position in application order, independent of the filter identifier.
    #[must_use]
    pub fn filter(self, index: usize) -> Option<(&'a Filter, FilterDisposition)> {
        self.filters
            .get(index)
            .zip(self.mask.is_skipped(index))
            .map(|(filter, skipped)| (filter, self.disposition(skipped)))
    }

    /// Returns recorded mask bits outside the dataset's pipeline.
    ///
    /// These bits are preserved for inspection and ignored during decoding.
    #[must_use]
    pub const fn uninterpreted_bits(self) -> u32 {
        self.mask.uninterpreted_bits()
    }

    /// Returns whether the chunk's layout requires decoding without any filters.
    #[must_use]
    pub const fn bypasses_pipeline(self) -> bool {
        self.bypasses_pipeline
    }

    fn disposition(self, skipped: bool) -> FilterDisposition {
        if self.bypasses_pipeline {
            FilterDisposition::PipelineBypassed
        } else if skipped {
            FilterDisposition::Skipped
        } else {
            FilterDisposition::Applied
        }
    }
}

#[allow(
    variant_size_differences,
    reason = "inline coordinates for ranks up to 4 avoid a heap allocation for the common case; \
              Box<[u64]> is smaller on 32-bit targets"
)]
#[derive(Clone, Debug)]
enum ChunkOffset {
    Inline {
        coords: [u64; INLINE_OFFSET_MAX],
        len: u8,
    },
    Heap(Box<[u64]>),
}

impl ChunkOffset {
    fn from_slice(offset: &[u64]) -> Self {
        if let Ok(len) = u8::try_from(offset.len())
            && offset.len() <= INLINE_OFFSET_MAX
        {
            let mut coords = [0; INLINE_OFFSET_MAX];
            coords[..offset.len()].copy_from_slice(offset);
            Self::Inline { coords, len }
        } else {
            Self::Heap(offset.into())
        }
    }

    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { coords, len } => &coords[..usize::from(*len)],
            Self::Heap(coords) => coords,
        }
    }
}

impl PartialEq for ChunkOffset {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for ChunkOffset {}

const INLINE_OFFSET_MAX: usize = 4;

/// How a filter participates in decoding one stored chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterDisposition {
    /// The chunk uses pipeline decoding and this filter's skip bit is clear.
    Applied,
    /// The chunk is an unfiltered partial edge chunk, so decoding bypasses the entire pipeline.
    PipelineBypassed,
    /// The chunk uses pipeline decoding and this filter's skip bit is set.
    Skipped,
}

// ---- Display ----
//
// A caller prints these to describe a dataset, so `Display` is the one-line
// form. `Debug` keeps the full record.

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compact { size } => write!(f, "compact ({size} bytes)"),
            Self::Contiguous {
                storage: ContiguousStorage::Allocated(address),
                size,
            } => write!(f, "contiguous ({size} bytes at 0x{:x})", address.get()),
            Self::Contiguous {
                storage: ContiguousStorage::Unallocated,
                size,
            } => write!(f, "contiguous ({size} bytes, unallocated)"),
            Self::Contiguous {
                storage: ContiguousStorage::External,
                size,
            } => write!(f, "contiguous ({size} bytes, external)"),
            Self::Chunked {
                chunk_shape,
                index,
                partial_edge_filtering: _,
            } => {
                write!(f, "chunked ({}, {index} index)", Dims(chunk_shape))
            }
            Self::Virtual => f.write_str("virtual"),
        }
    }
}

impl fmt::Display for ChunkIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::BTreeV1 => "B-tree v1",
            Self::SingleChunk => "single chunk",
            Self::Implicit => "implicit",
            Self::FixedArray => "fixed array",
            Self::ExtensibleArray => "extensible array",
            Self::BTreeV2 => "B-tree v2",
        })
    }
}
