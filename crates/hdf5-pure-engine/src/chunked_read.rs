//! Chunked dataset reads over stored-coordinate sources and caches.
//!
//! Chunk index lookup lives in `hdf5-pure-metadata`, and chunk decoding and output assembly
//! live in `hdf5-pure-data`. Payload reads use stored-coordinate views from the opened
//! image's effective address map, borrowing resident bytes through [`StoredBytes`] and reading
//! stored bytes through [`ReadAt`].

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;
#[cfg(doc)]
use hdf5_pure_data::__private::ChunkWindow;
use hdf5_pure_data::__private::ChunkedReadGeometry;
use hdf5_pure_data::__private::ChunkedRegionPlan;
use hdf5_pure_data::__private::DenseGridGeometry;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::IndexedChunk;
use hdf5_pure_data::__private::ParsedChunkIndex;
use hdf5_pure_data::__private::RawReadSpec;
use hdf5_pure_data::__private::ReadRegion;
use hdf5_pure_data::__private::SelectedAssembly;
use hdf5_pure_data::__private::WholeAssembly;
use hdf5_pure_data::__private::{self as read_execution};
use hdf5_pure_filter::__private::ChunkContext;
use hdf5_pure_filter::__private::FilterScratch;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::FilterPipeline;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_metadata::__private::chunk_index;
use hdf5_pure_metadata::__private::chunk_index::ChunkFiltering;
use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;

use crate::chunk_cache::{
    BatchLookup, CachePass, CachedBytes, ChunkCache, ChunkCoord, RegionReadStart, WholeReadStart,
};
use crate::chunk_span::ChunkSpanReader;
use crate::source::StoredBytes;

/// Reads and decodes a rank-1 `chunk` from `source`, truncating it to the elements within `extent`.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if `chunk` or `ctx` is not rank 1,
/// [`FormatError::ValueTooLargeForPlatform`] if the stored size of `chunk` exceeds [`usize::MAX`],
/// the error `source` returns for the read, and the errors of
/// [`read_execution::live_chunk_byte_len`] and [`read_execution::decode_live_chunk_elements`].
pub(crate) fn read_live_chunk_elements(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    scratch: &mut FilterScratch,
    flags: ChunkedLayoutFlags,
    pipeline: Option<&FilterPipeline>,
    ctx: ChunkContext<'_>,
    chunk: &ChunkInfo,
    extent: u64,
) -> Result<Vec<u8>, FormatError> {
    read_execution::live_chunk_byte_len(chunk, ctx, extent)?;
    let raw_chunk = source.read_bytes(chunk.address, chunk.chunk_size.to_usize()?)?;
    read_execution::decode_live_chunk_elements(
        scratch,
        Cow::Owned(raw_chunk),
        flags,
        pipeline,
        ctx,
        chunk,
        extent,
    )
}

/// Reads a whole chunked dataset through stored-coordinate reads, decoding chunks sequentially.
///
/// The output byte length must fit [`usize`] before the reader reads the chunk index.
/// Dataset dimensions are converted to host-sized indexes only for a nonempty output.
/// Returns an empty vector for a zero-element dataset without consulting the fill pattern.
/// For nonempty output, allocates without initialization if dense coverage is proven and uses
/// the fill pattern otherwise.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if the output byte length or a required
/// buffer index exceeds [`usize::MAX`], and errors from reading the datatype, fill value,
/// chunk geometry, index, or payloads. Returns [`FormatError::DataSizeMismatch`] if a present
/// chunk decodes to a byte length other than its full logical size, and
/// [`FormatError::OffsetOverflow`] if output size or placement arithmetic overflows.
pub(crate) fn read_chunked_data_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    let total_bytes = spec.byte_len()?;
    let Some(ChunkedPlan { geometry, chunks }) = ChunkedPlan::new(source, spec, widths)? else {
        return spec.unallocated_buffer();
    };
    if total_bytes == 0 {
        return Ok(Vec::new());
    }
    let index = ParsedChunkIndex::new(chunks, geometry.chunk_dims(), geometry.ds_dims())?;
    let assembly = WholeAssembly::new(&index, geometry.extent_geometry(), spec.fill())?;
    read_chunked_assembly(
        StreamingChunkSource::direct(source),
        None,
        spec,
        &geometry,
        ChunkAssembly::Whole(assembly),
    )
}

/// The geometry of a chunked dataset and the allocated chunks its chunk index lists.
struct ChunkedPlan<'a> {
    geometry: ChunkedReadGeometry<'a>,
    chunks: Vec<ChunkInfo>,
}

impl<'a> ChunkedPlan<'a> {
    /// Reads the chunk index of the chunked dataset `spec` describes, or returns `None` if the
    /// index address is undefined, as it is before the dataset's storage is allocated.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if `spec` describes another layout or its chunk
    /// rank differs from the dataspace rank, [`FormatError::ZeroSizedDatatype`] if the size of
    /// the datatype is 0, [`FormatError::ValueTooLargeForPlatform`] if the size of the datatype or
    /// decoded chunk byte count exceeds [`usize::MAX`], [`FormatError::InvalidChunkGeometry`] if
    /// a chunk exceeds the reader's single-chunk allocation limit, and the errors of a malformed
    /// chunk index.
    fn new(
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
        spec: &RawReadSpec<'a>,
        widths: FormatWidths,
    ) -> Result<Option<Self>, FormatError> {
        let Some(geometry) = ChunkedReadGeometry::parse_allocated(spec)? else {
            return Ok(None);
        };
        let chunks = chunk_index::collect_chunks_for_layout(
            source,
            geometry.index(),
            geometry.raw_chunk_dimensions(),
            spec.dataspace(),
            geometry.element_size().get().to_u64(),
            widths,
        )?;
        Ok(Some(Self { geometry, chunks }))
    }
}

/// Plans coalesced payload reads over `chunks`, excluding any chunk whose coordinate is in `cached`.
fn plan_chunk_spans_from_coords<'a>(
    cached: Option<&[ChunkCoord]>,
    chunks: impl Iterator<Item = IndexedChunk<'a>>,
) -> Option<ChunkSpanReader> {
    match cached {
        Some(cached) if !cached.is_empty() => ChunkSpanReader::new(
            chunks
                .filter(|chunk| !cached.iter().any(|held| held.as_slice() == chunk.coord))
                .map(|chunk| (chunk.info.address, chunk.info.chunk_size.get())),
        ),
        _ => ChunkSpanReader::new(
            chunks.map(|chunk| (chunk.info.address, chunk.info.chunk_size.get())),
        ),
    }
}

/// Reads intersecting chunks into the region's packed row-major result.
///
/// Uses [`ParsedChunkIndex::select`] to plan intersections at file width before conversion to
/// buffer indices. Decoded chunks are retained according to the cache configuration. When the
/// index cache is disabled and the dataset uses a version 1 B-tree chunk index, traverses only
/// the subtrees whose key ranges intersect the region's [`ChunkWindow`] and validates every
/// entry in each visited leaf. Otherwise loads and retains the full parsed index according to
/// the cache configuration.
///
/// Consults fill only for a nonempty selection whose complete coverage is unproven. For proven
/// coverage, initializes output from complete decoded chunks and returns it after every selected
/// contribution has been placed.
///
/// # Errors
///
/// Returns [`FormatError::ChunkedReadError`] if the storage is not chunked or the chunk rank
/// differs from the dataspace rank, and [`FormatError::InvalidChunkGeometry`] if a decoded chunk
/// exceeds the allocation limit or a visited version 1 leaf entry is malformed. Returns
/// [`FormatError::BTreeV1ChunkKeyOrder`] if a version 1 B-tree traversal encounters an internal
/// node with a child whose left key is greater than or equal to its right key. Returns
/// [`FormatError::ValueTooLargeForPlatform`] if a buffer index exceeds [`usize::MAX`], and
/// [`FormatError::OffsetOverflow`] if byte arithmetic overflows. Returns
/// [`FormatError::DataSizeMismatch`] if a present chunk decodes to a byte length other than its
/// full logical size, [`FormatError::UnreadableFillValue`] if fill is required and unreadable,
/// and errors from reading the chunk index, filters, or payloads.
pub(crate) fn read_chunked_region_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    region: &ReadRegion<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
    pass: CachePass,
) -> Result<Vec<u8>, FormatError> {
    let spec = region.spec();
    let geometry = match read_execution::plan_chunked_region(spec, region)? {
        ChunkedRegionPlan::Ready(bytes) => return Ok(bytes),
        ChunkedRegionPlan::Chunked(geometry) => geometry,
    };

    let dataspace = spec.dataspace();
    if !cache.index_cache_enabled()
        && let ChunkIndexLayout::BTreeV1 {
            address: Some(btree_address),
        } = geometry.index()
    {
        let window = read_execution::chunk_window_from_region(region, geometry.extent_geometry())?;
        let chunks = chunk_index::collect_btree_v1_chunks(
            source,
            btree_address,
            geometry.raw_chunk_dimensions(),
            dataspace,
            widths.offsets,
            Some(&window),
        )?;
        let parsed_index =
            ParsedChunkIndex::new(chunks, geometry.chunk_dims(), geometry.ds_dims())?;
        return read_selected_region(
            source,
            &parsed_index,
            region,
            &geometry,
            cache,
            pass,
            cache.data_cache_enabled(),
        );
    }

    let (parsed_index, has_cached_chunks) = match cache.begin_region_read(false) {
        RegionReadStart::WarmIndex {
            index,
            has_cached_chunks,
            ..
        } => (index, has_cached_chunks),
        RegionReadStart::ColdIndex {
            has_cached_chunks, ..
        } => {
            let loaded = collect_source_parsed_index(source, &geometry, dataspace, widths)?;
            cache.store_parsed_index_reporting_slots(loaded, has_cached_chunks)
        }
    };
    read_selected_region(
        source,
        &parsed_index,
        region,
        &geometry,
        cache,
        pass,
        has_cached_chunks,
    )
}

/// A chunked dataset reader with one parsed index shared across its row windows.
///
/// Loads the index on the first nonempty read of allocated storage and retains it until this
/// reader is dropped. The index remains in [`ChunkCache`] after this reader is dropped only
/// when index caching is enabled. The caller uses the same stored-coordinate source view for
/// every read.
pub(crate) struct ChunkRead<'spec, 'cache> {
    spec: &'spec RawReadSpec<'spec>,
    widths: FormatWidths,
    cache: &'cache ChunkCache,
    pass: Option<CachePass>,
    parsed_index: Option<Arc<ParsedChunkIndex>>,
}

impl<'spec, 'cache> ChunkRead<'spec, 'cache> {
    /// Creates a reader without loading the chunk index.
    pub(crate) fn new(
        spec: &'spec RawReadSpec<'spec>,
        widths: FormatWidths,
        cache: &'cache ChunkCache,
    ) -> Self {
        Self {
            spec,
            widths,
            cache,
            pass: None,
            parsed_index: None,
        }
    }

    /// Reads complete rows after clamping the request to the leading dimension.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if byte strides or arithmetic overflow,
    /// [`FormatError::ValueTooLargeForPlatform`] if the result or a buffer index exceeds
    /// [`usize::MAX`], [`FormatError::ChunkedReadError`] if the storage is not chunked or the
    /// chunk rank differs from the dataspace rank, [`FormatError::InvalidChunkGeometry`] if a
    /// decoded chunk exceeds the allocation limit, [`FormatError::DataSizeMismatch`] if a present
    /// chunk decodes to a byte length other than its full logical size,
    /// [`FormatError::UnreadableFillValue`] if fill is required and unreadable, and errors from
    /// selecting rows with [`ReadRegion::rows`] or reading the datatype, chunk index, filters, or
    /// payloads.
    pub(crate) fn read_rows(
        &mut self,
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
        start: u64,
        count: u64,
    ) -> Result<Vec<u8>, FormatError> {
        let region = ReadRegion::rows(self.spec, start, count)?;
        self.read_region(source, &region)
    }

    /// Reads a region using this reader's parsed chunk index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChunkedReadError`] if the storage is not chunked or the chunk rank
    /// differs from the dataspace rank, and [`FormatError::InvalidChunkGeometry`] if a decoded
    /// chunk exceeds the allocation limit. Returns [`FormatError::ValueTooLargeForPlatform`] if
    /// a buffer index exceeds [`usize::MAX`], and [`FormatError::OffsetOverflow`] if byte
    /// arithmetic overflows. Returns [`FormatError::DataSizeMismatch`] if a present chunk
    /// decodes to a byte length other than its full logical size,
    /// [`FormatError::UnreadableFillValue`] if fill is required and unreadable, and errors from
    /// reading the datatype, chunk index, filters, or payloads, or planning the selection.
    fn read_region(
        &mut self,
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
        region: &ReadRegion<'_>,
    ) -> Result<Vec<u8>, FormatError> {
        let Self {
            spec,
            widths,
            cache,
            pass,
            parsed_index,
        } = self;
        let spec = *spec;
        let widths = *widths;
        let cache = *cache;
        let geometry = match read_execution::plan_chunked_region(spec, region)? {
            ChunkedRegionPlan::Ready(bytes) => return Ok(bytes),
            ChunkedRegionPlan::Chunked(geometry) => geometry,
        };
        let (parsed_index, active_pass, maybe_has_cached) =
            if let (Some(parsed), Some(active_pass)) = (parsed_index.as_deref(), *pass) {
                (parsed, active_pass, cache.data_cache_enabled())
            } else {
                let need_pass = pass.is_none();
                let (loaded, acquired_pass, has_cached_chunks) =
                    match cache.begin_region_read(need_pass) {
                        RegionReadStart::WarmIndex {
                            index,
                            pass: new_pass,
                            has_cached_chunks,
                        } => (index, new_pass, has_cached_chunks),
                        RegionReadStart::ColdIndex {
                            pass: new_pass,
                            has_cached_chunks,
                        } => {
                            let loaded = collect_source_parsed_index(
                                source,
                                &geometry,
                                spec.dataspace(),
                                widths,
                            )?;
                            let (stored, has_cached) =
                                cache.store_parsed_index_reporting_slots(loaded, has_cached_chunks);
                            (stored, new_pass, has_cached)
                        }
                    };
                let active_pass =
                    *pass.get_or_insert_with(|| acquired_pass.unwrap_or(CachePass::LRU));
                (
                    &**parsed_index.insert(loaded),
                    active_pass,
                    has_cached_chunks,
                )
            };
        read_selected_region(
            source,
            parsed_index,
            region,
            &geometry,
            cache,
            active_pass,
            maybe_has_cached,
        )
    }
}

fn collect_source_parsed_index(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    geometry: &ChunkedReadGeometry<'_>,
    dataspace: &Dataspace,
    widths: FormatWidths,
) -> Result<ParsedChunkIndex, FormatError> {
    ParsedChunkIndex::new(
        chunk_index::collect_chunks_for_layout(
            source,
            geometry.index(),
            geometry.raw_chunk_dimensions(),
            dataspace,
            geometry.element_size().get().to_u64(),
            widths,
        )?,
        geometry.chunk_dims(),
        geometry.ds_dims(),
    )
}

fn read_selected_region(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    parsed_index: &ParsedChunkIndex,
    region: &ReadRegion<'_>,
    geometry: &ChunkedReadGeometry<'_>,
    cache: &ChunkCache,
    pass: CachePass,
    maybe_has_cached: bool,
) -> Result<Vec<u8>, FormatError> {
    let spec = region.spec();
    let selection = parsed_index.select(region)?;
    let mut assembly = SelectedAssembly::new(selection, geometry.chunk_bytes())?;
    let chunk_bytes = geometry.chunk_bytes();
    let selected_count = assembly.selection().chunks().len();
    let cached_coords = if maybe_has_cached
        && selected_count > 0
        && cache.data_cache_enabled()
        && chunk_bytes <= cache.max_bytes()
    {
        if selected_count <= cache.max_slots() {
            match cache.take_all_or_cached_coords(pass, chunk_bytes, || {
                assembly
                    .selection()
                    .chunks()
                    .map(|selected| selected.chunk.coord)
            }) {
                BatchLookup::Hit(chunks) => {
                    for chunk in chunks.as_slice() {
                        assembly.place_decoded(chunk.as_slice())?;
                    }
                    return assembly.finish();
                }
                BatchLookup::Miss { cached_coords } => cached_coords,
            }
        } else {
            cache.cached_coords_if_nonempty()
        }
    } else {
        None
    };

    let spans = plan_chunk_spans_from_coords(
        cached_coords.as_deref(),
        assembly.selection().chunks().map(|selected| selected.chunk),
    );
    read_chunked_assembly(
        StreamingChunkSource::with_spans(source, spans),
        Some(ChunkCachePass::new(cache, pass)),
        spec,
        geometry,
        ChunkAssembly::Selected(assembly),
    )
}

/// Reads a whole chunked dataset through a stored-coordinate view with chunk caching.
///
/// Dataset dimensions are converted to host-sized indexes only for a nonempty output.
/// Returns an empty vector for a zero-element dataset without consulting the fill pattern.
/// For nonempty output, allocates without initialization if dense coverage is proven and uses
/// the fill pattern otherwise.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if the output byte length or a required
/// buffer index exceeds [`usize::MAX`], and errors from reading the datatype, fill value,
/// chunk geometry, index, or payloads. Returns [`FormatError::DataSizeMismatch`] if a present
/// chunk decodes to a byte length other than its full logical size, and
/// [`FormatError::OffsetOverflow`] if output size or placement arithmetic overflows.
pub(crate) fn read_chunked_data_cached_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    let Some(geometry) = ChunkedReadGeometry::parse_allocated(spec)? else {
        return spec.unallocated_buffer();
    };
    let total_bytes = spec.byte_len()?;
    if total_bytes == 0 {
        return Ok(Vec::new());
    }

    let chunk_bytes = geometry.chunk_bytes();
    let can_batch = spec.fill().element().is_ok();
    let (parsed_index, pass, cached_coords) =
        match cache.begin_whole_read(chunk_bytes, can_batch, true) {
            WholeReadStart::Hit { index, chunks } => {
                return place_cached_whole(&index, &geometry, spec.fill(), chunks.as_slice());
            }
            WholeReadStart::WarmIndex {
                index,
                pass,
                cached_coords,
            } => (index, pass, cached_coords),
            WholeReadStart::ColdIndex {
                pass,
                has_cached_chunks,
            } => {
                let loaded =
                    collect_source_parsed_index(source, &geometry, spec.dataspace(), widths)?;
                let (index, coords) =
                    cache.store_parsed_index_with_coords(loaded, has_cached_chunks, chunk_bytes);
                (index, pass, coords)
            }
        };

    let assembly = WholeAssembly::new(&parsed_index, geometry.extent_geometry(), spec.fill())?;
    let spans = plan_chunk_spans_from_coords(cached_coords.as_deref(), parsed_index.chunks());
    read_chunked_assembly(
        StreamingChunkSource::with_spans(source, spans),
        Some(ChunkCachePass::new(cache, pass)),
        spec,
        &geometry,
        ChunkAssembly::Whole(assembly),
    )
}

/// A chunked dataset's chunks mapped onto a dense logical grid: every grid slot
/// filled exactly once, ordered row-major (last dimension fastest) so the order
/// matches [`ChunkTraversal`](hdf5_pure_data::__private::ChunkTraversal) and the
/// verbatim layout planner.
pub(crate) struct DenseChunkGrid {
    /// One [`ChunkInfo`] per grid slot, in row-major grid order.
    pub grid_order: Vec<ChunkInfo>,
}

/// Maps `infos` onto the logical chunk grid of `dims` and `chunk_dims` in row-major order.
///
/// `dims` is the dataspace shape and `chunk_dims` holds the spatial chunk dimensions. Returns
/// `None` if the grid is not dense: when `chunk_dims` or an entry's offsets have fewer dimensions
/// than `dims`, a chunk dimension is zero, an offset is misaligned or out of range, a slot is
/// missing or duplicated, or the slot count or linear index overflows [`u64`] or [`usize`].
/// Inspects only the chunk metadata in `infos`.
pub(crate) fn plan_dense_grid(
    infos: Vec<ChunkInfo>,
    dims: &[u64],
    chunk_dims: &[u64],
) -> Option<DenseChunkGrid> {
    let grid = DenseGridGeometry::parse(chunk_dims, dims)?;
    let total_us = grid.slot_count_usize()?;
    if infos.len() != total_us {
        return None;
    }

    let mut slots: Vec<Option<ChunkInfo>> = (0..total_us).map(|_| None).collect();
    for info in infos {
        let idx = grid.aligned_slot(&info.offsets)?;
        let slot = slots.get_mut(idx)?;
        if slot.is_some() {
            return None;
        }
        *slot = Some(info);
    }

    let mut grid_order = Vec::with_capacity(total_us);
    for slot in slots {
        grid_order.push(slot?);
    }
    Some(DenseChunkGrid { grid_order })
}

/// Reads a whole chunked dataset from a resident file buffer without caching.
///
/// Returns an empty vector for a zero-element dataset without consulting the fill pattern, and
/// fills unallocated chunked storage with the dataset's fill pattern.
///
/// # Errors
///
/// Returns the errors of [`read_chunked_data_cached`].
pub(crate) fn read_chunked_data(
    frame: StoredBytes<'_>,
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    let Some(geometry) = ChunkedReadGeometry::parse_allocated(spec)? else {
        return spec.unallocated_buffer();
    };
    let total_bytes = spec.byte_len()?;
    if total_bytes == 0 {
        return Ok(Vec::new());
    }

    let parsed_index = collect_resident_parsed_index(frame, &geometry, spec.dataspace(), widths)?;
    let assembly = WholeAssembly::new(&parsed_index, geometry.extent_geometry(), spec.fill())?;
    read_chunked_assembly(
        ResidentChunkSource(frame),
        None,
        spec,
        &geometry,
        ChunkAssembly::Whole(assembly),
    )
}

/// Reads a whole chunked dataset from a file buffer with index and decoded-chunk caching.
///
/// Dataset dimensions are converted to host-sized indexes only for a nonempty output.
/// Returns an empty vector for a zero-element dataset without consulting the fill pattern.
/// For nonempty output, allocates without initialization if dense coverage is proven and uses
/// the fill pattern otherwise.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForPlatform`] if the output byte length or a required
/// buffer index exceeds [`usize::MAX`], and errors from reading the datatype, fill value,
/// chunk geometry, index, or payloads. Returns [`FormatError::DataSizeMismatch`] if a present
/// chunk decodes to a byte length other than its full logical size, and
/// [`FormatError::OffsetOverflow`] if output size or placement arithmetic overflows.
pub(crate) fn read_chunked_data_cached(
    file_data: StoredBytes<'_>,
    spec: &RawReadSpec<'_>,
    widths: FormatWidths,
    cache: &ChunkCache,
) -> Result<Vec<u8>, FormatError> {
    let Some(geometry) = ChunkedReadGeometry::parse_allocated(spec)? else {
        return spec.unallocated_buffer();
    };
    let total_bytes = spec.byte_len()?;
    if total_bytes == 0 {
        return Ok(Vec::new());
    }

    let chunk_bytes = geometry.chunk_bytes();
    let can_batch = spec.fill().element().is_ok();
    let (parsed_index, pass) = match cache.begin_whole_read(chunk_bytes, can_batch, false) {
        WholeReadStart::Hit { index, chunks } => {
            return place_cached_whole(&index, &geometry, spec.fill(), chunks.as_slice());
        }
        WholeReadStart::WarmIndex { index, pass, .. } => (index, pass),
        WholeReadStart::ColdIndex { pass, .. } => {
            let loaded =
                collect_resident_parsed_index(file_data, &geometry, spec.dataspace(), widths)?;
            (cache.store_parsed_index(loaded), pass)
        }
    };

    let assembly = WholeAssembly::new(&parsed_index, geometry.extent_geometry(), spec.fill())?;
    read_chunked_assembly(
        ResidentChunkSource(file_data),
        Some(ChunkCachePass::new(cache, pass)),
        spec,
        &geometry,
        ChunkAssembly::Whole(assembly),
    )
}

pub(crate) fn read_chunked_data_from_cache(
    spec: &RawReadSpec<'_>,
    cache: &ChunkCache,
) -> Result<Option<Vec<u8>>, FormatError> {
    let Some(geometry) = ChunkedReadGeometry::parse_allocated(spec)? else {
        return Ok(None);
    };
    if spec.byte_len()? == 0 || spec.fill().element().is_err() {
        return Ok(None);
    }
    let Some((index, chunks)) = cache.take_whole_read_hit(geometry.chunk_bytes()) else {
        return Ok(None);
    };
    place_cached_whole(&index, &geometry, spec.fill(), chunks.as_slice()).map(Some)
}

fn place_cached_whole(
    index: &ParsedChunkIndex,
    geometry: &ChunkedReadGeometry<'_>,
    fill: FillPattern<'_>,
    chunks: &[CachedBytes],
) -> Result<Vec<u8>, FormatError> {
    let mut assembly = WholeAssembly::new(index, geometry.extent_geometry(), fill)?;
    for chunk in chunks {
        assembly.place_decoded(chunk.as_slice())?;
    }
    assembly.finish()
}

fn collect_resident_parsed_index(
    frame: StoredBytes<'_>,
    geometry: &ChunkedReadGeometry<'_>,
    dataspace: &Dataspace,
    widths: FormatWidths,
) -> Result<ParsedChunkIndex, FormatError> {
    ParsedChunkIndex::new(
        chunk_index::collect_resident_chunks_for_layout(
            frame,
            geometry.index(),
            geometry.raw_chunk_dimensions(),
            dataspace,
            geometry.element_size().get().to_u64(),
            widths,
        )?,
        geometry.chunk_dims(),
        geometry.ds_dims(),
    )
}

/// Completes `assembly` by placing cached chunks, reading and decoding misses from `source`, and
/// admitting decoded chunks to `cache` when present.
///
/// Reuses one [`FilterScratch`] across every chunk in the read.
///
/// # Errors
///
/// Returns errors from reading chunk payloads, decoding filters, placing decoded bytes, or
/// finalizing `assembly`.
fn read_chunked_assembly(
    mut source: impl ChunkPayloadSource,
    cache: Option<ChunkCachePass<'_>>,
    spec: &RawReadSpec<'_>,
    geometry: &ChunkedReadGeometry<'_>,
    mut assembly: ChunkAssembly<'_, '_>,
) -> Result<Vec<u8>, FormatError> {
    let pipeline = spec.pipeline();
    let ctx = geometry.chunk_context(spec);
    let chunk_bytes = geometry.chunk_bytes();
    let mut scratch = FilterScratch::new();
    match cache {
        Some(cache_pass) if !cache_pass.cache.data_cache_enabled() => {
            let mut deferred = DeferredCacheCounters::new(cache_pass.cache);
            while let Some(IndexedChunk { info, .. }) = assembly.next_chunk() {
                deferred.misses += 1;
                let stored = source.read_chunk(info)?;
                assembly.decode_and_place(
                    &mut scratch,
                    stored,
                    pipeline,
                    ctx,
                    geometry.filtering(info),
                )?;
            }
            assembly.finish()
        }
        Some(cache_pass) if chunk_bytes > cache_pass.cache.max_bytes() => {
            let mut deferred = DeferredCacheCounters::new(cache_pass.cache);
            while let Some(IndexedChunk { info, .. }) = assembly.next_chunk() {
                let stored = source.read_chunk(info)?;
                assembly.decode_and_place(
                    &mut scratch,
                    stored,
                    pipeline,
                    ctx,
                    geometry.filtering(info),
                )?;
                deferred.oversize_chunks += 1;
            }
            assembly.finish()
        }
        Some(cache_pass) => {
            while let Some(IndexedChunk { info, coord }) = assembly.next_chunk() {
                if let Some(cached) = cache_pass.get_decompressed(coord, chunk_bytes) {
                    assembly.place_decoded(cached.as_slice())?;
                    continue;
                }
                let stored = source.read_chunk(info)?;
                let decoded = assembly.decode_and_place(
                    &mut scratch,
                    stored,
                    pipeline,
                    ctx,
                    geometry.filtering(info),
                )?;
                cache_pass.admit(coord, decoded);
            }
            assembly.finish()
        }
        None => {
            while let Some(IndexedChunk { info, .. }) = assembly.next_chunk() {
                let stored = source.read_chunk(info)?;
                assembly.decode_and_place(
                    &mut scratch,
                    stored,
                    pipeline,
                    ctx,
                    geometry.filtering(info),
                )?;
            }
            assembly.finish()
        }
    }
}

/// Accumulates miss and oversize counts during an uncached read and flushes them on drop.
struct DeferredCacheCounters<'a> {
    cache: &'a ChunkCache,
    misses: u64,
    oversize_chunks: u64,
}

impl<'a> DeferredCacheCounters<'a> {
    const fn new(cache: &'a ChunkCache) -> Self {
        Self {
            cache,
            misses: 0,
            oversize_chunks: 0,
        }
    }
}

impl Drop for DeferredCacheCounters<'_> {
    fn drop(&mut self) {
        if self.misses > 0 || self.oversize_chunks > 0 {
            self.cache
                .record_uncached_stats(self.misses, self.oversize_chunks);
        }
    }
}

/// Output assembly for either a whole chunked dataset or a selected region.
enum ChunkAssembly<'a, 'spec> {
    Selected(SelectedAssembly<'a, 'spec>),
    Whole(WholeAssembly<'a>),
}

impl<'a> ChunkAssembly<'a, '_> {
    fn place_decoded(&mut self, bytes: &[u8]) -> Result<(), FormatError> {
        match self {
            Self::Selected(assembly) => assembly.place_decoded(bytes),
            Self::Whole(assembly) => assembly.place_decoded(bytes),
        }
    }

    fn decode_and_place<'b>(
        &mut self,
        scratch: &mut FilterScratch,
        stored: Cow<'b, [u8]>,
        pipeline: Option<&FilterPipeline>,
        ctx: ChunkContext<'_>,
        filtering: ChunkFiltering,
    ) -> Result<Cow<'b, [u8]>, FormatError> {
        match self {
            Self::Selected(assembly) => {
                assembly.decode_and_place(scratch, stored, pipeline, ctx, filtering)
            }
            Self::Whole(assembly) => {
                assembly.decode_and_place(scratch, stored, pipeline, ctx, filtering)
            }
        }
    }

    fn finish(self) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::Selected(assembly) => assembly.finish(),
            Self::Whole(assembly) => assembly.finish(),
        }
    }

    fn next_chunk(&self) -> Option<IndexedChunk<'a>> {
        match self {
            Self::Selected(assembly) => assembly.next_chunk(),
            Self::Whole(assembly) => assembly.next_chunk(),
        }
    }
}

/// Source of raw stored chunk payloads for [`read_chunked_assembly`].
trait ChunkPayloadSource {
    /// Reads the stored bytes of `chunk`, borrowing from a resident or span buffer when available.
    ///
    /// # Errors
    ///
    /// Returns errors from resolving the stored byte range of `chunk` or reading its bytes from
    /// the source.
    fn read_chunk<'a>(&'a mut self, chunk: &ChunkInfo) -> Result<Cow<'a, [u8]>, FormatError>;
}

/// Borrows stored chunk payloads directly from a resident [`StoredBytes`] buffer.
struct ResidentChunkSource<'a>(StoredBytes<'a>);

impl ChunkPayloadSource for ResidentChunkSource<'_> {
    fn read_chunk<'a>(&'a mut self, chunk: &ChunkInfo) -> Result<Cow<'a, [u8]>, FormatError> {
        Ok(Cow::Borrowed(self.0.borrow_range(chunk.stored_range()?)?))
    }
}

/// Reads stored chunk payloads from a [`ReadAt`] source, optionally coalesced through a
/// [`ChunkSpanReader`].
struct StreamingChunkSource<'a, S: ReadAt<RelativeAddress> + ?Sized> {
    source: &'a S,
    spans: Option<ChunkSpanReader>,
}

impl<'a, S: ReadAt<RelativeAddress> + ?Sized> StreamingChunkSource<'a, S> {
    fn direct(source: &'a S) -> Self {
        Self {
            source,
            spans: None,
        }
    }

    fn with_spans(source: &'a S, spans: Option<ChunkSpanReader>) -> Self {
        Self { source, spans }
    }
}

impl<S: ReadAt<RelativeAddress> + ?Sized> ChunkPayloadSource for StreamingChunkSource<'_, S> {
    fn read_chunk<'a>(&'a mut self, chunk: &ChunkInfo) -> Result<Cow<'a, [u8]>, FormatError> {
        let len = chunk.chunk_size.to_usize()?;
        Ok(match self.spans.as_mut() {
            Some(spans) => Cow::Borrowed(spans.chunk_bytes(self.source, chunk.address, len)?),
            None => Cow::Owned(self.source.read_bytes(chunk.address, len)?),
        })
    }
}

/// A [`ChunkCache`] paired with one [`CachePass`] for decompressed-chunk lookup and admission.
#[derive(Clone, Copy)]
struct ChunkCachePass<'a> {
    cache: &'a ChunkCache,
    pass: CachePass,
}

impl<'a> ChunkCachePass<'a> {
    fn new(cache: &'a ChunkCache, pass: CachePass) -> Self {
        Self { cache, pass }
    }

    fn get_decompressed(self, coord: &[u64], chunk_bytes: usize) -> Option<CachedBytes> {
        self.cache.get_decompressed(self.pass, coord, chunk_bytes)
    }

    /// Admits `decoded` to the cache for `coord`.
    ///
    /// Moves owned buffers into the cache and copies borrowed slices only when the cache retains
    /// the entry.
    fn admit(self, coord: &[u64], decoded: Cow<'_, [u8]>) {
        match decoded {
            Cow::Owned(bytes) => self.cache.put_decompressed(self.pass, coord, bytes),
            Cow::Borrowed(bytes) => self.cache.put_decompressed_slice(self.pass, coord, bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::collections::BTreeSet;
    use alloc::vec;
    use core::cell::RefCell;
    use core::num::NonZeroU32;
    use core::num::NonZeroU64;
    use core::num::NonZeroUsize;
    use core::ops::Range;
    #[cfg(feature = "std")]
    use std::io::Cursor;

    #[cfg(feature = "std")]
    use hdf5_pure_core::__private::FileRange;
    #[cfg(feature = "std")]
    use hdf5_pure_core::__private::MetadataBytesExt as _;
    #[cfg(feature = "std")]
    use hdf5_pure_core::__private::MetadataFrame;
    use hdf5_pure_core::AddressRange;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::Datatype;
    use hdf5_pure_core::DatatypeByteOrder;
    use hdf5_pure_core::FillTime;
    use hdf5_pure_core::FilterId;
    use hdf5_pure_core::FixedPointType;
    use hdf5_pure_core::FloatingPointLayout;
    use hdf5_pure_core::FloatingPointType;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::MaxExtent;
    #[cfg(feature = "std")]
    use hdf5_pure_core::MetadataBytes;
    use hdf5_pure_core::OffsetWidth;
    #[cfg(feature = "std")]
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_data::__private::LogicalChunkSize;
    use hdf5_pure_filter::__private::FILTER_SHUFFLE;
    use hdf5_pure_format::__private::BTreeV1ChunkNodeBytes;
    use hdf5_pure_format::__private::BTreeV2ChunkRecordContext;
    use hdf5_pure_format::__private::ChunkRecord;
    use hdf5_pure_format::__private::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
    use hdf5_pure_format::__private::DataLayout;
    use hdf5_pure_format::__private::DecodeFrame as _;
    use hdf5_pure_format::__private::ExtensibleArrayCreationParameters;
    use hdf5_pure_format::__private::FilterDescription;
    use hdf5_pure_format::__private::FilteredSingleChunk;
    use hdf5_pure_format::__private::LayoutVersion;
    use hdf5_pure_metadata::__private::AddressMap;
    #[cfg(feature = "std")]
    use hdf5_pure_metadata::__private::ImageBounds;
    use hdf5_pure_metadata::__private::ImageFormat;
    use hdf5_pure_metadata::__private::chunk_grid::{ChunkGrid, GridOrder};
    use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
    use rstest::rstest;
    use test_util::btree::v1 as btree_v1;
    use test_util::btree::v1::{TraversalShape, TraversalTree};
    use test_util::btree::v2 as btree_v2;
    use test_util::bytes as test_bytes;
    use test_util::widths::Widths;

    use super::*;
    use crate::chunked_write::ChunkArrayKind;
    use crate::placed_source::PlacedSource;
    use crate::source;
    use crate::source::BytesSource;
    use crate::source::PhysicalBytes;
    #[cfg(feature = "std")]
    use crate::source::ReadSeekSource;
    use crate::source::Source;
    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    use crate::source::SourceReader;
    #[cfg(feature = "std")]
    use crate::source::{MetadataCacheConfig, MetadataCachingSource};

    const FORMAT_WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };

    fn read_chunked_rows_from_source(
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
        spec: &RawReadSpec<'_>,
        widths: FormatWidths,
        cache: &ChunkCache,
        pass: CachePass,
        row_start: u64,
        num_rows: u64,
    ) -> Result<Option<Vec<u8>>, FormatError> {
        if spec.dataspace().dimensions().is_empty() {
            return Ok(None);
        }
        let region = ReadRegion::rows(spec, row_start, num_rows)?;
        read_chunked_region_from_source(source, &region, widths, cache, pass).map(Some)
    }

    fn non_zero_usize(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).expect("test non-zero value")
    }

    fn basic_chunk_context<'a>(chunk_dims: &'a [u64], element_size: u32) -> ChunkContext<'a> {
        ChunkContext {
            chunk_dims,
            element_size: NonZeroU32::new(element_size).expect("test element size is non-zero"),
            element_type: None,
            scale_offset_type: None,
        }
    }

    fn compress_chunk(
        data: &[u8],
        pipeline: &FilterPipeline,
        ctx: ChunkContext<'_>,
    ) -> Result<Vec<u8>, FormatError> {
        hdf5_pure_data::__private::compress_chunk_with(
            &mut FilterScratch::new(),
            data,
            pipeline,
            ctx,
        )
    }

    #[rstest]
    #[case::identity(false, ChunkFiltering::Filtered { filter_mask: 0 })]
    #[case::unfiltered_partial_edge(true, ChunkFiltering::Unfiltered)]
    #[case::skipped(true, ChunkFiltering::Filtered { filter_mask: FIRST_FILTER_MASK })]
    #[case::filtered(true, ChunkFiltering::Filtered { filter_mask: 0 })]
    fn short_and_oversized_chunks_return_size_mismatches(
        #[case] pipeline: bool,
        #[case] filtering: ChunkFiltering,
        #[values(4, 12)] stored_len: usize,
    ) {
        let pipeline = pipeline.then(shuffle_pipeline);
        let stored = vec![7; stored_len];
        assert_eq!(
            read_execution::decode_chunk(
                &mut FilterScratch::new(),
                Cow::Borrowed(&stored),
                pipeline.as_ref(),
                basic_chunk_context(&[2], 4),
                filtering,
            )
            .unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 8,
                actual: stored_len
            }
        );
    }

    #[rstest]
    #[case::no_pipeline(false)]
    #[case::raw_with_pipeline(true)]
    fn complete_identity_chunks_remain_borrowed(#[case] pipeline: bool) {
        let pipeline = pipeline.then(shuffle_pipeline);
        let stored = [7; 8];
        let decoded = read_execution::decode_chunk(
            &mut FilterScratch::new(),
            Cow::Borrowed(&stored),
            pipeline.as_ref(),
            basic_chunk_context(&[2], 4),
            ChunkFiltering::Unfiltered,
        )
        .unwrap();
        let Cow::Borrowed(bytes) = decoded else {
            panic!("expected borrowed chunk bytes, got {decoded:?}");
        };
        assert_eq!(bytes, stored);
        assert_eq!(bytes.as_ptr(), stored.as_ptr());
    }

    #[rstest]
    fn malformed_chunks_fail_uncached_reads_and_visitors(
        #[values(4, 12)] stored_len: usize,
        #[values(false, true)] unfiltered_partial_edge: bool,
    ) {
        let bytes = vec![7; stored_len];
        let flags = hdf5_pure_format::__private::SINGLE_INDEX_WITH_FILTER
            | if unfiltered_partial_edge {
                DONT_FILTER_PARTIAL_BOUND_CHUNKS
            } else {
                0
            };
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::new(flags),
            chunk_dimensions: vec![2, 4],
            index: ChunkIndexLayout::SingleChunk {
                filtered: Some(FilteredSingleChunk {
                    filtered_size: u64::try_from(stored_len).unwrap(),
                    filter_mask: 0,
                }),
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace =
            Dataspace::simple(vec![if unfiltered_partial_edge { 1 } else { 2 }], None).unwrap();
        let datatype = Datatype::i32();
        let pipeline = shuffle_pipeline();
        let spec = RawReadSpec::parse(
            &layout,
            &dataspace,
            &datatype,
            Some(&pipeline),
            FillPattern::ZERO,
        )
        .unwrap();
        let source = BytesSource::new(&bytes);
        let expected = FormatError::DataSizeMismatch {
            expected: 8,
            actual: stored_len,
        };
        assert_eq!(
            read_chunked_data_from_source(&source::zero_base_source(&source), &spec, FORMAT_WIDTHS)
                .unwrap_err(),
            expected
        );
        let cache = ChunkCache::new();
        assert_eq!(
            read_chunked_data_cached_from_source(
                &source::zero_base_source(&source),
                &spec,
                FORMAT_WIDTHS,
                &cache
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(cache.stats().cached_chunks(), 0);
    }

    #[rstest]
    #[case::bytes(ReadMode::Bytes)]
    #[case::cached_bytes(ReadMode::CachedBytes)]
    #[cfg_attr(feature = "std", case::cached_seek_source(ReadMode::CachedSeekSource))]
    #[case::cached_source(ReadMode::CachedSource)]
    #[cfg_attr(feature = "std", case::seek_source(ReadMode::SeekSource))]
    #[case::source(ReadMode::Source)]
    fn whole_reads_consult_fill_only_for_uncovered_storage(
        #[case] reader: ReadMode,
        #[values(
            StorageFill::DenseZero,
            StorageFill::DenseNonzero,
            StorageFill::DenseUnknown,
            StorageFill::SparseNonzero,
            StorageFill::SparseUnknown
        )]
        fill: StorageFill,
        #[values(false, true)] filtered: bool,
    ) {
        let (sparse, unknown, fill_value): (bool, bool, i32) = match fill {
            StorageFill::DenseNonzero => (false, false, 7),
            StorageFill::DenseUnknown => (false, true, 0),
            StorageFill::DenseZero => (false, false, 0),
            StorageFill::SparseNonzero => (true, false, 7),
            StorageFill::SparseUnknown => (true, true, 0),
        };
        let mut file_data = vec![0; 0x2000];
        let mut chunks = Vec::new();
        for (i, offsets) in [[0, 0], [0, 3], [2, 0], [2, 3]].into_iter().enumerate() {
            if sparse && offsets == [0, 3] {
                continue;
            }
            let address = 0x1000 + i * 32;
            let bytes: Vec<_> = (0..2)
                .flat_map(|row| {
                    (0..3).flat_map(move |col| {
                        ((offsets[0] + row) * 5i32 + offsets[1] + col).to_le_bytes()
                    })
                })
                .collect();
            let mask = if i % 2 == 0 { 0 } else { FIRST_FILTER_MASK };
            let bytes = if filtered && mask == 0 {
                compress_chunk(&bytes, &shuffle_pipeline(), basic_chunk_context(&[2, 3], 4))
                    .unwrap()
            } else {
                bytes
            };
            file_data[address..address + bytes.len()].copy_from_slice(&bytes);
            chunks.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(24),
                filter_mask: mask,
                offsets: vec![offsets[0] as u64, offsets[1] as u64, 0],
                address: RelativeAddress::new(address as u64),
            });
        }
        let btree = build_chunk_btree_leaf(&chunks, 3, WIDTHS);
        file_data[0x100..0x100 + btree.len()].copy_from_slice(&btree);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 3, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0x100)),
            },
        };
        let dataspace = Dataspace::simple(vec![3, 5], None).unwrap();
        let datatype = Datatype::i32();
        let fill_bytes = fill_value.to_le_bytes();
        let fill = if unknown {
            FillPattern::UNKNOWN
        } else {
            FillPattern::new(FillTime::IfSet, Some(&fill_bytes), non_zero_usize(4))
        };
        let pipeline = filtered.then(shuffle_pipeline);
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, pipeline.as_ref(), fill).unwrap();
        let cache = ChunkCache::new();
        let read = || reader.read(&file_data, &spec, &cache);
        if sparse && unknown {
            assert_eq!(read().unwrap_err(), FormatError::UnreadableFillValue);
            assert_eq!(read().unwrap_err(), FormatError::UnreadableFillValue);
            return;
        }
        let expected: Vec<_> = (0..15i32)
            .flat_map(|value| {
                if sparse && value < 10 && value % 5 >= 3 {
                    fill_value.to_le_bytes()
                } else {
                    value.to_le_bytes()
                }
            })
            .collect();
        assert_eq!(read().unwrap(), expected);
        assert_eq!(read().unwrap(), expected);
        assert_eq!(
            cache.stats().hits(),
            if !reader.uses_cache() {
                0
            } else if sparse {
                3
            } else {
                4
            }
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::dense_subset(false, true, &[1, 1], &[2, 3], Some(&[6, 7, 8, 11, 12, 13][..]))]
    #[case::sparse_covered_subset(true, true, &[1, 1], &[1, 2], Some(&[6, 7][..]))]
    #[case::clipped_edge(true, true, &[2, 3], &[1, 2], Some(&[13, 14][..]))]
    #[case::sparse_unknown(true, true, &[1, 2], &[2, 3], None)]
    #[case::sparse_defined(true, false, &[1, 2], &[2, 3], Some(&[7, 17, 17, 12, 13, 14][..]))]
    #[case::empty(true, true, &[1, 1], &[0, 2], Some(&[][..]))]
    fn selected_reads_consult_fill_only_for_uncovered_storage(
        #[case] sparse: bool,
        #[case] unknown: bool,
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] expected: Option<&[i32]>,
        #[values(false, true)] streaming: bool,
        #[values(false, true)] filtered: bool,
        #[values(false, true)] cached: bool,
    ) {
        let mut file_data = vec![0; 0x2000];
        let mut chunks = Vec::new();
        for (i, offsets) in [[0, 0], [0, 3], [2, 0], [2, 3]].into_iter().enumerate() {
            if sparse && offsets == [0, 3] {
                continue;
            }
            let address = 0x1000 + i * 32;
            let bytes: Vec<_> = (0..2)
                .flat_map(|row| {
                    (0..3).flat_map(move |col| {
                        ((offsets[0] + row) * 5i32 + offsets[1] + col).to_le_bytes()
                    })
                })
                .collect();
            let mask = if i % 2 == 0 { 0 } else { FIRST_FILTER_MASK };
            let bytes = if filtered && mask == 0 {
                compress_chunk(&bytes, &shuffle_pipeline(), basic_chunk_context(&[2, 3], 4))
                    .unwrap()
            } else {
                bytes
            };
            file_data[address..address + bytes.len()].copy_from_slice(&bytes);
            chunks.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(24),
                filter_mask: mask,
                offsets: vec![offsets[0] as u64, offsets[1] as u64, 0],
                address: RelativeAddress::new(address as u64),
            });
        }
        let btree = build_chunk_btree_leaf(&chunks, 3, WIDTHS);
        file_data[0x100..0x100 + btree.len()].copy_from_slice(&btree);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 3, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0x100)),
            },
        };
        let dataspace = Dataspace::simple(vec![3, 5], None).unwrap();
        let datatype = Datatype::i32();
        let fill_bytes = 17i32.to_le_bytes();
        let fill = if unknown {
            FillPattern::UNKNOWN
        } else {
            FillPattern::new(FillTime::IfSet, Some(&fill_bytes), non_zero_usize(4))
        };
        let pipeline = filtered.then(shuffle_pipeline);
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, pipeline.as_ref(), fill).unwrap();
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        let source: Box<dyn Source + '_> = if streaming {
            Box::new(ReadSeekSource::new(Cursor::new(&file_data)).unwrap())
        } else {
            Box::new(BytesSource::new(&file_data))
        };
        let cache = ChunkCache::with_config(if cached {
            ChunkCacheConfig::new()
        } else {
            ChunkCacheConfig::disabled()
        });
        let read = || {
            read_chunked_region_from_source(
                &source::zero_base_source(source.as_ref()),
                &region,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
            )
        };
        let expected = expected
            .map(|values| {
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>()
            })
            .ok_or(FormatError::UnreadableFillValue);
        assert_eq!(read(), expected);
        assert_eq!(read(), expected);
        if !cached {
            assert!(!cache.stats().index_loaded());
        }
    }

    #[derive(Clone, Copy)]
    enum StorageFill {
        DenseNonzero,
        DenseUnknown,
        DenseZero,
        SparseNonzero,
        SparseUnknown,
    }

    #[derive(Clone, Copy)]
    enum ReadMode {
        Bytes,
        CachedBytes,
        #[cfg(feature = "std")]
        CachedSeekSource,
        CachedSource,
        #[cfg(feature = "std")]
        SeekSource,
        #[cfg(feature = "std")]
        SelectedSeekSource,
        SelectedSource,
        Source,
    }

    impl ReadMode {
        fn uses_cache(self) -> bool {
            match self {
                Self::Bytes | Self::Source => false,
                #[cfg(feature = "std")]
                Self::SeekSource => false,
                Self::CachedBytes | Self::CachedSource | Self::SelectedSource => true,
                #[cfg(feature = "std")]
                Self::CachedSeekSource | Self::SelectedSeekSource => true,
            }
        }

        fn read(
            self,
            bytes: &[u8],
            spec: &RawReadSpec<'_>,
            cache: &ChunkCache,
        ) -> Result<Vec<u8>, FormatError> {
            match self {
                Self::Bytes => {
                    read_chunked_data(source::zero_base_bytes(bytes), spec, FORMAT_WIDTHS)
                }
                Self::CachedBytes => read_chunked_data_cached(
                    source::zero_base_bytes(bytes),
                    spec,
                    FORMAT_WIDTHS,
                    cache,
                ),
                #[cfg(feature = "std")]
                Self::CachedSeekSource => read_chunked_data_cached_from_source(
                    &source::zero_base_source(&ReadSeekSource::new(Cursor::new(bytes)).unwrap()),
                    spec,
                    FORMAT_WIDTHS,
                    cache,
                ),
                Self::CachedSource => read_chunked_data_cached_from_source(
                    &source::zero_base_source(&BytesSource::new(bytes)),
                    spec,
                    FORMAT_WIDTHS,
                    cache,
                ),
                #[cfg(feature = "std")]
                Self::SeekSource => read_chunked_data_from_source(
                    &source::zero_base_source(&ReadSeekSource::new(Cursor::new(bytes)).unwrap()),
                    spec,
                    FORMAT_WIDTHS,
                ),
                #[cfg(feature = "std")]
                Self::SelectedSeekSource => {
                    let region = ReadRegion::rows(spec, 1, 2)?;
                    read_chunked_region_from_source(
                        &source::zero_base_source(
                            &ReadSeekSource::new(Cursor::new(bytes)).unwrap(),
                        ),
                        &region,
                        FORMAT_WIDTHS,
                        cache,
                        CachePass::LRU,
                    )
                }
                Self::SelectedSource => {
                    let region = ReadRegion::rows(spec, 1, 2)?;
                    read_chunked_region_from_source(
                        &source::zero_base_source(&BytesSource::new(bytes)),
                        &region,
                        FORMAT_WIDTHS,
                        cache,
                        CachePass::LRU,
                    )
                }
                Self::Source => read_chunked_data_from_source(
                    &source::zero_base_source(&BytesSource::new(bytes)),
                    spec,
                    FORMAT_WIDTHS,
                ),
            }
        }
    }

    #[rstest]
    #[case::bytes(ReadMode::Bytes)]
    #[case::cached_bytes(ReadMode::CachedBytes)]
    #[cfg_attr(feature = "std", case::cached_seek_source(ReadMode::CachedSeekSource))]
    #[case::cached_source(ReadMode::CachedSource)]
    #[cfg_attr(feature = "std", case::seek_source(ReadMode::SeekSource))]
    #[cfg_attr(
        feature = "std",
        case::selected_seek_source(ReadMode::SelectedSeekSource)
    )]
    #[case::selected_source(ReadMode::SelectedSource)]
    #[case::source(ReadMode::Source)]
    fn chunked_reads_reject_malformed_later_chunks(
        #[case] reader: ReadMode,
        #[values(4, 12)] length: usize,
        #[values(false, true)] cached: bool,
    ) {
        let chunks = [
            ChunkInfo {
                offsets: vec![0, 0],
                address: RelativeAddress::new(512),
                chunk_size: StoredChunkSize::btree_v1(8),
                filter_mask: 0,
            },
            ChunkInfo {
                offsets: vec![2, 0],
                address: RelativeAddress::new(520),
                chunk_size: StoredChunkSize::btree_v1(u32::try_from(length).unwrap()),
                filter_mask: 0,
            },
        ];
        let mut bytes = build_chunk_btree_leaf(&chunks, 2, WIDTHS);
        bytes.resize(520 + length, 1);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = Datatype::i32();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let cache = ChunkCache::new();
        if cached {
            cache.put_decompressed(CachePass::LRU, &[2], vec![1; length]);
        }
        assert_eq!(
            reader.read(&bytes, &spec, &cache).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 8,
                actual: length
            }
        );
    }

    #[rstest]
    #[case::bytes(ReadMode::Bytes)]
    #[case::cached_bytes(ReadMode::CachedBytes)]
    #[cfg_attr(feature = "std", case::cached_seek_source(ReadMode::CachedSeekSource))]
    #[case::cached_source(ReadMode::CachedSource)]
    #[cfg_attr(feature = "std", case::seek_source(ReadMode::SeekSource))]
    #[cfg_attr(
        feature = "std",
        case::selected_seek_source(ReadMode::SelectedSeekSource)
    )]
    #[case::selected_source(ReadMode::SelectedSource)]
    #[case::source(ReadMode::Source)]
    fn chunked_reads_abandon_io_and_decode_errors(
        #[case] reader: ReadMode,
        #[values(ReadFailure::Io, ReadFailure::Decoding)] failure: ReadFailure,
    ) {
        let (decoding, expected) = match failure {
            ReadFailure::Decoding => (
                true,
                FormatError::UnsupportedFilter {
                    id: FilterId::try_from(999).unwrap(),
                    name: None,
                },
            ),
            ReadFailure::Io => (
                false,
                FormatError::UnexpectedSourceEof {
                    expected: 528,
                    available: 524,
                },
            ),
        };
        let chunks = [
            ChunkInfo {
                offsets: vec![0, 0],
                address: RelativeAddress::new(512),
                chunk_size: StoredChunkSize::btree_v1(8),
                filter_mask: FIRST_FILTER_MASK,
            },
            ChunkInfo {
                offsets: vec![2, 0],
                address: RelativeAddress::new(520),
                chunk_size: StoredChunkSize::btree_v1(8),
                filter_mask: 0,
            },
        ];
        let mut bytes = build_chunk_btree_leaf(&chunks, 2, WIDTHS);
        bytes.resize(if decoding { 528 } else { 524 }, 1);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = Datatype::i32();
        let pipeline = decoding.then(|| {
            FilterPipeline::new(
                FILTER_PIPELINE_VERSION,
                vec![FilterDescription {
                    filter_id: 999,
                    name: None,
                    flags: 0,
                    client_data: vec![],
                }],
            )
            .unwrap()
        });
        let spec = RawReadSpec::parse(
            &layout,
            &dataspace,
            &datatype,
            pipeline.as_ref(),
            FillPattern::UNKNOWN,
        )
        .unwrap();
        assert_eq!(
            reader.read(&bytes, &spec, &ChunkCache::new()).unwrap_err(),
            expected
        );
    }

    #[derive(Clone, Copy)]
    enum ReadFailure {
        Decoding,
        Io,
    }

    fn assembly_index(chunk_dims: &[u64], ds_dims: &[u64]) -> ParsedChunkIndex {
        let grid = ChunkGrid::new(chunk_dims, ds_dims, None, GridOrder::RowMajor).unwrap();
        let chunks = grid
            .slots_in_extent()
            .unwrap()
            .enumerate()
            .map(|(slot, chunk)| ChunkInfo {
                offsets: chunk.offsets,
                chunk_size: StoredChunkSize::v4(chunk_dims.iter().product::<u64>() * 4),
                filter_mask: 0,
                address: RelativeAddress::new(0x1000 - u64::try_from(slot).unwrap() * 32),
            })
            .collect();
        ParsedChunkIndex::new(chunks, chunk_dims, ds_dims).unwrap()
    }

    #[rstest]
    fn selected_empty_reads_skip_fill_and_chunk_index(#[values(false, true)] allocated: bool) {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: allocated.then_some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4], None).unwrap();
        let datatype = Datatype::i32();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let region = ReadRegion::rows(&spec, 1, 0).unwrap();
        assert_eq!(
            read_chunked_region_from_source(
                &source::zero_base_source(&BytesSource::new(&[])),
                &region,
                FORMAT_WIDTHS,
                &ChunkCache::new(),
                CachePass::LRU
            )
            .unwrap(),
            Vec::<u8>::new()
        );
        let index = assembly_index(&[2], &[4]);
        assert_eq!(
            SelectedAssembly::new(index.select(&region).unwrap(), 8)
                .unwrap()
                .finish()
                .unwrap(),
            Vec::<u8>::new()
        );
    }

    fn shuffle_pipeline() -> FilterPipeline {
        FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: FILTER_SHUFFLE,
                name: None,
                flags: 0,
                client_data: vec![4],
            }],
        )
        .unwrap()
    }

    #[test]
    fn chunk_bytes_within_limit_are_accepted() {
        assert_eq!(
            LogicalChunkSize::bounded(&[128, 256], non_zero_usize(8)).unwrap(),
            262_144
        );
        assert_eq!(
            LogicalChunkSize::bounded(&[u64::from(u32::MAX)], non_zero_usize(1)).unwrap(),
            u32::MAX as usize
        );
        assert_eq!(
            LogicalChunkSize::full(&[u64::from(u32::MAX), 2], non_zero_usize(1))
                .unwrap()
                .get(),
            u64::from(u32::MAX) * 2
        );
    }

    #[rstest]
    #[case::large_string(&[10], non_zero_usize(0xAAAA_AAAA))]
    #[case::overflowing_product(&[u64::MAX, u64::MAX], non_zero_usize(usize::MAX))]
    fn chunk_bytes_over_limit_are_rejected(
        #[case] dims: &[u64],
        #[case] element_size: NonZeroUsize,
    ) {
        assert_eq!(
            LogicalChunkSize::bounded(dims, element_size).unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the reader's single-chunk allocation limit",
            )
        );
    }

    #[test]
    fn full_chunk_size_rejects_u64_overflow() {
        assert_eq!(
            LogicalChunkSize::full(&[u64::MAX, 2], non_zero_usize(1)).unwrap_err(),
            FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the addressable range",
            )
        );
    }

    #[test]
    fn a_hole_in_the_chunk_grid_reads_as_fill() {
        // The first and last of four chunk slots are allocated, leaving an interior hole.
        let elem = 8usize;
        let chunk_elems = 2usize;
        let mut file_data = vec![0u8; 0x10000];

        let present: [(u64, [f64; 2]); 2] = [(0, [1.0, 2.0]), (6, [7.0, 8.0])];
        let mut chunk_infos = Vec::new();
        let mut data_offset = 0x2000usize;
        for (start_elem, values) in present {
            for (i, v) in values.iter().enumerate() {
                let at = data_offset + i * elem;
                file_data[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            chunk_infos.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1((chunk_elems * elem) as u32),
                filter_mask: 0,
                offsets: vec![start_elem, 0],
                address: RelativeAddress::new(data_offset as u64),
            });
            data_offset += chunk_elems * elem;
        }

        let btree = build_chunk_btree_leaf(&chunk_infos, 2, WIDTHS);
        let btree_addr = 0x100usize;
        file_data[btree_addr..btree_addr + btree.len()].copy_from_slice(&btree);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_elems as u64, elem as u64],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(btree_addr as u64)),
            },
        };
        let dataspace = Dataspace::simple(vec![8], None).unwrap();

        let fill = 5.5f64;
        let fill_bytes = fill.to_le_bytes();
        let out = read_chunked_data_from_source(
            &source::zero_base_source(&BytesSource::new(&file_data)),
            &RawReadSpec::parse(
                &layout,
                &dataspace,
                &make_f64_type(),
                None,
                FillPattern::new(FillTime::IfSet, Some(&fill_bytes), non_zero_usize(8)),
            )
            .unwrap(),
            FORMAT_WIDTHS,
        )
        .unwrap();

        let decoded: Vec<f64> = out
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        assert_eq!(
            decoded,
            vec![1.0, 2.0, fill, fill, fill, fill, 7.0, 8.0],
            "the interior hole must read as the fill value"
        );
    }

    /// All three whole-dataset readers materialize an unallocated layout the
    /// same way, which is what [`RawReadSpec::unallocated_buffer`] promises them.
    ///
    /// Exercised directly, because the
    /// buffered entry point short-circuits `num_elements == 0` in
    /// `read_raw_data_full_from_source` before it dispatches on the layout at
    /// all. One of these three call sites is unreachable from there, and a
    /// test calling `Dataset::read_raw` directly would leave it untested while
    /// appearing to provide coverage.
    #[test]
    fn every_whole_dataset_reader_materializes_an_unallocated_dataset() {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 8],
            index: ChunkIndexLayout::FixedArray { address: None },
        };
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(8, DatatypeByteOrder::LittleEndian, true, 0, 64).unwrap(),
        );
        let simple = |dims: Vec<u64>| Dataspace::simple(dims, None).unwrap();
        let file_data: Vec<u8> = Vec::new();
        let seven = 7i64.to_le_bytes();

        // Every combination of "does it own elements" and "does it have a fill
        // value", through all three readers.
        for (dims, fill, expected) in [
            (vec![0u64], FillPattern::ZERO, Vec::new()),
            (
                vec![0],
                FillPattern::new(FillTime::IfSet, Some(&seven), non_zero_usize(8)),
                Vec::new(),
            ),
            (vec![3], FillPattern::ZERO, vec![0u8; 24]),
            (
                vec![3],
                FillPattern::new(FillTime::IfSet, Some(&seven), non_zero_usize(8)),
                seven.repeat(3),
            ),
        ] {
            let ds = simple(dims.clone());
            let spec = RawReadSpec::parse(&layout, &ds, &datatype, None, fill).unwrap();
            let from_source = read_chunked_data_from_source(
                &source::zero_base_source(&BytesSource::new(&file_data)),
                &spec,
                FORMAT_WIDTHS,
            )
            .unwrap();
            let cached_from_source = read_chunked_data_cached_from_source(
                &source::zero_base_source(&BytesSource::new(&file_data)),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new(),
            )
            .unwrap();
            let from_bytes =
                read_chunked_data(source::zero_base_bytes(&file_data), &spec, FORMAT_WIDTHS)
                    .unwrap();
            let cached = read_chunked_data_cached(
                source::zero_base_bytes(&file_data),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new(),
            )
            .unwrap();
            assert_eq!(from_source, expected, "dims {dims:?}");
            assert_eq!(cached_from_source, expected, "dims {dims:?}");
            assert_eq!(from_bytes, expected, "dims {dims:?}");
            assert_eq!(cached, expected, "dims {dims:?}");
        }
    }

    /// A type 1 leaf node indexing `chunks`, whose keys carry `ndims` offsets:
    /// the dataset's rank plus the trailing within-element offset.
    fn build_chunk_btree_leaf(chunks: &[ChunkInfo], ndims: usize, widths: Widths) -> Vec<u8> {
        let mut keys: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let StoredChunkSize::BTreeV1(chunk_size) = chunk.chunk_size else {
                    panic!("B-tree fixture chunk sizes must use the B-tree v1 width");
                };
                let mut offsets = chunk.offsets.clone();
                offsets.resize(ndims, 0);
                btree_v1::chunk_key(chunk_size, chunk.filter_mask, &offsets)
            })
            .collect();
        // The key past the last entry bounds the node, so its offsets are
        // the largest a dataset can hold.
        keys.push(btree_v1::chunk_key(0, 0, &vec![u64::MAX; ndims]));

        let children: Vec<u64> = chunks.iter().map(|chunk| chunk.address.get()).collect();
        btree_v1::node(btree_v1::NodeType::CHUNK, 0, &keys, &children, widths)
    }

    // --- ChunkInfo collection tests ---

    fn btree_v2_chunk_record(
        tree_type: u8,
        address: u64,
        scaled_offsets: &[u64],
        stored: Option<(u64, u32)>,
        fixed_chunk_size: u64,
        widths: Widths,
    ) -> Vec<u8> {
        let context = BTreeV2ChunkRecordContext::new(
            tree_type,
            OffsetWidth::try_from(u8::try_from(widths.offset).unwrap()).unwrap(),
            scaled_offsets.len(),
            NonZeroU64::new(fixed_chunk_size).unwrap(),
            LayoutVersion::Four,
        )
        .unwrap();
        let mut record = Vec::new();
        test_bytes::push_address(&mut record, Some(address), widths.offset);
        if let Some((stored_size, filter_mask)) = stored {
            let size_width = context.record_size() - widths.offset - 4 - 8 * scaled_offsets.len();
            test_bytes::push_uint(&mut record, stored_size, size_width);
            record.extend_from_slice(&filter_mask.to_le_bytes());
        }
        for &scaled in scaled_offsets {
            test_bytes::push_uint(&mut record, scaled, 8);
        }
        assert_eq!(record.len(), context.record_size());
        record
    }

    fn btree_v2_dataspace(dimensions: &[u64]) -> Dataspace {
        Dataspace::simple(
            dimensions.to_vec(),
            Some(vec![MaxExtent::unlimited(); dimensions.len()]),
        )
        .unwrap()
    }

    #[rstest]
    #[case::header(33, 71, 32, false)]
    #[case::child(1025, 1025, 1024, true)]
    fn resident_btree_v2_metadata_bounds_use_stored_coordinates(
        #[case] invalid_address: u64,
        #[case] expected: u64,
        #[case] available: usize,
        #[case] child: bool,
    ) {
        let mut stored = vec![0; available];
        if child {
            let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
            let record = btree_v2_chunk_record(tree_type, 0, &[0, 0], None, 4, Widths::EIGHT);
            let root_at = 128;
            let root = btree_v2::internal(
                tree_type,
                core::slice::from_ref(&record),
                &[
                    btree_v2::Child {
                        address: invalid_address,
                        records: 1,
                        records_width: 1,
                        subtree: None,
                    },
                    btree_v2::Child {
                        address: 768,
                        records: 1,
                        records_width: 1,
                        subtree: None,
                    },
                ],
                Widths::EIGHT,
            );
            let header = btree_v2::Header::new(
                tree_type,
                u16::try_from(record.len()).unwrap(),
                root_at.to_u64(),
                1,
            )
            .depth(1)
            .total_records(3)
            .build(Widths::EIGHT);
            stored[..header.len()].copy_from_slice(&header);
            stored[root_at..root_at + root.len()].copy_from_slice(&root);
        }
        let mut image = vec![0; 512];
        image.extend_from_slice(&stored);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(512));
        assert_eq!(
            chunk_index::collect_resident_chunks_for_layout(
                PhysicalBytes::new(&image, addresses).stored().unwrap(),
                ChunkIndexLayout::BTreeV2 {
                    address: Some(RelativeAddress::new(if child {
                        0
                    } else {
                        invalid_address
                    })),
                },
                &[1, 1, 4],
                &btree_v2_dataspace(&[1, 1]),
                4,
                FORMAT_WIDTHS,
            )
            .unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected,
                available: available.to_u64(),
            },
        );
    }

    #[test]
    fn btree_v2_type_10_enumerates_sparse_multi_level_tree_from_bounded_source() {
        let widths = Widths::FOUR;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
        let chunk_dims = [2, 2];
        let fixed_chunk_size = 16;
        // A 512-byte type-10 leaf with 4-byte offsets and rank 2 holds at most 25 records, so 27
        // records require an internal node. Keep 13 records on either side of its promoted record.
        let records = (0..27u64)
            .map(|index| {
                btree_v2_chunk_record(
                    tree_type,
                    0x1000 + index * 0x20,
                    &[index / 8, index % 8],
                    None,
                    fixed_chunk_size,
                    widths,
                )
            })
            .collect::<Vec<_>>();
        let (leaf0_at, leaf1_at, root_at) = (0x100usize, 0x300usize, 0x500usize);
        let leaf0 = btree_v2::leaf(tree_type, &records[..13]);
        let leaf1 = btree_v2::leaf(tree_type, &records[14..]);
        let root = btree_v2::internal(
            tree_type,
            &records[13..14],
            &[
                btree_v2::Child {
                    address: u64::try_from(leaf0_at).unwrap(),
                    records: 13,
                    records_width: 1,
                    subtree: None,
                },
                btree_v2::Child {
                    address: u64::try_from(leaf1_at).unwrap(),
                    records: 13,
                    records_width: 1,
                    subtree: None,
                },
            ],
            widths,
        );
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(records[0].len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            1,
        )
        .depth(1)
        .total_records(27)
        .build(widths);
        let mut file = vec![0u8; 0x1400];
        file[..header.len()].copy_from_slice(&header);
        file[leaf0_at..leaf0_at + leaf0.len()].copy_from_slice(&leaf0);
        file[leaf1_at..leaf1_at + leaf1.len()].copy_from_slice(&leaf1);
        file[root_at..root_at + root.len()].copy_from_slice(&root);

        let index = ChunkIndexLayout::BTreeV2 {
            address: Some(RelativeAddress::new(0)),
        };
        let dimensions = [16, 16];
        let dataspace = btree_v2_dataspace(&dimensions);
        let chunk_dimensions = [chunk_dims[0], chunk_dims[1], 4];
        let offset_size = u8::try_from(widths.offset).unwrap();
        let length_size = u8::try_from(widths.length).unwrap();
        let memory = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            index,
            &chunk_dimensions,
            &dataspace,
            4,
            FormatWidths::from_sizes(offset_size, length_size).unwrap(),
        )
        .unwrap();
        #[cfg(feature = "std")]
        {
            let bounded = chunk_index::collect_chunks_for_layout(
                &source::zero_base_source(&ReadSeekSource::new(Cursor::new(&file)).unwrap()),
                index,
                &chunk_dimensions,
                &dataspace,
                4,
                FormatWidths::from_sizes(offset_size, length_size).unwrap(),
            )
            .unwrap();
            assert_eq!(bounded, memory);
        }
        assert_eq!(memory.len(), 27);
        assert_eq!(memory[0].offsets, vec![0, 0]);
        assert_eq!(memory[13].offsets, vec![2, 10]);
        assert_eq!(memory[26].offsets, vec![6, 4]);
        assert!(
            memory
                .iter()
                .all(|chunk| chunk.chunk_size == StoredChunkSize::v4(fixed_chunk_size))
        );
        assert!(memory.iter().all(|chunk| chunk.filter_mask == 0));
    }

    #[test]
    fn btree_v2_storage_spans_include_exact_multi_level_index_allocations() {
        let widths = Widths::FOUR;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
        let chunk_dims = [2, 2];
        let fixed_chunk_size = 16;
        let records = (0..27u64)
            .map(|index| {
                btree_v2_chunk_record(
                    tree_type,
                    0x1000 + index * 0x20,
                    &[index / 8, index % 8],
                    None,
                    fixed_chunk_size,
                    widths,
                )
            })
            .collect::<Vec<_>>();
        let (leaf0_at, leaf1_at, root_at) = (0x100usize, 0x300usize, 0x500usize);
        let leaf0 = btree_v2::leaf(tree_type, &records[..13]);
        let leaf1 = btree_v2::leaf(tree_type, &records[14..]);
        let root = btree_v2::internal(
            tree_type,
            &records[13..14],
            &[
                btree_v2::Child {
                    address: u64::try_from(leaf0_at).unwrap(),
                    records: 13,
                    records_width: 1,
                    subtree: None,
                },
                btree_v2::Child {
                    address: u64::try_from(leaf1_at).unwrap(),
                    records: 13,
                    records_width: 1,
                    subtree: None,
                },
            ],
            widths,
        );
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(records[0].len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            1,
        )
        .depth(1)
        .total_records(27)
        .build(widths);
        let mut file = vec![0u8; 0x1400];
        file[..header.len()].copy_from_slice(&header);
        file[leaf0_at..leaf0_at + leaf0.len()].copy_from_slice(&leaf0);
        file[leaf1_at..leaf1_at + leaf1.len()].copy_from_slice(&leaf1);
        file[root_at..root_at + root.len()].copy_from_slice(&root);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_dims[0], chunk_dims[1], 4],
            index: ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0)),
            },
        };

        let spans = chunk_index::collect_chunked_storage_spans(
            &source::zero_base_source(&BytesSource::new(&file)),
            &layout,
            &btree_v2_dataspace(&[16, 16]),
            FormatWidths::from_sizes(
                u8::try_from(widths.offset).unwrap(),
                u8::try_from(widths.length).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            spans.index,
            stored_ranges(vec![
                (0, u64::try_from(header.len()).unwrap()),
                (u64::try_from(leaf0_at).unwrap(), 512),
                (u64::try_from(leaf1_at).unwrap(), 512),
                (u64::try_from(root_at).unwrap(), 512),
            ])
        );
        assert_eq!(spans.data.len(), 27);
        assert_eq!(
            spans.data[0],
            AddressRange::new(RelativeAddress::new(0x1000), fixed_chunk_size).unwrap()
        );
        assert_eq!(
            spans.data[26],
            AddressRange::new(RelativeAddress::new(0x1340), fixed_chunk_size).unwrap()
        );
        assert!(
            spans
                .data
                .iter()
                .all(|range| range.length() == fixed_chunk_size)
        );
    }

    #[test]
    fn btree_v2_storage_spans_reject_a_truncated_node_as_a_whole() {
        let widths = Widths::FOUR;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
        let fixed_chunk_size = 16;
        let record =
            btree_v2_chunk_record(tree_type, 0x80, &[0, 0], None, fixed_chunk_size, widths);
        let record_size = u16::try_from(record.len()).unwrap();
        let root_at = 0x100usize;
        let leaf = btree_v2::leaf(tree_type, &[record]);
        let header =
            btree_v2::Header::new(tree_type, record_size, u64::try_from(root_at).unwrap(), 1)
                .build(widths);
        let mut file = vec![0u8; root_at + leaf.len()];
        file[..header.len()].copy_from_slice(&header);
        file[root_at..].copy_from_slice(&leaf);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 4],
            index: ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0)),
            },
        };

        let Err(err) = chunk_index::collect_chunked_storage_spans(
            &source::zero_base_source(&BytesSource::new(&file)),
            &layout,
            &btree_v2_dataspace(&[2, 2]),
            FormatWidths::from_sizes(
                u8::try_from(widths.offset).unwrap(),
                u8::try_from(widths.length).unwrap(),
            )
            .unwrap(),
        ) else {
            panic!("expected a truncated version 2 B-tree node to fail");
        };
        assert_eq!(
            err,
            FormatError::UnexpectedSourceEof {
                expected: root_at.to_u64() + 512,
                available: file.len().to_u64(),
            }
        );
    }

    #[test]
    fn btree_v2_type_11_preserves_stored_sizes_and_filter_masks() {
        let widths = Widths::EIGHT;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_FILTERED_CHUNK;
        let fixed_chunk_size = 16;
        let records = [
            btree_v2_chunk_record(
                tree_type,
                0x500,
                &[0, 0],
                Some((9, 1)),
                fixed_chunk_size,
                widths,
            ),
            btree_v2_chunk_record(
                tree_type,
                0x520,
                &[2, 1],
                Some((13, 4)),
                fixed_chunk_size,
                widths,
            ),
        ];
        let root_at = 0x100usize;
        let leaf = btree_v2::leaf(tree_type, &records);
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(records[0].len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            2,
        )
        .build(widths);
        let mut file = vec![0u8; 0x600];
        file[..header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);

        let chunks = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0)),
            },
            &[2, 2, 4],
            &btree_v2_dataspace(&[6, 4]),
            4,
            FORMAT_WIDTHS,
        )
        .unwrap();

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].offsets, vec![0, 0]);
        assert_eq!(chunks[0].chunk_size, StoredChunkSize::v4(9));
        assert_eq!(chunks[0].filter_mask, 1);
        assert_eq!(chunks[1].offsets, vec![4, 2]);
        assert_eq!(chunks[1].chunk_size, StoredChunkSize::v4(13));
        assert_eq!(chunks[1].filter_mask, 4);
    }

    #[test]
    fn btree_v2_filtered_storage_spans_use_encoded_chunk_sizes() {
        let widths = Widths::EIGHT;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_FILTERED_CHUNK;
        let fixed_chunk_size = 16;
        let records = [
            btree_v2_chunk_record(
                tree_type,
                0x500,
                &[0, 0],
                Some((9, 1)),
                fixed_chunk_size,
                widths,
            ),
            btree_v2_chunk_record(
                tree_type,
                0x520,
                &[2, 1],
                Some((13, 4)),
                fixed_chunk_size,
                widths,
            ),
        ];
        let root_at = 0x100usize;
        let leaf = btree_v2::leaf(tree_type, &records);
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(records[0].len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            2,
        )
        .build(widths);
        let mut file = vec![0u8; 0x600];
        file[..header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 4],
            index: ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0)),
            },
        };

        let spans = chunk_index::collect_chunked_storage_spans(
            &source::zero_base_source(&BytesSource::new(&file)),
            &layout,
            &btree_v2_dataspace(&[6, 4]),
            FORMAT_WIDTHS,
        )
        .unwrap();

        assert_eq!(spans.data, stored_ranges(vec![(0x500, 9), (0x520, 13)]));
        assert_eq!(
            spans.index,
            stored_ranges(vec![
                (0, u64::try_from(header.len()).unwrap()),
                (u64::try_from(root_at).unwrap(), 512),
            ])
        );
    }

    #[test]
    fn btree_v2_chunk_index_rejects_wrong_client_type_and_record_size() {
        let widths = Widths::EIGHT;
        let dataspace = btree_v2_dataspace(&[4, 4]);
        let index = ChunkIndexLayout::BTreeV2 {
            address: Some(RelativeAddress::new(0)),
        };

        let wrong_type = btree_v2::Header::new(
            hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_NAME,
            24,
            0x100,
            1,
        )
        .build(widths);
        let mut file = vec![0u8; 0x400];
        file[..wrong_type.len()].copy_from_slice(&wrong_type);
        assert_eq!(
            chunk_index::collect_chunks_for_layout(
                &source::zero_base_source(&BytesSource::new(&file)),
                index,
                &[2, 2, 4],
                &dataspace,
                4,
                FORMAT_WIDTHS,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeNodeType(hdf5_pure_format::__private::BTREE_V2_ATTRIBUTE_NAME)
        );

        let wrong_size =
            btree_v2::Header::new(hdf5_pure_format::__private::BTREE_V2_CHUNK, 23, 0x100, 1)
                .build(widths);
        file[..wrong_size.len()].copy_from_slice(&wrong_size);
        assert_eq!(
            chunk_index::collect_chunks_for_layout(
                &source::zero_base_source(&BytesSource::new(&file)),
                index,
                &[2, 2, 4],
                &dataspace,
                4,
                FORMAT_WIDTHS,
            )
            .unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 24,
                actual: 23,
            }
        );
    }

    #[test]
    fn btree_v2_chunk_coordinates_must_not_overflow() {
        let widths = Widths::EIGHT;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
        let record = btree_v2_chunk_record(tree_type, 0x500, &[u64::MAX, 0], None, 16, widths);
        let root_at = 0x100usize;
        let leaf = btree_v2::leaf(tree_type, core::slice::from_ref(&record));
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(record.len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            1,
        )
        .build(widths);
        let mut file = vec![0u8; 0x600];
        file[..header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);

        let err = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(0)),
            },
            &[2, 2, 4],
            &btree_v2_dataspace(&[4, 4]),
            4,
            FORMAT_WIDTHS,
        )
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::ChunkedReadError(
                "chunk coordinates resolve past the addressable dataspace".into()
            )
        );
    }

    #[test]
    fn btree_v2_chunk_address_must_fit_the_source() {
        let widths = Widths::EIGHT;
        let tree_type = hdf5_pure_format::__private::BTREE_V2_CHUNK;
        let record = btree_v2_chunk_record(tree_type, 0x5f8, &[0, 0], None, 16, widths);
        let root_at = 0x100usize;
        let leaf = btree_v2::leaf(tree_type, core::slice::from_ref(&record));
        let header = btree_v2::Header::new(
            tree_type,
            u16::try_from(record.len()).unwrap(),
            u64::try_from(root_at).unwrap(),
            1,
        )
        .build(widths);
        let mut file = vec![0u8; 0x600];
        file[..header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);

        assert_eq!(
            chunk_index::collect_chunks_for_layout(
                &source::zero_base_source(&BytesSource::new(&file)),
                ChunkIndexLayout::BTreeV2 {
                    address: Some(RelativeAddress::new(0)),
                },
                &[2, 2, 4],
                &btree_v2_dataspace(&[4, 4]),
                4,
                FORMAT_WIDTHS,
            )
            .unwrap_err(),
            FormatError::ChunkedReadError(
                "version 2 B-tree chunk at 1528 with size 16 extends past the source length 1536"
                    .into()
            )
        );
    }

    #[test]
    fn collect_two_chunks_from_leaf() {
        let ndims = 2; // rank+1 for 1D dataset
        let os: u8 = 8;

        let chunks = vec![
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(80),
                filter_mask: 0,
                offsets: vec![0, 0],
                address: RelativeAddress::new(0x1000),
            },
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(80),
                filter_mask: 0,
                offsets: vec![10, 0],
                address: RelativeAddress::new(0x2000),
            },
        ];

        let btree = build_chunk_btree_leaf(&chunks, ndims, WIDTHS);
        let mut file_data = vec![0u8; 0x3000];
        file_data[..btree.len()].copy_from_slice(&btree);

        let result = chunk_index::collect_chunk_info_from_slice(
            &file_data,
            RelativeAddress::new(0),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].address, RelativeAddress::new(0x1000));
        assert_eq!(result[0].offsets, vec![0, 0]);
        assert_eq!(result[0].chunk_size, StoredChunkSize::btree_v1(80));
        assert_eq!(result[1].address, RelativeAddress::new(0x2000));
        assert_eq!(result[1].offsets, vec![10, 0]);
    }

    /// A type 1 internal node above `child_addrs` with strictly ascending placeholder keys.
    fn build_chunk_btree_internal(
        level: u8,
        child_addrs: &[u64],
        ndims: usize,
        widths: Widths,
    ) -> Vec<u8> {
        let mut keys: Vec<_> = (0..child_addrs.len())
            .map(|index| {
                let mut offsets = vec![0u64; ndims];
                if let Some(first) = offsets.first_mut() {
                    *first = index as u64;
                }
                btree_v1::chunk_key(0, 0, &offsets)
            })
            .collect();
        keys.push(btree_v1::chunk_key(0, 0, &vec![u64::MAX; ndims]));
        btree_v1::node(btree_v1::NodeType::CHUNK, level, &keys, child_addrs, widths)
    }

    #[test]
    fn btree_node_spans_single_leaf() {
        // The leaf's in-use span has its built byte length.
        let ndims = 2;
        let os: u8 = 8;
        let chunks = vec![
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(80),
                filter_mask: 0,
                offsets: vec![0, 0],
                address: RelativeAddress::new(0x1000),
            },
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(80),
                filter_mask: 0,
                offsets: vec![10, 0],
                address: RelativeAddress::new(0x2000),
            },
        ];
        let leaf = build_chunk_btree_leaf(&chunks, ndims, WIDTHS);
        let at = 0x40usize;
        let mut file_data = vec![0u8; 0x3000];
        file_data[at..at + leaf.len()].copy_from_slice(&leaf);

        let spans = chunk_index::collect_chunk_btree_node_spans(
            &source::zero_base_source(&BytesSource::new(&file_data)),
            RelativeAddress::new(at as u64),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap();
        assert_eq!(spans, stored_ranges(vec![(at as u64, leaf.len() as u64)]));
    }

    #[test]
    fn btree_node_spans_include_internal_and_leaf_nodes() {
        // A 2-level tree yields one span per node: the internal root and both
        // leaves, each sized to its built byte length, pairwise disjoint.
        let ndims = 2;
        let os: u8 = 8;
        let leaf_chunks = vec![ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(40),
            filter_mask: 0,
            offsets: vec![0, 0],
            address: RelativeAddress::new(0x100),
        }];
        let leaf0 = build_chunk_btree_leaf(&leaf_chunks, ndims, WIDTHS);
        let leaf1 = build_chunk_btree_leaf(&leaf_chunks, ndims, WIDTHS);
        let (l0, l1, root) = (0x1000usize, 0x2000usize, 0x3000usize);
        let internal = build_chunk_btree_internal(1, &[l0 as u64, l1 as u64], ndims, WIDTHS);

        let mut file = vec![0u8; 0x4000];
        file[l0..l0 + leaf0.len()].copy_from_slice(&leaf0);
        file[l1..l1 + leaf1.len()].copy_from_slice(&leaf1);
        file[root..root + internal.len()].copy_from_slice(&internal);

        let mut spans = chunk_index::collect_chunk_btree_node_spans(
            &source::zero_base_source(&BytesSource::new(&file)),
            RelativeAddress::new(root as u64),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap();
        spans.sort_unstable();
        assert_eq!(
            spans,
            stored_ranges(vec![
                (l0 as u64, leaf0.len() as u64),
                (l1 as u64, leaf1.len() as u64),
                (root as u64, internal.len() as u64),
            ])
        );
    }

    #[rstest]
    #[case::borrowed(0, BTreeV1TraversalSource::Borrowed)]
    #[case::borrowed_userblock(512, BTreeV1TraversalSource::Borrowed)]
    #[cfg_attr(feature = "std", case::cached(0, BTreeV1TraversalSource::Cached))]
    #[cfg_attr(
        feature = "std",
        case::cached_userblock(512, BTreeV1TraversalSource::Cached)
    )]
    fn btree_v1_traversals_preserve_multilevel_nodes(
        #[case] base: usize,
        #[case] backend: BTreeV1TraversalSource,
        #[values(Widths::new(2, 8), Widths::new(4, 2), Widths::new(8, 4))] widths: Widths,
    ) {
        let offset_width = OffsetWidth::try_from(u8::try_from(widths.offset).unwrap()).unwrap();
        let chunks = vec![
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(40),
                filter_mask: 0,
                offsets: vec![0, 0],
                address: RelativeAddress::new(0x1000),
            },
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(24),
                filter_mask: 2,
                offsets: vec![1 << 40, 0],
                address: RelativeAddress::new(0x2000),
            },
        ];
        let nodes = [
            (
                0x100,
                build_chunk_btree_internal(2, &[0x200, 0x300], 2, widths),
            ),
            (0x200, build_chunk_btree_internal(1, &[0x400], 2, widths)),
            (0x400, build_chunk_btree_leaf(&chunks[..1], 2, widths)),
            (0x300, build_chunk_btree_internal(1, &[0x500], 2, widths)),
            (0x500, build_chunk_btree_leaf(&chunks[1..], 2, widths)),
        ];
        let mut image = test_util::image::Image::new();
        for (address, bytes) in &nodes {
            image.place(base + address, bytes);
        }
        let file = image.build();
        assert_eq!(
            chunk_index::collect_chunk_info_from_slice(
                &file[base..],
                RelativeAddress::new(0x100),
                2,
                offset_width
            )
            .unwrap(),
            chunks,
        );
        let source: Box<dyn Source> = match backend {
            #[cfg(feature = "std")]
            BTreeV1TraversalSource::Cached => Box::new(MetadataCachingSource::new(
                ReadSeekSource::new(Cursor::new(file)).unwrap(),
                MetadataCacheConfig::new(4096),
            )),
            BTreeV1TraversalSource::Borrowed => Box::new(BytesSource::new(file)),
        };
        let framed = source::stored_view(
            source.as_ref(),
            AddressMap::from_effective_base(BaseAddress::new(base.to_u64())),
        );
        let parent = BTreeV1ChunkNodeBytes::read_from_source(
            &framed,
            RelativeAddress::new(0x100),
            offset_width,
            2,
        )
        .unwrap();
        let node = parent.node();
        let mut children = node.children();
        assert_eq!(
            children.next().unwrap().unwrap(),
            RelativeAddress::new(0x200)
        );
        assert_eq!(
            chunk_index::collect_chunk_info(&framed, RelativeAddress::new(0x200), 2, offset_width)
                .unwrap(),
            chunks[..1]
        );
        assert_eq!(
            children.next().unwrap().unwrap(),
            RelativeAddress::new(0x300)
        );
        assert!(children.next().is_none());
        assert_eq!(node.stored_len(), nodes[0].1.len());
        assert_eq!(
            chunk_index::collect_chunk_info(&framed, RelativeAddress::new(0x100), 2, offset_width)
                .unwrap(),
            chunks
        );
        assert_eq!(
            chunk_index::collect_chunk_btree_node_spans(
                &framed,
                RelativeAddress::new(0x100),
                2,
                offset_width
            )
            .unwrap(),
            nodes
                .iter()
                .map(|(address, bytes)| AddressRange::new(
                    RelativeAddress::new(address.to_u64()),
                    bytes.len().to_u64()
                )
                .unwrap())
                .collect::<Vec<_>>()
        );
        let stats = source.metadata_cache_stats();
        match backend {
            #[cfg(feature = "std")]
            BTreeV1TraversalSource::Cached => {
                let stats = stats.unwrap();
                assert_eq!(
                    (stats.misses(), stats.entries(), stats.evictions()),
                    (10, 10, 0)
                );
                assert!(stats.hits() > 0);
                let header_len = chunk_node_header_len(widths);
                let body_address = 0x100 + header_len.to_u64();
                let body_len = nodes[0].1.len() - header_len;
                let first = framed
                    .read_metadata(RelativeAddress::new(body_address), body_len)
                    .unwrap();
                let second = framed
                    .read_metadata(RelativeAddress::new(body_address), body_len)
                    .unwrap();
                assert_eq!(first.offset(), base.to_u64() + body_address);
                assert_eq!(first.as_ptr(), second.as_ptr());
            }
            BTreeV1TraversalSource::Borrowed => {
                assert_eq!(stats, None);
            }
        }
    }

    #[derive(Clone, Copy)]
    enum BTreeV1TraversalSource {
        Borrowed,
        #[cfg(feature = "std")]
        Cached,
    }

    #[test]
    fn chunk_collection_and_span_discovery_require_the_complete_header() {
        let mut header = build_chunk_btree_internal(1, &[0x100], 2, WIDTHS);
        header[0] = b'X';
        let offset = 7;
        let header_len = chunk_node_header_len(WIDTHS);
        let mut image = vec![0; offset];
        image.extend_from_slice(&header[..CHUNK_BTREE_PREFIX_LEN]);
        let address = RelativeAddress::new(offset.to_u64());
        let width = OffsetWidth::Eight;
        assert_eq!(
            chunk_index::collect_chunk_info_from_slice(&image, address, 2, width).unwrap_err(),
            FormatError::UnexpectedEof {
                expected: offset + header_len,
                available: image.len(),
            }
        );
        let expected = FormatError::UnexpectedSourceEof {
            expected: (offset + header_len).to_u64(),
            available: image.len().to_u64(),
        };
        let source = PlacedSource::new(0, image);
        assert_eq!(
            chunk_index::collect_chunk_info(&source.framed(), address, 2, width).unwrap_err(),
            expected,
        );
        assert_eq!(source.reads.take(), [(offset.to_u64(), header_len)]);
        assert_eq!(
            chunk_index::collect_chunk_btree_node_spans(&source.framed(), address, 2, width)
                .unwrap_err(),
            expected,
        );
        assert_eq!(source.reads.take(), [(offset.to_u64(), header_len)]);
    }

    #[rstest]
    #[case::invalid_signature(false)]
    #[case::truncated_body(true)]
    fn btree_v1_traversals_reject_a_failing_descendant(#[case] truncated: bool) {
        let root = build_chunk_btree_internal(1, &[0x100, 0x200], 2, WIDTHS);
        let leaf = build_chunk_btree_leaf(&[], 2, WIDTHS);
        let mut image = test_util::image::Image::new();
        image.place(0, &root);
        image.place(0x100, &leaf);
        let mut descendant = leaf.clone();
        let expected = if truncated {
            descendant.pop();
            FormatError::UnexpectedSourceEof {
                expected: 0x200 + leaf.len().to_u64(),
                available: 0x200 + descendant.len().to_u64(),
            }
        } else {
            descendant[0] = b'X';
            FormatError::InvalidBTreeSignature
        };
        image.place(0x200, &descendant);
        let source = BytesSource::new(image.build());
        assert_eq!(
            chunk_index::collect_chunk_info(
                &source::zero_base_source(&source),
                RelativeAddress::new(0),
                2,
                OffsetWidth::Eight
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            chunk_index::collect_chunk_btree_node_spans(
                &source::zero_base_source(&source),
                RelativeAddress::new(0),
                2,
                OffsetWidth::Eight
            )
            .unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::repeated_siblings(ChunkTreeError::RepeatedSiblings, vec![0, 1])]
    #[case::diamond(ChunkTreeError::Diamond, vec![0, 1, 3, 2])]
    #[case::ancestor_cycle(ChunkTreeError::AncestorCycle, vec![0, 1])]
    #[case::wrong_level(ChunkTreeError::WrongLevel, vec![0, 1])]
    #[case::truncated_trailing_key(ChunkTreeError::TruncatedTrailingKey, vec![0, 1, 3])]
    fn chunk_walks_reject_malformed_trees_without_partial_spans(
        #[case] corruption: ChunkTreeError,
        #[case] visited: Vec<usize>,
        #[values(0, 512)] base: u64,
        #[values(Widths::new(2, 8), Widths::new(4, 2), Widths::new(8, 4))] widths: Widths,
    ) {
        let offset_width = OffsetWidth::try_from(u8::try_from(widths.offset).unwrap()).unwrap();
        let chunks = [ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(40),
            filter_mask: 0,
            offsets: vec![1 << 40, 0],
            address: RelativeAddress::new(0x1000),
        }];
        let leaf = build_chunk_btree_leaf(&chunks, 2, widths);
        let (root, left, right) = match corruption {
            ChunkTreeError::AncestorCycle => (
                build_chunk_btree_internal(2, &[0x200], 2, widths),
                build_chunk_btree_internal(1, &[0x100], 2, widths),
                leaf.clone(),
            ),
            ChunkTreeError::Diamond => (
                build_chunk_btree_internal(2, &[0x200, 0x300], 2, widths),
                build_chunk_btree_internal(1, &[0x400], 2, widths),
                build_chunk_btree_internal(1, &[0x400], 2, widths),
            ),
            ChunkTreeError::RepeatedSiblings => (
                build_chunk_btree_internal(1, &[0x200, 0x200], 2, widths),
                leaf.clone(),
                leaf.clone(),
            ),
            ChunkTreeError::TruncatedTrailingKey => (
                build_chunk_btree_internal(1, &[0x200, 0x400], 2, widths),
                leaf.clone(),
                leaf.clone(),
            ),
            ChunkTreeError::WrongLevel => (
                build_chunk_btree_internal(2, &[0x200], 2, widths),
                leaf.clone(),
                leaf.clone(),
            ),
        };
        let nodes = [(0x100, root), (0x200, left), (0x300, right), (0x400, leaf)];
        let mut image = test_util::image::Image::new();
        for (address, bytes) in &nodes {
            image.place(*address, bytes);
        }
        let mut image = image.build();
        let truncated = matches!(corruption, ChunkTreeError::TruncatedTrailingKey);
        let resident_error = if truncated {
            let expected = image.len();
            image.pop();
            FormatError::UnexpectedEof {
                expected,
                available: image.len(),
            }
        } else {
            FormatError::InvalidBTreeSignature
        };
        assert_eq!(
            chunk_index::collect_chunk_info_from_slice(
                &image,
                RelativeAddress::new(0x100),
                2,
                offset_width
            )
            .unwrap_err(),
            resident_error,
        );
        let source_error = if truncated {
            FormatError::UnexpectedSourceEof {
                expected: base + image.len().to_u64() + 1,
                available: base + image.len().to_u64(),
            }
        } else {
            FormatError::InvalidBTreeSignature
        };
        let mut expected_reads = Vec::new();
        let header_len = chunk_node_header_len(widths);
        for index in visited {
            let (address, node) = &nodes[index];
            expected_reads.push((base + address.to_u64(), header_len));
            expected_reads.push((
                base + address.to_u64() + header_len.to_u64(),
                node.len() - header_len,
            ));
        }
        let source = PlacedSource::new(base, image);
        assert_eq!(
            chunk_index::collect_chunk_info(
                &source.framed(),
                RelativeAddress::new(0x100),
                2,
                offset_width
            )
            .unwrap_err(),
            source_error,
        );
        assert_eq!(source.reads.take(), expected_reads);
        assert_eq!(
            chunk_index::collect_chunk_btree_node_spans(
                &source.framed(),
                RelativeAddress::new(0x100),
                2,
                offset_width
            )
            .unwrap_err(),
            source_error,
        );
        assert_eq!(source.reads.take(), expected_reads);
    }

    enum ChunkTreeError {
        AncestorCycle,
        Diamond,
        RepeatedSiblings,
        TruncatedTrailingKey,
        WrongLevel,
    }

    /// The node prefix length, defined in "Version 1 B-trees" of the
    /// [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
    const CHUNK_BTREE_PREFIX_LEN: usize = 8;

    fn chunk_node_header_len(widths: Widths) -> usize {
        CHUNK_BTREE_PREFIX_LEN + 2 * widths.offset
    }

    #[rstest]
    #[case::single_leaf(TraversalShape::Binary(0))]
    #[case::sixteen_leaves(TraversalShape::Binary(4))]
    #[case::two_hundred_fifty_six_leaves(TraversalShape::Binary(8))]
    #[case::deep_unique_chain(TraversalShape::Chain(u8::MAX))]
    #[case::shared_chain(TraversalShape::SharedChain(12))]
    fn chunk_storage_work_matches_distinct_node_count(#[case] shape: TraversalShape) {
        let TraversalTree {
            bytes,
            nodes,
            payloads,
        } = TraversalTree::chunk(shape);
        let source = PlacedSource::new(512, bytes);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![1, 4],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::ZERO),
            },
        };
        let dataspace = Dataspace::simple(vec![payloads.len().to_u64()], None).unwrap();
        let actual = chunk_index::collect_chunked_storage_spans(
            &source.framed(),
            &layout,
            &dataspace,
            FORMAT_WIDTHS,
        );
        let walks = match shape {
            TraversalShape::Binary(_) | TraversalShape::Chain(_) => {
                let mut spans = actual.unwrap();
                spans.index.sort_unstable();
                assert_eq!(
                    spans.index,
                    stored_ranges(nodes.iter().map(|&(address, len)| (address, len.to_u64())))
                );
                assert_eq!(
                    spans.data,
                    stored_ranges(payloads.iter().map(|&address| (address, 4)))
                );
                2
            }
            TraversalShape::SharedChain(_) => {
                let Err(error) = actual else {
                    panic!("expected invalid chunk tree");
                };
                assert_eq!(error, FormatError::InvalidBTreeSignature);
                1
            }
        };
        let reads = source.reads.take();
        let header_len = chunk_node_header_len(WIDTHS);
        assert_eq!(reads.len(), 2 * walks * nodes.len());
        for pass in reads.chunks_exact(2 * nodes.len()) {
            let mut observed = pass
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    assert_eq!(pair[0].1, header_len);
                    assert_eq!(pair[1].0, pair[0].0 + header_len.to_u64());
                    (pair[0].0 - 512, pair[1].1 + header_len)
                })
                .collect::<Vec<_>>();
            observed.sort_unstable();
            assert_eq!(observed, nodes);
        }
    }

    #[test]
    fn btree_v1_source_traversals_reject_cyclic_nodes() {
        let bytes = build_chunk_btree_internal(1, &[0], 2, WIDTHS);
        let source = BytesSource::new(bytes);
        let expected = FormatError::InvalidBTreeSignature;
        assert_eq!(
            chunk_index::collect_chunk_info(
                &source::zero_base_source(&source),
                RelativeAddress::new(0),
                2,
                OffsetWidth::Eight
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            chunk_index::collect_chunk_btree_node_spans(
                &source::zero_base_source(&source),
                RelativeAddress::new(0),
                2,
                OffsetWidth::Eight
            )
            .unwrap_err(),
            expected
        );
    }

    #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[rstest]
    #[case::small(
        2048,
        "v1_owner_cold_small",
        "v1_owner_warm_small",
        "v1_owner_copy_small"
    )]
    #[case::large(
        8192,
        "v1_owner_cold_large",
        "v1_owner_warm_large",
        "v1_owner_copy_large"
    )]
    fn btree_v1_cached_acquisition_allocates_no_second_payload(
        #[case] entries: usize,
        #[case] cold_region: &str,
        #[case] warm_region: &str,
        #[case] control_region: &str,
    ) {
        struct NodeSource {
            header: Vec<u8>,
            body: core::cell::Cell<Option<Vec<u8>>>,
            len: u64,
        }

        impl Source for NodeSource {
            fn len(&self) -> u64 {
                self.len
            }

            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), FormatError> {
                Err(FormatError::Source("unexpected payload read".into()))
            }

            fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
                let bytes = match offset {
                    0 => self.header.clone(),
                    offset if offset == self.header.len().to_u64() => self.body.take().unwrap(),
                    _ => return Err(FormatError::Source("unexpected metadata offset".into())),
                };
                if bytes.len() != len {
                    return Err(FormatError::DataSizeMismatch {
                        expected: len,
                        actual: bytes.len(),
                    });
                }
                Ok(bytes)
            }
        }

        let mut bytes = build_chunk_btree_internal(1, &vec![0x1000; entries], 2, WIDTHS);
        let node_len = bytes.len();
        let header_len = chunk_node_header_len(WIDTHS);
        let body = bytes.split_off(header_len);
        let pointer = body.as_ptr();
        let body_len = body.len();
        let (copy, control) = test_util::allocation::measure(control_region, || body.clone());
        assert_eq!(copy, body);
        assert!(control.bytes >= body_len.to_u64(), "{control}");
        assert!(control.blocks > 0, "{control}");
        drop(copy);
        let source = MetadataCachingSource::new(
            NodeSource {
                header: bytes,
                body: core::cell::Cell::new(Some(body)),
                len: node_len.to_u64(),
            },
            MetadataCacheConfig::new(node_len * 2).with_max_entry_bytes(body_len),
        );
        let metadata = SourceReader::new(&source);
        let (cold, admission) = test_util::allocation::measure(cold_region, || {
            BTreeV1ChunkNodeBytes::read_from_source(
                &metadata,
                PhysicalAddress::new(0),
                OffsetWidth::Eight,
                2,
            )
            .unwrap()
        });
        assert_eq!(
            source
                .read_metadata(header_len.to_u64(), body_len)
                .unwrap()
                .as_ptr(),
            pointer
        );
        let (warm, measured) = test_util::allocation::measure(warm_region, || {
            BTreeV1ChunkNodeBytes::read_from_source(
                &metadata,
                PhysicalAddress::new(0),
                OffsetWidth::Eight,
                2,
            )
            .unwrap()
        });
        assert_eq!(
            source
                .read_metadata(header_len.to_u64(), body_len)
                .unwrap()
                .as_ptr(),
            pointer
        );
        for node in [cold.node(), warm.node()] {
            assert_eq!(
                (node.node_level(), node.entries_used(), node.stored_len()),
                (1, u16::try_from(entries).unwrap(), node_len)
            );
            assert_eq!(
                node.children().map(Result::unwrap).collect::<Vec<_>>(),
                vec![RelativeAddress::new(0x1000); entries]
            );
        }
        assert!(admission.bytes < 16_384, "{admission}");
        assert!(admission.peak_bytes < 16_384, "{admission}");
        assert!(measured.bytes < 16_384, "{measured}");
        assert!(measured.peak_bytes < 16_384, "{measured}");
        let stats = source.metadata_cache_stats().unwrap();
        assert_eq!(
            (stats.misses(), stats.hits(), stats.entries(), stats.bytes()),
            (2, 4, 2, node_len)
        );
    }

    #[test]
    fn collect_three_chunks() {
        let ndims = 2;
        let os: u8 = 8;

        let chunks = vec![
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(40),
                filter_mask: 0,
                offsets: vec![0, 0],
                address: RelativeAddress::new(0x100),
            },
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(40),
                filter_mask: 0,
                offsets: vec![5, 0],
                address: RelativeAddress::new(0x200),
            },
            ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(40),
                filter_mask: 0,
                offsets: vec![10, 0],
                address: RelativeAddress::new(0x300),
            },
        ];

        let btree = build_chunk_btree_leaf(&chunks, ndims, WIDTHS);
        let mut file_data = vec![0u8; 0x1000];
        file_data[..btree.len()].copy_from_slice(&btree);

        let result = chunk_index::collect_chunk_info_from_slice(
            &file_data,
            RelativeAddress::new(0),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result[0].address, RelativeAddress::new(0x100));
        assert_eq!(result[1].address, RelativeAddress::new(0x200));
        assert_eq!(result[2].address, RelativeAddress::new(0x300));
    }

    #[test]
    fn collect_empty_btree() {
        let ndims = 2;
        let os: u8 = 8;
        let btree = build_chunk_btree_leaf(&[], ndims, WIDTHS);
        let mut file_data = vec![0u8; 0x1000];
        file_data[..btree.len()].copy_from_slice(&btree);

        let result = chunk_index::collect_chunk_info_from_slice(
            &file_data,
            RelativeAddress::new(0),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap();
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn collect_chunk_info_rejects_cyclic_btree() {
        let ndims = 2;
        let os: u8 = 8;
        let node = build_chunk_btree_internal(1, &[0u64], ndims, WIDTHS);
        let mut file_data = vec![0u8; 0x1000];
        file_data[..node.len()].copy_from_slice(&node);

        let err = chunk_index::collect_chunk_info_from_slice(
            &file_data,
            RelativeAddress::new(0),
            ndims,
            OffsetWidth::try_from(os).unwrap(),
        )
        .unwrap_err();
        assert_eq!(err, FormatError::InvalidBTreeSignature);
    }

    // --- Chunked read tests (synthetic) ---

    fn make_f64_type() -> Datatype {
        Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                8,
                DatatypeByteOrder::LittleEndian,
                FloatingPointLayout::IEEE754_BINARY64,
            )
            .unwrap(),
        )
    }

    fn make_f32_type() -> Datatype {
        Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                4,
                DatatypeByteOrder::LittleEndian,
                FloatingPointLayout::IEEE754_BINARY32,
            )
            .unwrap(),
        )
    }

    /// Build a synthetic file with a B-tree and chunk data for a 1D uncompressed dataset.
    fn build_1d_chunked_file(
        values: &[f64],
        chunk_size_elems: usize,
    ) -> (Vec<u8>, DataLayout, Dataspace) {
        let elem_size = 8usize;
        let ndims = 2; // rank(1) + 1
        let total = values.len();

        // Place chunk data starting at offset 0x2000
        let mut file_data = vec![0u8; 0x10000];
        let mut chunk_infos = Vec::new();
        let mut data_offset = 0x2000usize;

        let mut start = 0;
        while start < total {
            let end = (start + chunk_size_elems).min(total);
            let chunk_bytes = chunk_size_elems * elem_size; // full chunk allocation

            // Write chunk data (full chunk size, padding with zeros)
            for (k, value) in values[start..end].iter().enumerate() {
                let byte_offset = data_offset + k * elem_size;
                file_data[byte_offset..byte_offset + 8].copy_from_slice(&value.to_le_bytes());
            }

            chunk_infos.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(chunk_bytes as u32),
                filter_mask: 0,
                offsets: vec![start as u64, 0],
                address: RelativeAddress::new(data_offset as u64),
            });

            data_offset += chunk_bytes;
            start += chunk_size_elems;
        }

        // Build B-tree at offset 0x100
        let btree = build_chunk_btree_leaf(&chunk_infos, ndims, WIDTHS);
        let btree_addr = 0x100usize;
        file_data[btree_addr..btree_addr + btree.len()].copy_from_slice(&btree);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_size_elems as u64, elem_size as u64],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(btree_addr as u64)),
            },
        };

        let dataspace = Dataspace::simple(vec![total as u64], None).unwrap();

        (file_data, layout, dataspace)
    }

    #[test]
    fn read_1d_two_chunks_no_compression() {
        let values: Vec<f64> = (0..20).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let datatype = make_f64_type();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();
        assert_eq!(raw.len(), 20 * 8);

        // Verify values
        for i in 0..20 {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, i as f64);
        }
    }

    #[test]
    fn read_1d_three_chunks_partial_last() {
        // 25 elements, chunk size 10 => 3 chunks, last has only 5 valid
        let values: Vec<f64> = (0..25).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let datatype = make_f64_type();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();
        assert_eq!(raw.len(), 25 * 8);

        for i in 0..25 {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, i as f64, "mismatch at index {i}");
        }
    }

    /// Asserts that the streaming chunked reader matches the buffered reader over `BytesSource`,
    /// and under `std` also over `ReadSeekSource`.
    fn assert_chunked_streams_match(
        file_data: &[u8],
        layout: &DataLayout,
        dataspace: &Dataspace,
        datatype: &Datatype,
        pipeline: Option<&FilterPipeline>,
    ) -> Vec<u8> {
        let spec =
            RawReadSpec::parse(layout, dataspace, datatype, pipeline, FillPattern::ZERO).unwrap();
        let buffered = read_chunked_data_cached(
            source::zero_base_bytes(file_data),
            &spec,
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();
        let from_mem = read_chunked_data_from_source(
            &source::zero_base_source(&BytesSource::new(file_data)),
            &spec,
            FORMAT_WIDTHS,
        )
        .unwrap();
        assert_eq!(buffered, from_mem, "BytesSource mismatch");
        #[cfg(feature = "std")]
        {
            let from_seek = read_chunked_data_from_source(
                &source::zero_base_source(
                    &ReadSeekSource::new(Cursor::new(file_data.to_vec())).unwrap(),
                ),
                &spec,
                FORMAT_WIDTHS,
            )
            .unwrap();
            assert_eq!(buffered, from_seek, "ReadSeekSource mismatch");
        }
        buffered
    }

    #[test]
    fn streaming_chunked_btree_v1_matches_buffered() {
        let values: Vec<f64> = (0..25).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            assert_chunked_streams_match(&file_data, &layout, &dataspace, &make_f64_type(), None),
            raw
        );
    }

    #[rstest]
    #[case::paged_fixed_array(3_000, None)]
    #[case::extensible_array_super_blocks(2_000, Some(MaxExtent::unlimited()))]
    #[case::paged_extensible_array(140_000, Some(MaxExtent::unlimited()))]
    fn streaming_chunk_arrays_match_buffered(
        #[case] elements: u64,
        #[case] max_extent: Option<MaxExtent>,
    ) {
        let values: Vec<f64> = (0..elements).map(|i| i as f64).collect();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let data_address = RelativeAddress::new(0x1000);
        let options = crate::chunked_write::ChunkOptions {
            chunk_dims: Some(vec![1]),
            ..Default::default()
        };
        let maxshape = max_extent.map(|extent| vec![extent]);
        let built = crate::chunked_write::build_chunked_data_at_ext(
            &raw,
            &[elements],
            basic_chunk_context(&[1], 8),
            &options,
            data_address,
            maxshape.as_deref(),
            FillPattern::ZERO,
        )
        .unwrap();
        let mut file_data = vec![0u8; 0x1000];
        file_data.extend_from_slice(&built.data_bytes);
        let layout = DataLayout::decode_frame(&built.layout_message, crate::file_writer::WIDTHS)
            .unwrap()
            .into_layout();
        let dataspace = Dataspace::simple(vec![elements], maxshape).unwrap();
        assert_eq!(
            assert_chunked_streams_match(&file_data, &layout, &dataspace, &make_f64_type(), None),
            raw
        );
    }

    fn indexed_chunk(address: u64) -> ChunkRecord {
        ChunkRecord {
            address: RelativeAddress::new(address),
            stored_size: 8,
            filter_mask: 0,
        }
    }

    fn array_index(
        kind: ChunkArrayKind,
        chunks: &[ChunkRecord],
        slot_of: &[u64],
        slots: u64,
        chunk_bytes: u64,
    ) -> (ChunkIndexLayout, Vec<u8>) {
        let slots = hdf5_pure_format::__private::IndexSlots::new(chunks, slot_of, slots).unwrap();
        let address = RelativeAddress::new(0);
        match kind {
            ChunkArrayKind::FixedArray => (
                ChunkIndexLayout::FixedArray {
                    address: Some(address),
                },
                hdf5_pure_format::__private::build_fixed_array_at(
                    &slots,
                    chunk_bytes,
                    OffsetWidth::Eight,
                    LengthWidth::Eight,
                    false,
                    address,
                )
                .unwrap(),
            ),
            ChunkArrayKind::ExtensibleArray => (
                ChunkIndexLayout::ExtensibleArray {
                    creation: ExtensibleArrayCreationParameters::canonical(),
                    address: Some(address),
                },
                hdf5_pure_format::__private::build_extensible_array_at(
                    &slots,
                    chunk_bytes,
                    OffsetWidth::Eight,
                    LengthWidth::Eight,
                    false,
                    address,
                )
                .unwrap(),
            ),
        }
    }

    #[cfg(feature = "std")]
    #[derive(Clone, Copy)]
    enum ArrayMetadataBackend {
        Borrowed,
        CachedOwned,
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::zero_base(0, 0)]
    #[case::userblock(512, 512)]
    #[case::forward_relocated(0, 512)]
    #[case::backward_relocated(512, 0)]
    fn array_dispatch_uses_stored_metadata_and_preserves_physical_owners(
        #[case] encoded_base: u64,
        #[case] effective_base: u64,
        #[values(ChunkArrayKind::FixedArray, ChunkArrayKind::ExtensibleArray)] kind: ChunkArrayKind,
        #[values(ArrayMetadataBackend::Borrowed, ArrayMetadataBackend::CachedOwned)]
        backend: ArrayMetadataBackend,
    ) {
        struct Observed<'a> {
            inner: &'a dyn Source,
            requests: RefCell<Vec<(u64, FileRange, bool)>>,
        }
        impl Source for Observed<'_> {
            fn len(&self) -> u64 {
                self.inner.len()
            }
            fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
                self.inner.read_at(offset, bytes)
            }
            fn metadata_origin(&self) -> Result<u64, FormatError> {
                self.inner.metadata_origin()
            }
            fn read_metadata(
                &self,
                offset: u64,
                len: usize,
            ) -> Result<MetadataBytes<'_>, FormatError> {
                let bytes = self.inner.read_metadata(offset, len)?;
                self.requests
                    .borrow_mut()
                    .push((offset, bytes.range(), bytes.shared().is_none()));
                Ok(bytes)
            }
            fn metadata_cache_stats(&self) -> Option<source::MetadataCacheStats> {
                self.inner.metadata_cache_stats()
            }
            fn reset_metadata_cache_stats(&self) {
                self.inner.reset_metadata_cache_stats();
            }
        }
        let records = [indexed_chunk(1024), indexed_chunk(1032)];
        let (index, array) = array_index(kind, &records, &[0, 1], 2, 8);
        let mut image = vec![0; usize::try_from(effective_base).unwrap()];
        image.extend_from_slice(&array);
        let borrowed = MetadataFrame::new(PhysicalAddress::new(1 << 40), &image).unwrap();
        let owned = ReadSeekSource::new(Cursor::new(&image)).unwrap();
        let (physical, origin): (&dyn Source, u64) = match backend {
            ArrayMetadataBackend::Borrowed => (&borrowed, 1 << 40),
            ArrayMetadataBackend::CachedOwned => (&owned, 0),
        };
        let cache = MetadataCachingSource::new(physical, MetadataCacheConfig::new(4096));
        let context = ImageBounds::reconcile(
            BaseAddress::new(encoded_base),
            encoded_base + array.len().to_u64(),
            effective_base,
        )
        .unwrap();
        let observed = Observed {
            inner: &cache,
            requests: RefCell::new(Vec::new()),
        };
        let stored = source::stored_view(&observed, context.address_map());
        let dataspace = Dataspace::simple(
            vec![2],
            Some(vec![match kind {
                ChunkArrayKind::FixedArray => MaxExtent::fixed(2).unwrap(),
                ChunkArrayKind::ExtensibleArray => MaxExtent::unlimited(),
            }]),
        )
        .unwrap();
        let expected = records
            .iter()
            .enumerate()
            .map(|(offset, record)| ChunkInfo {
                chunk_size: StoredChunkSize::v4(8),
                filter_mask: 0,
                offsets: vec![offset.to_u64()],
                address: record.address,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            chunk_index::collect_chunks_for_layout(
                &stored,
                index,
                &[1, 8],
                &dataspace,
                8,
                FORMAT_WIDTHS,
            )
            .unwrap(),
            expected,
        );
        let first = cache.metadata_cache_stats().unwrap();
        assert_eq!(
            chunk_index::collect_chunks_for_layout(
                &stored,
                index,
                &[1, 8],
                &dataspace,
                8,
                FORMAT_WIDTHS,
            )
            .unwrap(),
            expected,
        );
        let requests = observed.requests.into_inner();
        assert_eq!(requests.first().unwrap().0, effective_base);
        let expected_requests = requests
            .iter()
            .map(|(offset, range, _)| {
                (
                    *offset,
                    FileRange::new(PhysicalAddress::new(origin + offset), range.length()).unwrap(),
                    matches!(backend, ArrayMetadataBackend::Borrowed),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(requests, expected_requests);
        let second = cache.metadata_cache_stats().unwrap();
        match backend {
            ArrayMetadataBackend::Borrowed => {
                assert_eq!((second.entries(), second.bytes(), second.hits()), (0, 0, 0));
                assert!(second.misses() > first.misses());
            }
            ArrayMetadataBackend::CachedOwned => {
                assert_eq!(second.misses(), first.misses());
                assert!(second.hits() > first.hits());
            }
        }
    }

    // The Extensible Array case uses slot 2, between the dataset's chunks at grid slots 1 and 4,
    // since its walk stops at the highest slot set.
    #[rstest]
    // Chunk [2] over shape [4] is two chunks, and a maximum of [8] numbers four
    // slots, and slot 3 lies past the dataset's four elements.
    #[case::fixed_array(
        ChunkArrayKind::FixedArray,
        &[2],
        &[4],
        &[MaxExtent::fixed(8).unwrap()],
        &[0, 1, 3],
        4,
        &[vec![0], vec![2]],
    )]
    // Shape [3, 3] with [2, 2] chunks, maximum [8, unlimited]. The rotation
    // puts the unlimited dimension first, so the multipliers are [4, 1] over
    // (column, row), and slot 2 decodes to chunk row 2, past a 3-row dataset.
    #[case::extensible_array(
        ChunkArrayKind::ExtensibleArray,
        &[2, 2],
        &[3, 3],
        &[MaxExtent::fixed(8).unwrap(), MaxExtent::unlimited()],
        &[0, 1, 2],
        3,
        &[vec![0, 0], vec![2, 0]],
    )]
    fn a_chunk_at_a_slot_outside_the_dataset_is_dropped(
        #[case] kind: ChunkArrayKind,
        #[case] chunk_dims: &[u64],
        #[case] dims: &[u64],
        #[case] max_dims: &[MaxExtent],
        #[case] slot_of: &[u64],
        #[case] slots: u64,
        #[case] offsets: &[Vec<u64>],
    ) {
        let chunks = [
            indexed_chunk(0x1000),
            indexed_chunk(0x2000),
            indexed_chunk(0x3000),
        ];
        let chunk_bytes = chunk_dims.iter().product::<u64>() * 4;
        let (index, file) = array_index(kind, &chunks, slot_of, slots, chunk_bytes);
        let dataspace = Dataspace::simple(dims.to_vec(), Some(max_dims.to_vec())).unwrap();
        let chunk_dimensions: Vec<u64> = chunk_dims.iter().copied().chain([4]).collect();

        let read = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            index,
            &chunk_dimensions,
            &dataspace,
            4,
            FORMAT_WIDTHS,
        )
        .unwrap();
        let expected: Vec<ChunkInfo> = [0x1000, 0x2000]
            .into_iter()
            .zip(offsets)
            .map(|(address, offsets)| ChunkInfo {
                chunk_size: StoredChunkSize::v4(chunk_bytes),
                filter_mask: 0,
                offsets: offsets.clone(),
                address: RelativeAddress::new(address),
            })
            .collect();
        assert_eq!(read, expected);
    }

    // `fuzz_targets/parse_file.rs` reaches this path with a crafted dataspace.
    #[test]
    fn a_dimension_of_no_chunks_is_an_error() {
        let (index, file) = array_index(
            ChunkArrayKind::ExtensibleArray,
            &[indexed_chunk(0x1000)],
            &[0],
            1,
            16,
        );
        let dataspace = Dataspace::simple(
            vec![3, 0],
            Some(vec![MaxExtent::unlimited(), MaxExtent::fixed(0).unwrap()]),
        )
        .unwrap();

        let err = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            index,
            &[2, 2, 4],
            &dataspace,
            4,
            FORMAT_WIDTHS,
        )
        .unwrap_err();
        let FormatError::ChunkedReadError(message) = &err else {
            panic!("expected ChunkedReadError, got {err:?}");
        };
        assert_eq!(
            message,
            "this chunked dataset has a dimension of no chunks at all, so its chunk index \
             numbers nothing; a slot in it cannot be resolved"
        );
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    #[test]
    fn read_1d_two_chunks_with_deflate() {
        use hdf5_pure_filter::__private::FILTER_DEFLATE;

        let elem_size = 8usize;
        let ndims = 2;
        let chunk_elems = 10usize;
        let total = 20usize;

        let pipeline = FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: FILTER_DEFLATE,
                name: None,
                flags: 0,
                client_data: vec![6],
            }],
        )
        .unwrap();

        let values: Vec<f64> = (0..total).map(|i| i as f64).collect();
        let mut file_data = vec![0u8; 0x10000];
        let mut chunk_infos = Vec::new();
        let mut data_offset = 0x2000usize;

        for chunk_idx in 0..2 {
            let start = chunk_idx * chunk_elems;
            let mut chunk_bytes = Vec::new();
            for value in &values[start..start + chunk_elems] {
                chunk_bytes.extend_from_slice(&value.to_le_bytes());
            }
            let dims_u64 = [chunk_elems as u64];
            let ctx = basic_chunk_context(&dims_u64, elem_size as u32);
            let compressed = compress_chunk(&chunk_bytes, &pipeline, ctx).unwrap();

            file_data[data_offset..data_offset + compressed.len()].copy_from_slice(&compressed);

            chunk_infos.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(compressed.len() as u32),
                filter_mask: 0,
                offsets: vec![start as u64, 0],
                address: RelativeAddress::new(data_offset as u64),
            });

            data_offset += compressed.len() + 16; // some padding
        }

        let btree = build_chunk_btree_leaf(&chunk_infos, ndims, WIDTHS);
        let btree_addr = 0x100usize;
        file_data[btree_addr..btree_addr + btree.len()].copy_from_slice(&btree);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_elems as u64, elem_size as u64],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(btree_addr as u64)),
            },
        };
        let dataspace = Dataspace::simple(vec![total as u64], None).unwrap();
        let datatype = make_f64_type();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::parse(
                &layout,
                &dataspace,
                &datatype,
                Some(&pipeline),
                FillPattern::ZERO,
            )
            .unwrap(),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();

        for i in 0..total {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, i as f64, "mismatch at index {i}");
        }

        // The streaming reader must reproduce the same decompressed bytes.
        assert_chunked_streams_match(&file_data, &layout, &dataspace, &datatype, Some(&pipeline));
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    #[test]
    fn filtered_btree_v2_reads_match_buffered_and_bounded_sources() {
        use hdf5_pure_filter::__private::FILTER_DEFLATE;

        let pipeline = FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: FILTER_DEFLATE,
                name: None,
                flags: 0,
                client_data: vec![6],
            }],
        )
        .unwrap();
        let datatype = make_f64_type();
        let dataspace = btree_v2_dataspace(&[4, 4]);
        let chunk_dims = [2u64, 2u64];
        let fixed_chunk_size = 2 * 2 * 8;
        let values = (0..16).map(f64::from).collect::<Vec<_>>();
        let raw: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        let mut file_data = vec![0u8; 0x3000];
        let mut records = Vec::new();
        let mut data_address = 0x2000usize;
        for chunk_row in 0..2usize {
            for chunk_col in 0..2usize {
                let mut chunk = Vec::new();
                for row in 0..2usize {
                    let first = (chunk_row * 2 + row) * 4 + chunk_col * 2;
                    for value in &values[first..first + 2] {
                        chunk.extend_from_slice(&value.to_le_bytes());
                    }
                }
                let compressed =
                    compress_chunk(&chunk, &pipeline, basic_chunk_context(&chunk_dims, 8)).unwrap();
                file_data[data_address..data_address + compressed.len()]
                    .copy_from_slice(&compressed);
                records.push(btree_v2_chunk_record(
                    hdf5_pure_format::__private::BTREE_V2_FILTERED_CHUNK,
                    u64::try_from(data_address).unwrap(),
                    &[
                        u64::try_from(chunk_row).unwrap(),
                        u64::try_from(chunk_col).unwrap(),
                    ],
                    Some((u64::try_from(compressed.len()).unwrap(), 0)),
                    fixed_chunk_size,
                    Widths::EIGHT,
                ));
                data_address += compressed.len() + 16;
            }
        }

        let header_address = 0x100usize;
        let root_address = 0x400usize;
        let leaf = btree_v2::leaf(
            hdf5_pure_format::__private::BTREE_V2_FILTERED_CHUNK,
            &records,
        );
        let header = btree_v2::Header::new(
            hdf5_pure_format::__private::BTREE_V2_FILTERED_CHUNK,
            u16::try_from(records[0].len()).unwrap(),
            u64::try_from(root_address).unwrap(),
            u16::try_from(records.len()).unwrap(),
        )
        .build(Widths::EIGHT);
        file_data[header_address..header_address + header.len()].copy_from_slice(&header);
        file_data[root_address..root_address + leaf.len()].copy_from_slice(&leaf);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 8],
            index: ChunkIndexLayout::BTreeV2 {
                address: Some(RelativeAddress::new(u64::try_from(header_address).unwrap())),
            },
        };
        assert_eq!(
            assert_chunked_streams_match(
                &file_data,
                &layout,
                &dataspace,
                &datatype,
                Some(&pipeline),
            ),
            raw
        );
    }

    #[rstest]
    #[case::edge_without_skip_flag(ChunkedLayoutFlags::NONE, &[4, 4, 0], ChunkFiltering::Filtered { filter_mask: 3 })]
    #[case::interior_with_skip_flag(
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        &[0, 0, 0],
        ChunkFiltering::Filtered { filter_mask: 3 }
    )]
    #[case::row_edge(
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        &[4, 0, 0],
        ChunkFiltering::Unfiltered
    )]
    #[case::column_edge(
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        &[0, 4, 0],
        ChunkFiltering::Unfiltered
    )]
    #[case::corner_edge(
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
        &[4, 4, 0],
        ChunkFiltering::Unfiltered
    )]
    // 4x4 chunks over a 6x6 dataset: a chunk at offset 4 in either dimension
    // extends past the extent.
    fn the_flag_and_the_chunk_geometry_decide_the_filtering(
        #[case] flags: ChunkedLayoutFlags,
        #[case] offsets: &[u64],
        #[case] expected: ChunkFiltering,
    ) {
        let chunk = ChunkInfo {
            chunk_size: StoredChunkSize::btree_v1(128),
            filter_mask: 3,
            offsets: offsets.to_vec(),
            address: RelativeAddress::new(0x1000),
        };
        assert_eq!(
            ChunkFiltering::for_chunk(flags, &[4, 4], &[6, 6], &chunk),
            expected
        );
    }

    /// Writes a shuffled one-dimensional dataset and overwrites its partial
    /// edge chunk with the unfiltered element bytes, as a library writing under
    /// `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS` stores that chunk.
    fn file_with_an_unfiltered_partial_edge_chunk(
        values: &[f64],
        chunk_elems: u64,
    ) -> (Vec<u8>, DataLayout, Dataspace, FilterPipeline) {
        use crate::chunked_write;
        use crate::chunked_write::{ChunkOptions, FilterKind};

        let elem_size = size_of::<f64>();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [values.len() as u64];
        let mut options = ChunkOptions {
            chunk_dims: Some(vec![chunk_elems]),
            ..ChunkOptions::default()
        };
        options.set_filter(FilterKind::Shuffle);
        let data_address = RelativeAddress::new(0x1000);
        let written = chunked_write::build_chunked_data_at_ext(
            &raw,
            &shape,
            basic_chunk_context(&[chunk_elems], elem_size as u32),
            &options,
            data_address,
            None,
            FillPattern::ZERO,
        )
        .unwrap();

        let base = data_address.get() as usize;
        let mut file_data = vec![0u8; base + written.data_bytes.len()];
        file_data[base..].copy_from_slice(&written.data_bytes);

        let written_layout =
            DataLayout::decode_frame(&written.layout_message, crate::file_writer::WIDTHS)
                .unwrap()
                .into_layout();
        let DataLayout::Chunked {
            chunk_dimensions,
            index,
            ..
        } = written_layout
        else {
            panic!("the chunked writer emitted {written_layout:?}");
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();

        for chunk in chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file_data)),
            index,
            &chunk_dimensions,
            &dataspace,
            elem_size as u64,
            FORMAT_WIDTHS,
        )
        .unwrap()
        {
            let offset = chunk.offsets[0];
            if offset + chunk_elems <= shape[0] {
                continue;
            }
            let unfiltered: Vec<u8> = (offset..offset + chunk_elems)
                .flat_map(|i| values.get(i as usize).copied().unwrap_or(0.0).to_le_bytes())
                .collect();
            assert_eq!(
                chunk.chunk_size.get() as usize,
                unfiltered.len(),
                "shuffle keeps a chunk's stored length"
            );
            let at = chunk.address.get() as usize;
            file_data[at..at + unfiltered.len()].copy_from_slice(&unfiltered);
        }

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
            chunk_dimensions,
            index,
        };
        let pipeline =
            FilterPipeline::decode_frame(&written.pipeline_message.unwrap(), ()).unwrap();
        (file_data, layout, dataspace, pipeline)
    }

    #[test]
    fn an_unfiltered_partial_edge_chunk_decodes_through_every_reader() {
        let values: Vec<f64> = (0..10).map(f64::from).collect();
        let (file_data, layout, dataspace, pipeline) =
            file_with_an_unfiltered_partial_edge_chunk(&values, 4);
        let datatype = make_f64_type();
        let spec = RawReadSpec::parse(
            &layout,
            &dataspace,
            &datatype,
            Some(&pipeline),
            FillPattern::ZERO,
        )
        .unwrap();
        let source = BytesSource::new(&file_data);
        let decoded = |bytes: Vec<u8>| -> Vec<f64> {
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect()
        };

        assert_eq!(
            decoded(
                read_chunked_data_from_source(
                    &source::zero_base_source(&source),
                    &spec,
                    FORMAT_WIDTHS
                )
                .unwrap()
            ),
            values
        );
        assert_eq!(
            decoded(
                read_chunked_data_cached(
                    source::zero_base_bytes(&file_data),
                    &spec,
                    FORMAT_WIDTHS,
                    &ChunkCache::new()
                )
                .unwrap()
            ),
            values
        );
        assert_eq!(
            decoded(
                read_chunked_data_cached_from_source(
                    &source::zero_base_source(&source),
                    &spec,
                    FORMAT_WIDTHS,
                    &ChunkCache::new(),
                )
                .unwrap()
            ),
            values
        );
        let rows = read_chunked_rows_from_source(
            &source::zero_base_source(&source),
            &spec,
            FORMAT_WIDTHS,
            &ChunkCache::new(),
            CachePass::LRU,
            8,
            2,
        )
        .unwrap()
        .unwrap();
        assert_eq!(decoded(rows), values[8..].to_vec());
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    #[test]
    fn an_unfiltered_partial_edge_chunk_skips_the_deflate_decoder() {
        use hdf5_pure_filter::__private::FILTER_DEFLATE;

        let pipeline = FilterPipeline::new(
            FILTER_PIPELINE_VERSION,
            vec![FilterDescription {
                filter_id: FILTER_DEFLATE,
                name: None,
                flags: 0,
                client_data: vec![6],
            }],
        )
        .unwrap();
        let stored: Vec<u8> = (0..32u8).collect();
        let ctx = basic_chunk_context(&[4], 8);
        let mut scratch = FilterScratch::new();

        let decoded = read_execution::decode_chunk(
            &mut scratch,
            Cow::Borrowed(&stored),
            Some(&pipeline),
            ctx,
            ChunkFiltering::Unfiltered,
        )
        .unwrap();
        assert_eq!(decoded.as_ref(), stored);

        let err = read_execution::decode_chunk(
            &mut scratch,
            Cow::Borrowed(&stored),
            Some(&pipeline),
            ctx,
            ChunkFiltering::Filtered { filter_mask: 0 },
        )
        .unwrap_err();
        let FormatError::FilterError(reason) = &err else {
            panic!("expected FilterError, got {err:?}");
        };
        assert!(
            DEFLATE_HEADER_ERRORS.contains(&reason.as_str()),
            "{reason:?}"
        );
    }

    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    const DEFLATE_HEADER_ERRORS: [&str; 2] = [
        "deflate: deflate decompression error",
        "deflate: deflate decompression error: incorrect header check",
    ];

    #[test]
    fn read_2d_four_chunks() {
        // 4x6 dataset with chunk size 2x3 => 4 chunks
        let elem_size = 4usize; // f32
        let ndims = 3; // rank(2) + 1
        let ds_dims = [4usize, 6];
        let chunk_dims = [2usize, 3];

        let values: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let mut file_data = vec![0u8; 0x10000];
        let mut chunk_infos = Vec::new();
        let mut data_offset = 0x2000usize;

        // Generate chunks: (0,0), (0,3), (2,0), (2,3)
        for row_start in (0..ds_dims[0]).step_by(chunk_dims[0]) {
            for col_start in (0..ds_dims[1]).step_by(chunk_dims[1]) {
                let mut chunk_bytes = Vec::new();
                for r in 0..chunk_dims[0] {
                    for c in 0..chunk_dims[1] {
                        let gr = row_start + r;
                        let gc = col_start + c;
                        let val = if gr < ds_dims[0] && gc < ds_dims[1] {
                            values[gr * ds_dims[1] + gc]
                        } else {
                            0.0
                        };
                        chunk_bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }

                let chunk_size = chunk_bytes.len();
                file_data[data_offset..data_offset + chunk_size].copy_from_slice(&chunk_bytes);

                chunk_infos.push(ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(chunk_size as u32),
                    filter_mask: 0,
                    offsets: vec![row_start as u64, col_start as u64, 0],
                    address: RelativeAddress::new(data_offset as u64),
                });

                data_offset += chunk_size + 8;
            }
        }

        let btree = build_chunk_btree_leaf(&chunk_infos, ndims, WIDTHS);
        let btree_addr = 0x100usize;
        file_data[btree_addr..btree_addr + btree.len()].copy_from_slice(&btree);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_dims[0] as u64, chunk_dims[1] as u64, elem_size as u64],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(btree_addr as u64)),
            },
        };
        let dataspace =
            Dataspace::simple(vec![ds_dims[0] as u64, ds_dims[1] as u64], None).unwrap();
        let datatype = make_f32_type();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();
        assert_eq!(raw.len(), 24 * 4);

        for i in 0..24 {
            let val = f32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(val, i as f32, "mismatch at element {i}");
        }

        assert_chunked_streams_match(&file_data, &layout, &dataspace, &datatype, None);
    }

    #[test]
    fn wrong_node_type_error() {
        // Build a type-0 B-tree and try to collect chunk info
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TREE");
        buf.push(0); // type 0, not 1
        buf.push(0);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&[0xFF; 16]); // siblings
        // final key
        buf.extend_from_slice(&[0u8; 24]);

        let mut file_data = vec![0u8; 512];
        file_data[..buf.len()].copy_from_slice(&buf);

        let err = chunk_index::collect_chunk_info_from_slice(
            &file_data,
            RelativeAddress::new(0),
            2,
            OffsetWidth::Eight,
        )
        .unwrap_err();
        assert_eq!(err, FormatError::InvalidBTreeNodeType(0));
    }

    // --- V4 single chunk synthetic test ---

    #[test]
    fn read_v4_single_chunk_synthetic() {
        // Build a synthetic v4 single chunk dataset (no filters)
        let values: Vec<f64> = vec![10.0, 20.0, 30.0];
        let elem_size = 8usize;
        let chunk_elems = 3usize;

        let mut file_data = vec![0u8; 0x2000];
        let data_addr = 0x1000usize;
        for (i, &v) in values.iter().enumerate() {
            file_data[data_addr + i * elem_size..data_addr + (i + 1) * elem_size]
                .copy_from_slice(&v.to_le_bytes());
        }

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_elems as u64, elem_size as u64],
            index: ChunkIndexLayout::SingleChunk {
                filtered: None,
                address: Some(RelativeAddress::new(data_addr as u64)),
            },
        };
        let dataspace = Dataspace::simple(vec![3], None).unwrap();
        let datatype = make_f64_type();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
        )
        .unwrap();
        assert_eq!(raw.len(), 24);
        for i in 0..3 {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, values[i]);
        }
    }

    // --- Cached read tests ---

    use crate::chunk_cache::ChunkCacheConfig;

    #[test]
    fn cached_read_populates_index_and_returns_correct_data() {
        let values: Vec<f64> = (0..20).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let datatype = make_f64_type();
        let cache = ChunkCache::new();

        assert!(!cache.stats().index_loaded());
        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &cache,
        )
        .unwrap();
        assert!(cache.stats().index_loaded());
        assert_eq!(raw.len(), 20 * 8);
        for i in 0..20 {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, i as f64);
        }
    }

    #[test]
    fn cached_read_second_call_uses_cache() {
        let values: Vec<f64> = (0..20).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let datatype = make_f64_type();
        let cache = ChunkCache::new();

        // First read populates index + decompressed cache.
        let raw1 = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &cache,
        )
        .unwrap();
        assert!(cache.stats().index_loaded());
        assert!(cache.stats().cached_chunks() > 0);

        // Second read should hit the decompressed cache.
        let raw2 = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &cache,
        )
        .unwrap();
        assert_eq!(raw1, raw2);
    }

    #[test]
    fn cached_read_with_partial_last_chunk() {
        let values: Vec<f64> = (0..25).map(f64::from).collect();
        let (file_data, layout, dataspace) = build_1d_chunked_file(&values, 10);
        let datatype = make_f64_type();
        let cache = ChunkCache::new();

        let raw = read_chunked_data_cached(
            source::zero_base_bytes(&file_data),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &cache,
        )
        .unwrap();
        assert_eq!(raw.len(), 25 * 8);
        for i in 0..25 {
            let val = f64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
            assert_eq!(val, i as f64, "mismatch at index {i}");
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum GridIndex {
        BTreeV1,
        ExtensibleArray,
        FixedArray,
        Implicit,
    }

    /// Returns the little-endian bytes of the values in `rows` and `columns` of the grid dataset,
    /// in row-major order.
    fn grid_bytes(rows: Range<u64>, columns: Range<u64>) -> Vec<u8> {
        rows.flat_map(|row| columns.clone().map(move |column| grid_value(row, column)))
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    /// Returns the value at `row` and `column` of the grid dataset, its row-major position.
    fn grid_value(row: u64, column: u64) -> f32 {
        let [_, columns] = GRID_DIMS;
        (row * columns + column) as f32
    }

    /// Builds a file image of a `GRID_DIMS` dataset of `f32` in `GRID_CHUNK` chunks under the
    /// `kind` index, and returns it with the dataset's layout and dataspace.
    ///
    /// The chunks are stored in the reverse of index order, except under the implicit index, whose
    /// order fixes their addresses.
    fn indexed_grid_file(kind: GridIndex) -> (Vec<u8>, DataLayout, Dataspace) {
        let dataspace = Dataspace::simple(
            GRID_DIMS.to_vec(),
            match kind {
                GridIndex::ExtensibleArray => Some(vec![
                    MaxExtent::unlimited(),
                    MaxExtent::fixed(GRID_DIMS[1]).unwrap(),
                ]),
                GridIndex::BTreeV1 | GridIndex::FixedArray | GridIndex::Implicit => None,
            },
        )
        .unwrap();
        let order = match kind {
            GridIndex::ExtensibleArray => GridOrder::UnlimitedFirst,
            GridIndex::BTreeV1 | GridIndex::FixedArray | GridIndex::Implicit => GridOrder::RowMajor,
        };
        let slots: Vec<_> = ChunkGrid::new(
            &GRID_CHUNK,
            dataspace.dimensions(),
            dataspace.max_dimensions(),
            order,
        )
        .unwrap()
        .slots_in_extent()
        .unwrap()
        .collect();
        let address = |position: usize| match kind {
            GridIndex::Implicit => GRID_DATA + position as u64 * GRID_CHUNK_BYTES,
            GridIndex::BTreeV1 | GridIndex::ExtensibleArray | GridIndex::FixedArray => {
                GRID_DATA + (slots.len() - 1 - position) as u64 * GRID_CHUNK_BYTES
            }
        };
        let mut file = vec![0u8; (GRID_DATA + slots.len() as u64 * GRID_CHUNK_BYTES) as usize];
        for (position, slot) in slots.iter().enumerate() {
            let [row, column] = slot.offsets[..] else {
                panic!("a grid chunk has two offsets, not {:?}", slot.offsets);
            };
            let payload: Vec<u8> = (row..row + GRID_CHUNK[0])
                .flat_map(|row| {
                    (column..column + GRID_CHUNK[1]).map(move |column| {
                        if row < GRID_DIMS[0] && column < GRID_DIMS[1] {
                            grid_value(row, column)
                        } else {
                            0.0
                        }
                    })
                })
                .flat_map(f32::to_le_bytes)
                .collect();
            let at = address(position) as usize;
            file[at..at + payload.len()].copy_from_slice(&payload);
        }
        let (index, index_bytes) = match kind {
            GridIndex::BTreeV1 => {
                let chunks: Vec<_> = slots
                    .iter()
                    .enumerate()
                    .map(|(position, slot)| ChunkInfo {
                        chunk_size: StoredChunkSize::btree_v1(GRID_CHUNK_BYTES as u32),
                        filter_mask: 0,
                        offsets: slot.offsets.clone(),
                        address: RelativeAddress::new(address(position)),
                    })
                    .collect();
                (
                    ChunkIndexLayout::BTreeV1 {
                        address: Some(RelativeAddress::new(0)),
                    },
                    build_chunk_btree_leaf(&chunks, 3, WIDTHS),
                )
            }
            GridIndex::ExtensibleArray | GridIndex::FixedArray => {
                let records: Vec<_> = (0..slots.len())
                    .map(|position| ChunkRecord {
                        address: RelativeAddress::new(address(position)),
                        stored_size: GRID_CHUNK_BYTES,
                        filter_mask: 0,
                    })
                    .collect();
                let slot_of: Vec<_> = slots.iter().map(|slot| slot.slot).collect();
                let array = match kind {
                    GridIndex::ExtensibleArray => ChunkArrayKind::ExtensibleArray,
                    GridIndex::BTreeV1 | GridIndex::FixedArray | GridIndex::Implicit => {
                        ChunkArrayKind::FixedArray
                    }
                };
                array_index(
                    array,
                    &records,
                    &slot_of,
                    slots.len() as u64,
                    GRID_CHUNK_BYTES,
                )
            }
            GridIndex::Implicit => (
                ChunkIndexLayout::Implicit {
                    address: Some(RelativeAddress::new(GRID_DATA)),
                },
                Vec::new(),
            ),
        };
        assert!(index_bytes.len() as u64 <= GRID_DATA, "{kind:?}");
        file[..index_bytes.len()].copy_from_slice(&index_bytes);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: GRID_CHUNK.iter().copied().chain([4]).collect(),
            index,
        };
        (file, layout, dataspace)
    }

    #[rstest]
    fn reads_through_a_retained_or_a_dropped_index_return_the_same_bytes(
        #[values(
            GridIndex::BTreeV1,
            GridIndex::ExtensibleArray,
            GridIndex::FixedArray,
            GridIndex::Implicit
        )]
        kind: GridIndex,
        #[values(false, true)] index_cache: bool,
    ) {
        let (file, layout, dataspace) = indexed_grid_file(kind);
        let datatype = make_f32_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let source = BytesSource::new(&file);
        let region = ReadRegion::parse(&spec, &[1, 1], &[4, 3]).unwrap();
        let config = ChunkCacheConfig::disabled().with_index_cache(index_cache);
        let (buffered, streaming, windowed) = (
            ChunkCache::with_config(config),
            ChunkCache::with_config(config),
            ChunkCache::with_config(config),
        );
        let whole = grid_bytes(0..6, 0..5);
        let window = grid_bytes(1..5, 1..4);
        let read = || {
            assert_eq!(
                read_chunked_data_cached(
                    source::zero_base_bytes(&file),
                    &spec,
                    FORMAT_WIDTHS,
                    &buffered
                )
                .unwrap(),
                whole
            );
            assert_eq!(
                read_chunked_data_cached_from_source(
                    &source::zero_base_source(&source),
                    &spec,
                    FORMAT_WIDTHS,
                    &streaming
                )
                .unwrap(),
                whole
            );
            assert_eq!(
                read_chunked_region_from_source(
                    &source::zero_base_source(&source),
                    &region,
                    FORMAT_WIDTHS,
                    &windowed,
                    CachePass::LRU
                )
                .unwrap(),
                window
            );
        };

        read();
        read();

        assert_eq!(buffered.stats().index_loaded(), index_cache);
        assert_eq!(streaming.stats().index_loaded(), index_cache);
        assert_eq!(windowed.stats().index_loaded(), index_cache);
    }

    #[rstest]
    fn both_collectors_list_the_chunks_of_the_grid_in_index_order(
        #[values(
            GridIndex::BTreeV1,
            GridIndex::ExtensibleArray,
            GridIndex::FixedArray,
            GridIndex::Implicit
        )]
        kind: GridIndex,
    ) {
        let (file, layout, dataspace) = indexed_grid_file(kind);
        let DataLayout::Chunked {
            chunk_dimensions,
            index,
            ..
        } = &layout
        else {
            panic!("the grid dataset is chunked, not {layout:?}");
        };
        // `indexed_grid_file` stores the chunks in the reverse of index order, except under the
        // Implicit index.
        let origins = [
            [0, 0],
            [0, 2],
            [0, 4],
            [2, 0],
            [2, 2],
            [2, 4],
            [4, 0],
            [4, 2],
            [4, 4],
        ];
        let expected: Vec<_> = origins
            .iter()
            .zip(0u64..)
            .map(|(origin, position)| match kind {
                GridIndex::BTreeV1 => ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(GRID_CHUNK_BYTES as u32),
                    filter_mask: 0,
                    offsets: origin.iter().copied().chain([0]).collect(),
                    address: RelativeAddress::new(GRID_DATA + (8 - position) * GRID_CHUNK_BYTES),
                },
                GridIndex::ExtensibleArray | GridIndex::FixedArray => ChunkInfo {
                    chunk_size: StoredChunkSize::v4(GRID_CHUNK_BYTES),
                    filter_mask: 0,
                    offsets: origin.to_vec(),
                    address: RelativeAddress::new(GRID_DATA + (8 - position) * GRID_CHUNK_BYTES),
                },
                GridIndex::Implicit => ChunkInfo {
                    chunk_size: StoredChunkSize::v4(GRID_CHUNK_BYTES),
                    filter_mask: 0,
                    offsets: origin.to_vec(),
                    address: RelativeAddress::new(GRID_DATA + position * GRID_CHUNK_BYTES),
                },
            })
            .collect();

        let buffered = chunk_index::collect_resident_chunks_for_layout(
            source::zero_base_bytes(&file),
            *index,
            chunk_dimensions,
            &dataspace,
            4,
            FORMAT_WIDTHS,
        )
        .unwrap();
        let streamed = chunk_index::collect_chunks_for_layout(
            &source::zero_base_source(&BytesSource::new(&file)),
            *index,
            chunk_dimensions,
            &dataspace,
            4,
            FORMAT_WIDTHS,
        )
        .unwrap();

        assert_eq!(buffered, expected);
        assert_eq!(streamed, expected);
    }

    #[rstest]
    #[case::interior(&[1, 1], &[4, 3], 6)]
    #[case::one_chunk(&[2, 0], &[2, 2], 1)]
    #[case::partial_edge_chunk(&[5, 4], &[1, 1], 1)]
    #[case::whole(&[0, 0], &[6, 5], 9)]
    fn a_windowed_read_looks_up_only_the_chunks_it_intersects(
        #[values(
            GridIndex::BTreeV1,
            GridIndex::ExtensibleArray,
            GridIndex::FixedArray,
            GridIndex::Implicit
        )]
        kind: GridIndex,
        #[case] start: &[u64],
        #[case] count: &[u64],
        #[case] intersected: u64,
    ) {
        let (file, layout, dataspace) = indexed_grid_file(kind);
        let datatype = make_f32_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, start, count).unwrap();
        let cache = ChunkCache::with_config(ChunkCacheConfig::new().with_max_slots(64));

        let read = read_chunked_region_from_source(
            &source::zero_base_source(&BytesSource::new(&file)),
            &region,
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
        )
        .unwrap();

        assert_eq!(
            read,
            grid_bytes(start[0]..start[0] + count[0], start[1]..start[1] + count[1])
        );
        let stats = cache.stats();
        assert_eq!(stats.lookups(), intersected);
        assert_eq!(stats.cached_chunks() as u64, intersected);
    }

    const GRID_DIMS: [u64; 2] = [6, 5];

    const GRID_CHUNK: [u64; 2] = [2, 2];

    const GRID_CHUNK_BYTES: u64 = 16;

    /// The lowest chunk address of the grid dataset, after the bytes of its index.
    const GRID_DATA: u64 = 0x1000;

    // --- Windowed row-read guards (`read_chunked_rows_from_source`) ---

    /// A rank-0 (scalar) chunked layout leaves `chunk_dims` empty. The windowed
    /// reader returns `Ok(None)` without indexing `chunk_dims[0]`.
    /// Only a crafted file reaches this (valid chunked layouts are rank
    /// >= 1), and the reader parses untrusted input.
    #[test]
    fn windowed_rows_rank0_chunked_falls_back() {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![8], // dimensionality 1 => rank 0
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::scalar();
        let cache = ChunkCache::new();
        let out = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(b"")),
            &RawReadSpec::plain(&layout, &dataspace, &make_f64_type()),
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
            0,
            1,
        )
        .expect("rank-0 chunked must not panic");
        assert!(
            out.is_none(),
            "rank-0 chunked should fall back to the whole reader"
        );
    }

    #[test]
    fn windowed_rows_inner_dim_product_overflow_errors() {
        let big: u64 = 1 << 22;
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![1, 2, 2, 2, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![1, big, big, big], None).unwrap();
        let cache = ChunkCache::new();
        let err = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(b"")),
            &RawReadSpec::plain(&layout, &dataspace, &make_f64_type()),
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
            0,
            1,
        )
        .expect_err("overflowing inner-dim product must error");
        assert_eq!(
            err,
            FormatError::OffsetOverflow {
                offset: 140_737_488_355_328,
                length: 4_194_304,
            },
        );
    }

    #[test]
    fn windowed_rows_huge_chunk_geometry_is_rejected() {
        // The source is empty, so the geometry error precedes a read failure.
        let big: u64 = 1 << 22;
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, big, big, big, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4, 2, 2, 2], None).unwrap();
        let cache = ChunkCache::new();
        let err = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(b"")),
            &RawReadSpec::plain(&layout, &dataspace, &make_f64_type()),
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
            0,
            1,
        )
        .expect_err("an impossible chunk geometry must error");
        assert_eq!(
            err,
            FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the reader's single-chunk allocation limit",
            )
        );
    }

    #[test]
    fn windowed_rows_unallocated_index_matches_whole_read() {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 8],
            index: ChunkIndexLayout::BTreeV1 { address: None },
        };
        let dataspace = Dataspace::simple(vec![10], None).unwrap();
        let seven = 7.0f64.to_le_bytes();
        let datatype = make_f64_type();
        for fill in [
            FillPattern::ZERO,
            FillPattern::new(FillTime::IfSet, Some(&seven), non_zero_usize(8)),
        ] {
            let cache = ChunkCache::new();
            let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
            let whole = read_chunked_data_cached_from_source(
                &source::zero_base_source(&BytesSource::new(b"")),
                &spec,
                FORMAT_WIDTHS,
                &cache,
            )
            .expect("an unallocated dataset reads as fill");
            assert_eq!(whole.len(), 80);

            let window = read_chunked_rows_from_source(
                &source::zero_base_source(&BytesSource::new(b"")),
                &spec,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
                2,
                4,
            )
            .expect("a window over an unallocated index reads as fill")
            .expect("rank-1 windows are supported");
            assert_eq!(window, whole[16..48], "the window must match those rows");

            let empty = read_chunked_rows_from_source(
                &source::zero_base_source(&BytesSource::new(b"")),
                &spec,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
                0,
                0,
            )
            .expect("empty window must still be Ok");
            assert_eq!(empty, Some(Vec::new()));
        }
    }

    #[rstest]
    #[case::leading_row(4_294_967_424, 1, 0, 1, 8)]
    #[case::row_above_u32(4_294_967_424, 1, 4_294_967_360, 1, 8)]
    #[case::zero_columns(4_294_967_297, 0, 1, 1, 0)]
    fn windowed_rows_materialize_only_the_selected_geometry(
        #[case] rows: u64,
        #[case] columns: u64,
        #[case] start: u64,
        #[case] count: u64,
        #[case] expected_bytes: usize,
    ) {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1, 8],
            index: ChunkIndexLayout::BTreeV1 { address: None },
        };
        let dataspace = Dataspace::simple(vec![rows, columns], None).unwrap();
        let seven = 7.0f64.to_le_bytes();
        let datatype = make_f64_type();
        let fill = FillPattern::new(FillTime::IfSet, Some(&seven), non_zero_usize(8));
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
        let output = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(b"")),
            &spec,
            FORMAT_WIDTHS,
            &ChunkCache::new(),
            CachePass::LRU,
            start,
            count,
        )
        .unwrap()
        .unwrap();
        assert_eq!(output, seven.repeat(expected_bytes / 8));
    }

    #[test]
    fn windowed_rows_read_an_early_chunk_in_a_large_dataspace() {
        let chunk = ChunkInfo {
            chunk_size: StoredChunkSize::BTreeV1(32),
            filter_mask: 0,
            offsets: vec![0, 0, 0],
            address: RelativeAddress::new(512),
        };
        let mut bytes = build_chunk_btree_leaf(&[chunk], 3, WIDTHS);
        bytes.resize(512, 0);
        for value in [11.0f64, 12.0, 13.0, 14.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4_294_967_424, 1], None).unwrap();
        let datatype = make_f64_type();
        let result = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(&bytes)),
            &RawReadSpec::plain(&layout, &dataspace, &datatype),
            FORMAT_WIDTHS,
            &ChunkCache::new(),
            CachePass::LRU,
            2,
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(result, 13.0f64.to_le_bytes());
    }

    #[rstest]
    #[case::above_u32_max(4_294_967_424, 4_294_967_360)]
    #[case::overflowing_chunk_end(u64::MAX - 1, u64::MAX - 3)]
    fn windowed_rows_clip_high_chunk_coordinates(#[case] extent: u64, #[case] chunk_start: u64) {
        let chunk = ChunkInfo {
            chunk_size: StoredChunkSize::BTreeV1(4),
            filter_mask: 0,
            offsets: vec![chunk_start, 0, 0],
            address: RelativeAddress::new(512),
        };
        let mut bytes = build_chunk_btree_leaf(&[chunk], 3, WIDTHS);
        bytes.resize(512, 0);
        bytes.extend_from_slice(&[11, 12, 13, 14]);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![extent, 1], None).unwrap();
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
        );
        let cache = ChunkCache::new();
        let output = read_chunked_rows_from_source(
            &source::zero_base_source(&BytesSource::new(&bytes)),
            &RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO).unwrap(),
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
            chunk_start,
            2,
        )
        .unwrap()
        .unwrap();
        assert_eq!(output, [11, 12]);
    }

    #[rstest]
    #[case::absent_index(false)]
    #[case::present_index(true)]
    fn whole_chunked_reads_return_an_empty_output_for_large_zero_element_geometry(
        #[case] allocated: bool,
        #[values(false, true)] unreadable_fill: bool,
    ) {
        let bytes = build_chunk_btree_leaf(&[], 3, WIDTHS);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: allocated.then_some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4_294_967_297, 0], None).unwrap();
        let datatype = make_f64_type();
        let fill = if unreadable_fill {
            FillPattern::UNKNOWN
        } else {
            FillPattern::ZERO
        };
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();
        let source = BytesSource::new(&bytes);
        assert_eq!(
            read_chunked_data_from_source(&source::zero_base_source(&source), &spec, FORMAT_WIDTHS)
                .unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            read_chunked_data_cached_from_source(
                &source::zero_base_source(&source),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            )
            .unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            read_chunked_data_cached(
                source::zero_base_bytes(&bytes),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            )
            .unwrap(),
            Vec::<u8>::new()
        );
    }

    #[rstest]
    #[case::rank(vec![4, 8], FormatError::ChunkedReadError("rank mismatch: dataspace has 2 dims, layout has 2 chunk dims (rank=1)".into()))]
    #[case::no_dimensions(vec![], FormatError::ChunkedReadError("chunked layout has no dimensions".into()))]
    #[case::oversized_chunk(vec![u64::MAX, 2, 8], FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit"))]
    fn empty_chunked_reads_preserve_geometry_validation(
        #[case] chunk_dimensions: Vec<u64>,
        #[case] error: FormatError,
        #[values(false, true)] allocated: bool,
    ) {
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions,
            index: ChunkIndexLayout::BTreeV1 {
                address: allocated.then_some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![0, 0], None).unwrap();
        let datatype = make_f64_type();
        let spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        let source = BytesSource::new(b"");
        let expected = if allocated {
            Err(error)
        } else {
            Ok(Vec::new())
        };
        assert_eq!(
            read_chunked_data_from_source(&source::zero_base_source(&source), &spec, FORMAT_WIDTHS),
            expected
        );
        assert_eq!(
            read_chunked_data_cached_from_source(
                &source::zero_base_source(&source),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            ),
            expected
        );
        assert_eq!(
            read_chunked_data_cached(
                source::zero_base_bytes(b""),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            ),
            expected
        );
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn whole_chunked_reads_reject_an_output_above_the_host_limit_before_reading() {
        assert_eq!(usize::BITS, 32);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1, 8],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(0)),
            },
        };
        let dataspace = Dataspace::simple(vec![4_294_967_424, 1], None).unwrap();
        let datatype = make_f64_type();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let source = BytesSource::new(b"");
        let expected = FormatError::ValueTooLargeForPlatform {
            value: 34_359_739_392,
            target: "usize",
        };
        assert_eq!(
            read_chunked_data_from_source(&source::zero_base_source(&source), &spec, FORMAT_WIDTHS)
                .unwrap_err(),
            expected
        );
        assert_eq!(
            read_chunked_data_cached_from_source(
                &source::zero_base_source(&source),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            )
            .unwrap_err(),
            expected
        );
        assert_eq!(
            read_chunked_data_cached(
                source::zero_base_bytes(b""),
                &spec,
                FORMAT_WIDTHS,
                &ChunkCache::new()
            )
            .unwrap_err(),
            expected
        );
    }

    struct RecordingBytesSource<'a> {
        bytes: &'a [u8],
        metadata_reads: RefCell<Vec<(u64, usize)>>,
        payload_reads: RefCell<Vec<(u64, usize)>>,
    }

    impl<'a> RecordingBytesSource<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self {
                bytes,
                metadata_reads: RefCell::new(Vec::new()),
                payload_reads: RefCell::new(Vec::new()),
            }
        }

        fn take_metadata_reads(&self) -> Vec<(u64, usize)> {
            core::mem::take(&mut *self.metadata_reads.borrow_mut())
        }
    }

    impl Source for RecordingBytesSource<'_> {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            self.payload_reads.borrow_mut().push((offset, buf.len()));
            let start = offset.to_usize()?;
            let end = start
                .checked_add(buf.len())
                .ok_or(FormatError::OffsetOverflow {
                    offset: start as u64,
                    length: buf.len() as u64,
                })?;
            buf.copy_from_slice(self.bytes.get(start..end).ok_or(
                FormatError::UnexpectedSourceEof {
                    expected: end as u64,
                    available: self.bytes.len() as u64,
                },
            )?);
            Ok(())
        }

        fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
            self.metadata_reads.borrow_mut().push((offset, len));
            let start = offset.to_usize()?;
            let end = start.checked_add(len).ok_or(FormatError::OffsetOverflow {
                offset: start as u64,
                length: len as u64,
            })?;
            Ok(self
                .bytes
                .get(start..end)
                .ok_or(FormatError::UnexpectedSourceEof {
                    expected: end as u64,
                    available: self.bytes.len() as u64,
                })?
                .to_vec())
        }
    }

    struct BuiltV1ChunkTree {
        image: Vec<u8>,
        root: RelativeAddress,
        leaf_addresses: Vec<u64>,
        internal_addresses: Vec<u64>,
    }

    fn build_multi_level_v1_chunk_tree_with_trailing(
        chunks: &[(&[u64], Vec<u8>, u32)],
        rank: usize,
        leaf_capacity: usize,
        internal_capacity: usize,
        base_prefix_len: usize,
        rightmost_trailing: &[u64],
    ) -> BuiltV1ChunkTree {
        let ndims = rank + 1;
        assert_eq!(rightmost_trailing.len(), ndims);
        let mut image = vec![0u8; base_prefix_len];

        let mut placed_chunks = Vec::with_capacity(chunks.len());
        for (offsets, payload, filter_mask) in chunks {
            let stored_addr = (image.len() - base_prefix_len) as u64;
            image.extend_from_slice(payload);
            let mut key_offsets = offsets.to_vec();
            key_offsets.resize(ndims, 0);
            placed_chunks.push(ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(u32::try_from(payload.len()).unwrap()),
                filter_mask: *filter_mask,
                offsets: key_offsets,
                address: RelativeAddress::new(stored_addr),
            });
        }

        let mut leaf_addresses = Vec::new();
        let mut level_nodes: Vec<(Vec<u64>, u64)> = Vec::new();
        for leaf_slice in placed_chunks.chunks(leaf_capacity) {
            let stored_addr = (image.len() - base_prefix_len) as u64;
            let leaf_bytes = build_chunk_btree_leaf(leaf_slice, ndims, WIDTHS);
            image.extend_from_slice(&leaf_bytes);
            leaf_addresses.push(stored_addr);
            level_nodes.push((leaf_slice[0].offsets.clone(), stored_addr));
        }

        let mut internal_addresses = Vec::new();
        let mut level = 1u8;
        while level_nodes.len() > 1 {
            let mut next_level = Vec::new();
            let group_count = level_nodes.len().div_ceil(internal_capacity);
            for (group_index, group) in level_nodes.chunks(internal_capacity).enumerate() {
                let mut keys: Vec<Vec<u8>> = group
                    .iter()
                    .map(|(min_key, _)| btree_v1::chunk_key(0, 0, min_key))
                    .collect();
                let trailing_offsets = if group_index + 1 < group_count {
                    level_nodes[(group_index + 1) * internal_capacity].0.clone()
                } else {
                    rightmost_trailing.to_vec()
                };
                keys.push(btree_v1::chunk_key(0, 0, &trailing_offsets));
                let children: Vec<u64> = group.iter().map(|&(_, addr)| addr).collect();
                let node_bytes =
                    btree_v1::node(btree_v1::NodeType::CHUNK, level, &keys, &children, WIDTHS);
                let stored_addr = (image.len() - base_prefix_len) as u64;
                image.extend_from_slice(&node_bytes);
                internal_addresses.push(stored_addr);
                next_level.push((group[0].0.clone(), stored_addr));
            }
            level_nodes = next_level;
            level += 1;
        }

        let root = RelativeAddress::new(level_nodes[0].1);
        BuiltV1ChunkTree {
            image,
            root,
            leaf_addresses,
            internal_addresses,
        }
    }

    fn build_multi_level_v1_chunk_tree(
        chunks: &[(&[u64], Vec<u8>, u32)],
        rank: usize,
        leaf_capacity: usize,
        internal_capacity: usize,
        base_prefix_len: usize,
    ) -> BuiltV1ChunkTree {
        let rightmost = vec![u64::MAX; rank + 1];
        build_multi_level_v1_chunk_tree_with_trailing(
            chunks,
            rank,
            leaf_capacity,
            internal_capacity,
            base_prefix_len,
            &rightmost,
        )
    }

    #[test]
    fn pruned_v1_btree_region_read_visits_minimal_leaves_for_aligned_and_unaligned_queries() {
        let shape = [16u64, 18u64];
        let chunk_dims = [2u64, 6u64];
        let mut raw_chunks = Vec::new();
        for row_origin in (0..shape[0]).step_by(chunk_dims[0] as usize) {
            for col_origin in (0..shape[1]).step_by(chunk_dims[1] as usize) {
                let mut payload = Vec::with_capacity((chunk_dims[0] * chunk_dims[1]) as usize);
                for dr in 0..chunk_dims[0] {
                    for dc in 0..chunk_dims[1] {
                        let r = row_origin + dr;
                        let c = col_origin + dc;
                        payload.push(((r * shape[1] + c) % 251) as u8);
                    }
                }
                raw_chunks.push((vec![row_origin, col_origin], payload, 0u32));
            }
        }
        let chunk_refs: Vec<(&[u64], Vec<u8>, u32)> = raw_chunks
            .iter()
            .map(|(offs, data, mask)| (offs.as_slice(), data.clone(), *mask))
            .collect();
        let tree = build_multi_level_v1_chunk_tree(&chunk_refs, 2, 1, 5, 0);
        assert_eq!(tree.leaf_addresses.len(), 24);
        assert_eq!(tree.internal_addresses.len(), 6);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![chunk_dims[0], chunk_dims[1], 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);

        let run_query = |start: &[u64], count: &[u64]| {
            let recording = RecordingBytesSource::new(&tree.image);
            let stored = source::zero_base_source(&recording);
            let cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));
            let region = ReadRegion::parse(&spec, start, count).unwrap();
            let bytes = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
            )
            .unwrap();
            assert!(!cache.stats().index_loaded());
            let metadata_offsets: BTreeSet<u64> = recording
                .take_metadata_reads()
                .into_iter()
                .map(|(offset, _)| offset)
                .collect();
            let visited_leaves: Vec<u64> = tree
                .leaf_addresses
                .iter()
                .copied()
                .filter(|addr| metadata_offsets.contains(addr))
                .collect();
            let visited_internals: Vec<u64> = tree
                .internal_addresses
                .iter()
                .copied()
                .filter(|addr| metadata_offsets.contains(addr))
                .collect();
            (bytes, visited_leaves, visited_internals)
        };

        let (aligned_bytes, aligned_leaves, aligned_internals) = run_query(&[10, 6], &[1, 1]);
        let (interior_bytes, interior_leaves, interior_internals) = run_query(&[11, 7], &[1, 1]);

        assert_eq!(aligned_bytes, vec![((10 * shape[1] + 6) % 251) as u8]);
        assert_eq!(interior_bytes, vec![((11 * shape[1] + 7) % 251) as u8]);
        assert_eq!(aligned_leaves, vec![tree.leaf_addresses[16]]);
        assert_eq!(interior_leaves, aligned_leaves);
        assert_eq!(
            aligned_internals,
            vec![tree.internal_addresses[3], tree.internal_addresses[5]]
        );
        assert_eq!(interior_internals, aligned_internals);
    }

    #[rstest]
    #[case::spatial_bound(&[6u64, 0, 0])]
    #[case::trailing_coordinate_bound(&[4u64, 4, 1])]
    fn pruned_v1_btree_region_read_includes_rightmost_chunk_under_finite_trailing_key(
        #[case] rightmost_trailing: &[u64],
    ) {
        let shape = [6u64, 6u64];
        let mut raw_chunks = Vec::new();
        for r0 in (0..shape[0]).step_by(2) {
            for c0 in (0..shape[1]).step_by(2) {
                let mut payload = Vec::with_capacity(4);
                for dr in 0..2 {
                    for dc in 0..2 {
                        payload.push(((r0 + dr) * 6 + (c0 + dc)) as u8);
                    }
                }
                raw_chunks.push((vec![r0, c0], payload, 0u32));
            }
        }
        let chunk_refs: Vec<(&[u64], Vec<u8>, u32)> = raw_chunks
            .iter()
            .map(|(offs, data, mask)| (offs.as_slice(), data.clone(), *mask))
            .collect();
        let tree = build_multi_level_v1_chunk_tree_with_trailing(
            &chunk_refs,
            2,
            1,
            3,
            0,
            rightmost_trailing,
        );
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, &[4, 4], &[2, 2]).unwrap();

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let full_cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(true));
        let pruned_cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));

        let expected = read_chunked_region_from_source(
            &stored,
            &region,
            FORMAT_WIDTHS,
            &full_cache,
            CachePass::LRU,
        )
        .unwrap();
        let actual = read_chunked_region_from_source(
            &stored,
            &region,
            FORMAT_WIDTHS,
            &pruned_cache,
            CachePass::LRU,
        )
        .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual, vec![28, 29, 34, 35]);
    }

    #[test]
    fn cached_index_v1_btree_region_read_retains_index_and_avoids_second_walk() {
        let raw_chunks = [
            (&[0u64, 0][..], vec![1u8, 2, 3, 4], 0u32),
            (&[0u64, 2][..], vec![5u8, 6, 7, 8], 0u32),
            (&[2u64, 0][..], vec![9u8, 10, 11, 12], 0u32),
            (&[2u64, 2][..], vec![13u8, 14, 15, 16], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 2, 2, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![4, 4], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(true));

        let region_a = ReadRegion::parse(&spec, &[0, 0], &[2, 2]).unwrap();
        let out_a = read_chunked_region_from_source(
            &stored,
            &region_a,
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
        )
        .unwrap();
        assert_eq!(out_a, vec![1, 2, 3, 4]);
        assert!(cache.stats().index_loaded());
        assert!(!recording.take_metadata_reads().is_empty());

        let region_b = ReadRegion::parse(&spec, &[2, 2], &[2, 2]).unwrap();
        let out_b = read_chunked_region_from_source(
            &stored,
            &region_b,
            FORMAT_WIDTHS,
            &cache,
            CachePass::LRU,
        )
        .unwrap();
        assert_eq!(out_b, vec![13, 14, 15, 16]);
        assert!(recording.take_metadata_reads().is_empty());
    }

    #[rstest]
    #[case::decreasing(&[0u64, 0, 0], &[4, 0, 0], &[2, 0, 0])]
    #[case::equal(&[0u64, 0, 0], &[2, 0, 0], &[2, 0, 0])]
    fn v1_btree_region_reads_reject_non_ascending_internal_keys_with_and_without_cache(
        #[case] key0: &[u64],
        #[case] key1: &[u64],
        #[case] key2: &[u64],
    ) {
        let mut image = Vec::new();
        let chunk_addr = 0u64;
        image.extend_from_slice(&[1u8, 2, 3, 4]);

        let leaf_a = image.len() as u64;
        let leaf_a_bytes = build_chunk_btree_leaf(
            &[ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(4),
                filter_mask: 0,
                offsets: vec![0, 0, 0],
                address: RelativeAddress::new(chunk_addr),
            }],
            3,
            WIDTHS,
        );
        image.extend_from_slice(&leaf_a_bytes);

        let leaf_b = image.len() as u64;
        let leaf_b_bytes = build_chunk_btree_leaf(
            &[ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(4),
                filter_mask: 0,
                offsets: vec![2, 0, 0],
                address: RelativeAddress::new(chunk_addr),
            }],
            3,
            WIDTHS,
        );
        image.extend_from_slice(&leaf_b_bytes);

        let root_addr = image.len() as u64;
        let root_bytes = btree_v1::node(
            btree_v1::NodeType::CHUNK,
            1,
            &[
                btree_v1::chunk_key(0, 0, key0),
                btree_v1::chunk_key(0, 0, key1),
                btree_v1::chunk_key(0, 0, key2),
            ],
            &[leaf_a, leaf_b],
            WIDTHS,
        );
        image.extend_from_slice(&root_bytes);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(root_addr)),
            },
        };
        let dataspace = Dataspace::simple(vec![6, 2], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, &[0, 0], &[1, 1]).unwrap();
        let recording = RecordingBytesSource::new(&image);
        let stored = source::zero_base_source(&recording);

        for index_cache in [false, true] {
            let cache =
                ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(index_cache));
            let err = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
            )
            .unwrap_err();
            assert_eq!(err, FormatError::BTreeV1ChunkKeyOrder);
        }
    }

    #[rstest]
    #[case::misaligned_interior(
        vec![2, 0],
        4,
        FormatError::InvalidChunkGeometry("chunk offset is not a multiple of the chunk dimension"),
    )]
    #[case::misaligned_exterior(
        vec![6, 0],
        4,
        FormatError::InvalidChunkGeometry("chunk offset is not a multiple of the chunk dimension"),
    )]
    #[case::nonzero_trailing_interior(
        vec![0, 99],
        4,
        FormatError::InvalidChunkGeometry("chunk key trailing element offset must be zero"),
    )]
    #[case::nonzero_trailing_exterior(
        vec![4, 7],
        4,
        FormatError::InvalidChunkGeometry("chunk key trailing element offset must be zero"),
    )]
    #[case::zero_stored_size_interior(
        vec![0, 0],
        0,
        FormatError::InvalidChunkGeometry("chunk stored size must be nonzero"),
    )]
    #[case::zero_stored_size_exterior(
        vec![4, 0],
        0,
        FormatError::InvalidChunkGeometry("chunk stored size must be nonzero"),
    )]
    fn visited_v1_leaf_rejects_corrupt_entries_identically_with_and_without_cache(
        #[case] bad_offsets: Vec<u64>,
        #[case] bad_size: u32,
        #[case] expected: FormatError,
    ) {
        let mut image = vec![1u8, 2, 3, 4];
        let leaf_addr = image.len() as u64;
        let entries = if bad_offsets[0] == 0 {
            vec![
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(bad_size),
                    filter_mask: 0,
                    offsets: bad_offsets,
                    address: RelativeAddress::new(0),
                },
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(4),
                    filter_mask: 0,
                    offsets: vec![4, 0],
                    address: RelativeAddress::new(0),
                },
            ]
        } else {
            vec![
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(4),
                    filter_mask: 0,
                    offsets: vec![0, 0],
                    address: RelativeAddress::new(0),
                },
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(bad_size),
                    filter_mask: 0,
                    offsets: bad_offsets,
                    address: RelativeAddress::new(0),
                },
            ]
        };
        let leaf_bytes = build_chunk_btree_leaf(&entries, 2, WIDTHS);
        image.extend_from_slice(&leaf_bytes);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(RelativeAddress::new(leaf_addr)),
            },
        };
        let dataspace = Dataspace::simple(vec![8], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let region = ReadRegion::parse(&spec, &[0], &[4]).unwrap();
        let recording = RecordingBytesSource::new(&image);
        let stored = source::zero_base_source(&recording);

        let uncached_cache =
            ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));
        let cached_cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(true));

        let uncached_err = read_chunked_region_from_source(
            &stored,
            &region,
            FORMAT_WIDTHS,
            &uncached_cache,
            CachePass::LRU,
        )
        .unwrap_err();
        let cached_err = read_chunked_region_from_source(
            &stored,
            &region,
            FORMAT_WIDTHS,
            &cached_cache,
            CachePass::LRU,
        )
        .unwrap_err();
        assert_eq!(uncached_err, expected);
        assert_eq!(cached_err, expected);
    }

    #[test]
    fn chunk_read_rows_reuses_v1_btree_index_across_windows_with_index_cache_disabled() {
        let shape = [6u64, 4u64];
        let mut raw_chunks = Vec::new();
        for r0 in (0..shape[0]).step_by(2) {
            for c0 in (0..shape[1]).step_by(2) {
                let payload = vec![
                    (r0 * 4 + c0) as u8,
                    (r0 * 4 + c0 + 1) as u8,
                    ((r0 + 1) * 4 + c0) as u8,
                    ((r0 + 1) * 4 + c0 + 1) as u8,
                ];
                raw_chunks.push((vec![r0, c0], payload, 0u32));
            }
        }
        let chunk_refs: Vec<(&[u64], Vec<u8>, u32)> = raw_chunks
            .iter()
            .map(|(offs, data, mask)| (offs.as_slice(), data.clone(), *mask))
            .collect();
        let tree = build_multi_level_v1_chunk_tree(&chunk_refs, 2, 2, 2, 0);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));
        let mut reader = ChunkRead::new(&spec, FORMAT_WIDTHS, &cache);

        let first = reader.read_rows(&stored, 0, 2).unwrap();
        assert_eq!(first, (0u8..8).collect::<Vec<_>>());
        assert!(!recording.take_metadata_reads().is_empty());

        let second = reader.read_rows(&stored, 2, 2).unwrap();
        assert_eq!(second, (8u8..16).collect::<Vec<_>>());
        assert!(recording.take_metadata_reads().is_empty());

        let third = reader.read_rows(&stored, 4, 2).unwrap();
        assert_eq!(third, (16u8..24).collect::<Vec<_>>());
        assert!(recording.take_metadata_reads().is_empty());
        assert!(!cache.stats().index_loaded());
    }

    #[test]
    fn pruned_v1_btree_region_read_matches_full_tree_across_sparse_partial_and_based_3d() {
        let shape = [5u64, 5u64, 5u64];
        let fill_bytes = [0xAAu8];
        let fill = FillPattern::from_value(Some(&fill_bytes), NonZeroUsize::new(1).unwrap());
        let base_offset = 64usize;
        let mut raw_chunks = Vec::new();
        for x0 in (0..shape[0]).step_by(2) {
            for y0 in (0..shape[1]).step_by(2) {
                for z0 in (0..shape[2]).step_by(2) {
                    if (x0 + y0 + z0) % 4 == 2 {
                        continue;
                    }
                    let mut payload = Vec::with_capacity(8);
                    for dx in 0..2 {
                        for dy in 0..2 {
                            for dz in 0..2 {
                                let v = ((x0 + dx) * 25 + (y0 + dy) * 5 + (z0 + dz)) as u8;
                                payload.push(v);
                            }
                        }
                    }
                    raw_chunks.push((vec![x0, y0, z0], payload, 0u32));
                }
            }
        }
        let chunk_refs: Vec<(&[u64], Vec<u8>, u32)> = raw_chunks
            .iter()
            .map(|(offs, data, mask)| (offs.as_slice(), data.clone(), *mask))
            .collect();
        let tree = build_multi_level_v1_chunk_tree(&chunk_refs, 3, 2, 2, base_offset);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![2, 2, 2, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::parse(&layout, &dataspace, &datatype, None, fill).unwrap();

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::physical_view(
            &recording,
            ImageFormat::new(
                FORMAT_WIDTHS,
                AddressMap::from_effective_base(BaseAddress::new(base_offset as u64)),
            ),
        )
        .stored();

        let queries = [
            (&[0u64, 0, 0][..], &[5u64, 5, 5][..]),
            (&[1, 1, 1], &[3, 3, 3]),
            (&[3, 3, 3], &[2, 2, 2]),
            (&[2, 0, 4], &[2, 3, 1]),
            (&[0, 0, 0], &[0, 5, 5]),
        ];
        for (start, count) in queries {
            let region = ReadRegion::parse(&spec, start, count).unwrap();
            let full_cache =
                ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(true));
            let pruned_cache =
                ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));
            let expected = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &full_cache,
                CachePass::LRU,
            )
            .unwrap();
            let actual = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &pruned_cache,
                CachePass::LRU,
            )
            .unwrap();
            assert_eq!(actual, expected, "start={start:?}, count={count:?}");
        }
    }

    #[test]
    fn pruned_v1_btree_region_read_matches_full_tree_for_filtered_partial_edge_1d() {
        let shape = [7u64];
        let chunk_dims = [3u64];
        let pipeline = shuffle_pipeline();
        let elem_size = 4usize;

        let make_chunk = |origin: u64, filtered: bool| {
            let mut raw = Vec::with_capacity(3 * elem_size);
            for i in 0..3u32 {
                raw.extend_from_slice(&((origin as u32) + i + 100).to_le_bytes());
            }
            if filtered {
                compress_chunk(
                    &raw,
                    &pipeline,
                    basic_chunk_context(&chunk_dims, elem_size as u32),
                )
                .unwrap()
            } else {
                raw
            }
        };

        let raw_chunks = [
            (&[0u64][..], make_chunk(0, true), 0u32),
            (&[3u64][..], make_chunk(3, true), 0u32),
            (&[6u64][..], make_chunk(6, false), 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 1, 2, 0);

        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS),
            chunk_dimensions: vec![3, elem_size as u64],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
        let datatype = Datatype::u32();
        let spec = RawReadSpec::parse(
            &layout,
            &dataspace,
            &datatype,
            Some(&pipeline),
            FillPattern::ZERO,
        )
        .unwrap();

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);

        for (start, count) in [(&[0u64][..], &[3u64][..]), (&[2], &[5]), (&[5], &[2])] {
            let region = ReadRegion::parse(&spec, start, count).unwrap();
            let full_cache =
                ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(true));
            let pruned_cache =
                ChunkCache::with_config(ChunkCacheConfig::new().with_index_cache(false));
            let expected = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &full_cache,
                CachePass::LRU,
            )
            .unwrap();
            let actual = read_chunked_region_from_source(
                &stored,
                &region,
                FORMAT_WIDTHS,
                &pruned_cache,
                CachePass::LRU,
            )
            .unwrap();
            assert_eq!(actual, expected, "start={start:?}, count={count:?}");
        }
    }

    #[test]
    fn plan_dense_grid_orders_chunks_in_row_major_grid_order() {
        let chunk = |offsets: &[u64], addr: u64| ChunkInfo {
            chunk_size: StoredChunkSize::v4(16),
            filter_mask: 0,
            offsets: offsets.to_vec(),
            address: RelativeAddress::new(addr),
        };
        let infos = vec![
            chunk(&[2, 3], 40),
            chunk(&[0, 3], 20),
            chunk(&[2, 0], 30),
            chunk(&[0, 0], 10),
        ];
        let grid = plan_dense_grid(infos, &[3, 5], &[2, 3]).unwrap();
        let addresses: Vec<u64> = grid.grid_order.iter().map(|c| c.address.get()).collect();
        assert_eq!(addresses, vec![10, 20, 30, 40]);
    }

    #[rstest]
    #[case::zero_chunk_dim(vec![], &[4], &[0])]
    #[case::slot_count_overflow(vec![], &[u64::MAX, 2], &[1, 1])]
    #[case::hole(vec![vec![0, 0]], &[4, 4], &[2, 2])]
    #[case::duplicate(
        vec![vec![0, 0], vec![0, 0], vec![2, 0], vec![2, 2]],
        &[4, 4],
        &[2, 2],
    )]
    #[case::misaligned(
        vec![vec![0, 0], vec![0, 1], vec![2, 0], vec![2, 2]],
        &[4, 4],
        &[2, 2],
    )]
    #[case::out_of_range(
        vec![vec![0, 0], vec![0, 4], vec![2, 0], vec![2, 2]],
        &[4, 4],
        &[2, 2],
    )]
    fn plan_dense_grid_rejects_sparse_overflowing_or_malformed_grids(
        #[case] offsets: Vec<Vec<u64>>,
        #[case] dims: &[u64],
        #[case] chunk_dims: &[u64],
    ) {
        let infos: Vec<ChunkInfo> = offsets
            .into_iter()
            .enumerate()
            .map(|(i, offs)| ChunkInfo {
                chunk_size: StoredChunkSize::v4(16),
                filter_mask: 0,
                offsets: offs,
                address: RelativeAddress::new((i as u64 + 1) * 16),
            })
            .collect();
        assert!(plan_dense_grid(infos, dims, chunk_dims).is_none());
    }

    struct FailingReadAt<'a, S: ReadAt<RelativeAddress> + ?Sized> {
        inner: &'a S,
        fail_address: RelativeAddress,
    }

    impl<S: ReadAt<RelativeAddress> + ?Sized> ReadAt<RelativeAddress> for FailingReadAt<'_, S> {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_into(&self, offset: RelativeAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            let start = offset.get();
            let end = start.saturating_add(buf.len() as u64);
            let target = self.fail_address.get();
            if target >= start && target < end {
                return Err(FormatError::UnexpectedSourceEof {
                    expected: end,
                    available: target,
                });
            }
            self.inner.read_into(offset, buf)
        }
    }

    #[test]
    fn partial_hit_mid_read_error_leaves_later_cached_chunk_stats_and_lru_unchanged() {
        let raw_chunks = [
            (&[0u64][..], vec![1, 2, 3, 4], 0u32),
            (&[4u64][..], vec![5, 6, 7, 8], 0u32),
            (&[8u64][..], vec![9, 10, 11, 12], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![12], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::with_capacity(1024, 2);

        let r1 = ReadRegion::parse(&spec, &[4], &[4]).unwrap();
        let r2 = ReadRegion::parse(&spec, &[8], &[4]).unwrap();
        assert_eq!(
            read_chunked_region_from_source(&stored, &r1, FORMAT_WIDTHS, &cache, CachePass::LRU)
                .unwrap(),
            vec![5, 6, 7, 8]
        );
        assert_eq!(
            read_chunked_region_from_source(&stored, &r2, FORMAT_WIDTHS, &cache, CachePass::LRU)
                .unwrap(),
            vec![9, 10, 11, 12]
        );

        let chunk0_addr = match cache.begin_region_read(false) {
            RegionReadStart::WarmIndex { index, .. } => index.descriptors()[0].address,
            RegionReadStart::ColdIndex { .. } => panic!("expected warm index"),
        };
        cache.reset_stats();

        let failing = FailingReadAt {
            inner: &stored,
            fail_address: chunk0_addr,
        };
        let r01 = ReadRegion::parse(&spec, &[0], &[8]).unwrap();
        let err =
            read_chunked_region_from_source(&failing, &r01, FORMAT_WIDTHS, &cache, CachePass::LRU)
                .unwrap_err();
        assert!(
            matches!(err, FormatError::UnexpectedSourceEof { .. }),
            "{err:?}"
        );

        let stats = cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 1);
        assert_eq!(stats.cached_chunks(), 2);

        cache.put_decompressed(CachePass::LRU, &[12], vec![13, 14, 15, 16]);
        assert!(cache.get_decompressed(CachePass::LRU, &[4], 4).is_none());
        assert!(cache.get_decompressed(CachePass::LRU, &[8], 4).is_some());
    }

    #[test]
    fn disabled_data_cache_flushes_misses_on_ok_and_mid_read_error() {
        let raw_chunks = [
            (&[0u64][..], vec![1, 2, 3, 4], 0u32),
            (&[4u64][..], vec![5, 6, 7, 8], 0u32),
            (&[8u64][..], vec![9, 10, 11, 12], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![12], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::with_config(ChunkCacheConfig::new().with_max_bytes(0));

        let out =
            read_chunked_data_cached_from_source(&stored, &spec, FORMAT_WIDTHS, &cache).unwrap();
        assert_eq!(out, (1u8..=12).collect::<Vec<_>>());
        let stats = cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 3);
        assert_eq!(stats.oversize_chunks(), 0);
        assert_eq!(stats.hit_rate(), Some(0.0));

        let bad_chunks = [
            (&[0u64][..], vec![1, 2, 3, 4], 0u32),
            (&[4u64][..], vec![5, 6, 7], 0u32),
            (&[8u64][..], vec![9, 10, 11, 12], 0u32),
        ];
        let bad_tree = build_multi_level_v1_chunk_tree(&bad_chunks, 1, 4, 2, 0);
        let bad_layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(bad_tree.root),
            },
        };
        let bad_spec = RawReadSpec::plain(&bad_layout, &dataspace, &datatype);
        let bad_recording = RecordingBytesSource::new(&bad_tree.image);
        let bad_stored = source::zero_base_source(&bad_recording);
        let bad_cache = ChunkCache::with_config(ChunkCacheConfig::new().with_max_bytes(0));
        let err =
            read_chunked_data_cached_from_source(&bad_stored, &bad_spec, FORMAT_WIDTHS, &bad_cache)
                .unwrap_err();
        assert!(
            matches!(
                err,
                FormatError::DataSizeMismatch {
                    expected: 4,
                    actual: 3
                }
            ),
            "{err:?}"
        );
        let stats = bad_cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 2);
        assert_eq!(stats.oversize_chunks(), 0);
        assert_eq!(stats.hit_rate(), Some(0.0));
    }

    #[test]
    fn oversize_chunks_flush_counts_on_ok_and_mid_read_error() {
        let raw_chunks = [
            (&[0u64][..], vec![1; 8], 0u32),
            (&[8u64][..], vec![2; 8], 0u32),
            (&[16u64][..], vec![3; 8], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![8, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![24], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::with_capacity(4, 4);

        let out =
            read_chunked_data_cached_from_source(&stored, &spec, FORMAT_WIDTHS, &cache).unwrap();
        assert_eq!(out.len(), 24);
        let stats = cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 0);
        assert_eq!(stats.oversize_chunks(), 3);
        assert_eq!(stats.hit_rate(), None);

        let bad_chunks = [
            (&[0u64][..], vec![1; 8], 0u32),
            (&[8u64][..], vec![2; 7], 0u32),
            (&[16u64][..], vec![3; 8], 0u32),
        ];
        let bad_tree = build_multi_level_v1_chunk_tree(&bad_chunks, 1, 4, 2, 0);
        let bad_layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![8, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(bad_tree.root),
            },
        };
        let bad_spec = RawReadSpec::plain(&bad_layout, &dataspace, &datatype);
        let bad_recording = RecordingBytesSource::new(&bad_tree.image);
        let bad_stored = source::zero_base_source(&bad_recording);
        let bad_cache = ChunkCache::with_capacity(4, 4);
        let err =
            read_chunked_data_cached_from_source(&bad_stored, &bad_spec, FORMAT_WIDTHS, &bad_cache)
                .unwrap_err();
        assert!(
            matches!(
                err,
                FormatError::DataSizeMismatch {
                    expected: 8,
                    actual: 7
                }
            ),
            "{err:?}"
        );
        let stats = bad_cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 0);
        assert_eq!(stats.oversize_chunks(), 1);
        assert_eq!(stats.hit_rate(), None);
    }

    #[test]
    fn unknown_fill_value_on_sparse_warm_dataset_fails_without_counting_hits() {
        let raw_chunks = [(&[0u64][..], vec![1, 2, 3, 4], 0u32)];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![8], None).unwrap();
        let datatype = Datatype::u8();
        let valid_spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let unknown_spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::new();
        assert_eq!(
            read_chunked_data_cached_from_source(&stored, &valid_spec, FORMAT_WIDTHS, &cache)
                .unwrap(),
            vec![1, 2, 3, 4, 0, 0, 0, 0]
        );
        cache.reset_stats();

        let source_err =
            read_chunked_data_cached_from_source(&stored, &unknown_spec, FORMAT_WIDTHS, &cache)
                .unwrap_err();
        assert!(
            matches!(source_err, FormatError::UnreadableFillValue),
            "{source_err:?}"
        );
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);

        let resident_err = read_chunked_data_cached(
            source::zero_base_bytes(&tree.image),
            &unknown_spec,
            FORMAT_WIDTHS,
            &cache,
        )
        .unwrap_err();
        assert!(
            matches!(resident_err, FormatError::UnreadableFillValue),
            "{resident_err:?}"
        );
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);
    }

    #[test]
    fn warm_whole_and_region_batch_reads_skip_source_reads() {
        let raw_chunks = [
            (&[0u64][..], vec![1, 2, 3, 4], 0u32),
            (&[4u64][..], vec![5, 6, 7, 8], 0u32),
            (&[8u64][..], vec![9, 10, 11, 12], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![12], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        let cache = ChunkCache::new();

        assert_eq!(
            read_chunked_data_cached_from_source(&stored, &spec, FORMAT_WIDTHS, &cache).unwrap(),
            (1u8..=12).collect::<Vec<_>>()
        );
        cache.reset_stats();
        recording.take_metadata_reads();
        recording.payload_reads.borrow_mut().clear();

        assert_eq!(
            read_chunked_data_cached_from_source(&stored, &spec, FORMAT_WIDTHS, &cache).unwrap(),
            (1u8..=12).collect::<Vec<_>>()
        );
        assert!(recording.take_metadata_reads().is_empty());
        assert!(recording.payload_reads.borrow().is_empty());
        assert_eq!(cache.stats().hits(), 3);
        assert_eq!(cache.stats().misses(), 0);

        cache.reset_stats();
        let single_region = ReadRegion::parse(&spec, &[4], &[4]).unwrap();
        assert_eq!(
            read_chunked_region_from_source(
                &stored,
                &single_region,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
            )
            .unwrap(),
            vec![5, 6, 7, 8]
        );
        assert!(recording.take_metadata_reads().is_empty());
        assert!(recording.payload_reads.borrow().is_empty());
        assert_eq!(cache.stats().hits(), 1);
        assert_eq!(cache.stats().misses(), 0);

        let multi_region = ReadRegion::parse(&spec, &[2], &[6]).unwrap();
        assert_eq!(
            read_chunked_region_from_source(
                &stored,
                &multi_region,
                FORMAT_WIDTHS,
                &cache,
                CachePass::LRU,
            )
            .unwrap(),
            vec![3, 4, 5, 6, 7, 8]
        );
        assert!(recording.take_metadata_reads().is_empty());
        assert!(recording.payload_reads.borrow().is_empty());
        assert_eq!(cache.stats().hits(), 3);
        assert_eq!(cache.stats().misses(), 0);
    }

    #[test]
    fn read_chunked_data_from_cache_assembles_only_complete_eligible_hits() {
        let raw_chunks = [
            (&[0u64][..], vec![1, 2, 3, 4], 0u32),
            (&[4u64][..], vec![5, 6, 7, 8], 0u32),
            (&[8u64][..], vec![9, 10, 99, 99], 0u32),
        ];
        let tree = build_multi_level_v1_chunk_tree(&raw_chunks, 1, 4, 2, 0);
        let layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 {
                address: Some(tree.root),
            },
        };
        let dataspace = Dataspace::simple(vec![10], None).unwrap();
        let datatype = Datatype::u8();
        let spec = RawReadSpec::plain(&layout, &dataspace, &datatype);
        let cache = ChunkCache::new();

        assert_eq!(read_chunked_data_from_cache(&spec, &cache).unwrap(), None);
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);

        let recording = RecordingBytesSource::new(&tree.image);
        let stored = source::zero_base_source(&recording);
        assert_eq!(
            read_chunked_data_cached_from_source(&stored, &spec, FORMAT_WIDTHS, &cache).unwrap(),
            (1u8..=10).collect::<Vec<_>>()
        );
        cache.reset_stats();

        assert_eq!(
            read_chunked_data_from_cache(&spec, &cache).unwrap(),
            Some((1u8..=10).collect::<Vec<_>>())
        );
        assert_eq!(cache.stats().hits(), 3);
        assert_eq!(cache.stats().misses(), 0);

        cache.reset_stats();
        let unknown_fill_spec =
            RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::UNKNOWN).unwrap();
        assert_eq!(
            read_chunked_data_from_cache(&unknown_fill_spec, &cache).unwrap(),
            None
        );
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);

        let unallocated_layout = DataLayout::Chunked {
            flags: ChunkedLayoutFlags::NONE,
            chunk_dimensions: vec![4, 1],
            index: ChunkIndexLayout::BTreeV1 { address: None },
        };
        let unallocated_spec = RawReadSpec::plain(&unallocated_layout, &dataspace, &datatype);
        assert_eq!(
            read_chunked_data_from_cache(&unallocated_spec, &cache).unwrap(),
            None
        );

        let empty_dataspace = Dataspace::simple(vec![0], None).unwrap();
        let empty_spec = RawReadSpec::plain(&layout, &empty_dataspace, &datatype);
        assert_eq!(
            read_chunked_data_from_cache(&empty_spec, &cache).unwrap(),
            None
        );
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);
    }

    // "The Data Storage - Filter Pipeline Message" in format specification, version 4.0,
    // defines pipeline message version 2.
    const FILTER_PIPELINE_VERSION: u8 = 2;
    // "Version 1 B-trees" in format specification, version 4.0, defines the filter mask
    // of a raw data chunk key, with one bit per pipeline entry, starting at bit zero.
    const FIRST_FILTER_MASK: u32 = 1;
    const WIDTHS: Widths = Widths::EIGHT;
    fn stored_ranges(
        bounds: impl IntoIterator<Item = (u64, u64)>,
    ) -> Vec<AddressRange<RelativeAddress>> {
        bounds
            .into_iter()
            .map(|(start, length)| AddressRange::new(RelativeAddress::new(start), length).unwrap())
            .collect()
    }
}
