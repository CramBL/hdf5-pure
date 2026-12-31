use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{BaseAddressExt as _, FileRange, FileRegion};
use hdf5_pure_core::{BaseAddress, FormatError, RelativeAddress};
use hdf5_pure_filter::__private::Error as FilterError;
use hdf5_pure_filter::__private::{FILTER_DEFLATE, FILTER_LZF, MetadataFilterContext};
use hdf5_pure_format::__private::{
    AccessMode, BTreeV2Layout, FilterPipeline, FormatWidths, FractalHeapBlock,
    FractalHeapBlockFilters, FractalHeapBlockLayout, FractalHeapHeader, FractalHeapHugeObjectId,
    FractalHeapHugeObjectLayout, FractalHeapHugeObjectRef, FractalHeapIdKind, FractalHeapIdView,
    HugeIndirectKeyEncoding, Narrow as _,
};

use super::stored::HeapSource;
use crate::filter_steps::FilterStepsRef;

/// Reverses the active filters on a direct block's encoded bytes.
///
/// The block is decoded as a metadata payload of `decoded_size` bytes.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFilter`] if an active filter has no metadata decoder,
/// including dataset-typed filters and an active shuffle filter whose client data is not `[1]`.
/// Returns [`FormatError::DataSizeMismatch`] if a representable, nonzero `decoded_size` differs
/// from the decoded length.
/// Returns a filter-specific [`FormatError`] if the pipeline or encoded bytes are malformed or
/// exceed a decoder's size bound.
pub(crate) fn decode_direct_block(
    encoded: &[u8],
    filters: FractalHeapBlockFilters<'_>,
    decoded_size: u64,
) -> Result<Vec<u8>, FormatError> {
    decode_heap_payload(encoded, filters.pipeline, filters.mask, decoded_size)
        .map_err(FormatError::from)
}

/// Reverses heap filters on an encoded metadata payload.
///
/// # Errors
///
/// Returns the errors of [`hdf5_pure_filter::__private::decompress_metadata`].
pub(super) fn decode_heap_payload(
    encoded: &[u8],
    pipeline: &FilterPipeline,
    mask: u32,
    decoded_size: u64,
) -> Result<Vec<u8>, FilterError> {
    hdf5_pure_filter::__private::decompress_metadata(
        encoded,
        &FilterStepsRef::new(pipeline),
        MetadataFilterContext { decoded_size },
        mask,
    )
}

/// Cached numeric huge-object keys and their owned payload references.
#[derive(Debug)]
struct HugeObjectIndex {
    entries: Vec<(u64, FractalHeapHugeObjectRef)>,
}

/// Caller-imposed payload and tracker limits for one huge-object read.
#[derive(Clone, Copy, Debug)]
pub struct HugeObjectReadLimits {
    /// The maximum encoded payload length in bytes.
    pub encoded_bytes: u64,
    /// The maximum declared decoded payload length in bytes.
    pub decoded_bytes: u64,
    /// The maximum number of tracker records.
    pub index_records: u64,
    /// The maximum number of tracker nodes visited or pending traversal.
    pub index_nodes: u64,
    /// The maximum total length of tracker metadata reads in bytes.
    pub metadata_bytes: u64,
}

impl HugeObjectReadLimits {
    fn require(limit: u64, required: u64) -> Result<(), FormatError> {
        if required > limit {
            return Err(FormatError::ResourceLimit { limit, required });
        }
        Ok(())
    }

    /// The maximum representable count for each resource.
    pub const UNLIMITED: Self = Self {
        encoded_bytes: u64::MAX,
        decoded_bytes: u64::MAX,
        index_records: u64::MAX,
        index_nodes: u64::MAX,
        metadata_bytes: u64::MAX,
    };
}

impl HugeObjectIndex {
    fn decode(
        source: &HeapSource<'_>,
        origin: BaseAddress,
        layout: &FractalHeapHugeObjectLayout,
        widths: FormatWidths,
        limits: HugeObjectReadLimits,
    ) -> Result<Self, FormatError> {
        let range = layout.tracker_range();
        HugeObjectReadLimits::require(limits.metadata_bytes, range.length())?;
        let bytes = source.read_huge_range(range)?;
        let tracker = layout.parse_tracker(FileRegion::new(range, &bytes)?)?;
        let header = tracker.header();
        HugeObjectReadLimits::require(limits.index_records, header.total_records)?;
        header.total_records.to_usize()?;
        let nodes = BTreeV2Layout::new(header, widths.offsets)?;
        let mut pending: Vec<_> = nodes.root().into_iter().collect();
        let mut visited = BTreeSet::new();
        let mut metadata_bytes = range.length();
        let mut entries = Vec::new();
        while let Some(node) = pending.pop() {
            if !visited.insert(node.address()) {
                return Err(FormatError::InvalidBTreeV2Signature);
            }
            HugeObjectReadLimits::require(limits.index_nodes, visited.len().to_u64())?;
            let range = FileRange::new(
                origin.resolve(node.address())?,
                node.encoded_len()?.to_u64(),
            )?;
            metadata_bytes =
                metadata_bytes
                    .checked_add(range.length())
                    .ok_or(FormatError::ResourceLimit {
                        limit: limits.metadata_bytes,
                        required: u64::MAX,
                    })?;
            HugeObjectReadLimits::require(limits.metadata_bytes, metadata_bytes)?;
            let bytes = source.read_huge_range(range)?;
            let view = node.parse(&bytes)?;
            let count = entries
                .len()
                .to_u64()
                .checked_add(view.record_count().to_u64())
                .ok_or(FormatError::InvalidBTreeV2Signature)?;
            HugeObjectReadLimits::require(limits.index_records, count)?;
            if count > header.total_records {
                return Err(FormatError::InvalidBTreeV2Signature);
            }
            for index in 0..view.record_count() {
                let record = tracker.parse_record(view.record(index)?)?;
                entries.push((
                    record
                        .key()
                        .ok_or(FormatError::InvalidFractalHeapGeometry)?,
                    record.reference().clone(),
                ));
            }
            for index in 0..=view.record_count() {
                if let Some(child) = view.child(index)? {
                    HugeObjectReadLimits::require(
                        limits.index_nodes,
                        visited
                            .len()
                            .to_u64()
                            .saturating_add(pending.len().to_u64())
                            .saturating_add(1),
                    )?;
                    pending.push(child);
                }
            }
        }
        if entries.len().to_u64() != header.total_records {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        entries.sort_unstable_by_key(|(key, _)| *key);
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(FormatError::InvalidFractalHeapGeometry);
        }
        Ok(Self { entries })
    }

    fn locate(&self, huge_id: u64) -> Result<FractalHeapHugeObjectRef, FormatError> {
        self.entries
            .binary_search_by_key(&huge_id, |(id, _)| *id)
            .map(|index| self.entries[index].1.clone())
            .map_err(|_index| FormatError::HugeObjectNotFound(huge_id))
    }
}

/// Owns a fractal-heap header with parsed block layouts and read caches.
#[derive(Debug)]
pub struct HeapObjectState {
    header: FractalHeapHeader,
    widths: FormatWidths,
    access_mode: AccessMode,
    /// Direct blocks whose complete checksums were validated against this reader's image.
    validated_direct: BTreeSet<RelativeAddress>,
    /// The stored address and the decoded bytes of the filtered direct block read last.
    decoded_direct: Option<(RelativeAddress, Vec<u8>)>,
    layout: Result<FractalHeapBlockLayout, FormatError>,
    /// Parsed on demand, since most heaps do not contain huge objects.
    huge: Option<HugeObjectIndex>,
    huge_layout: Option<FractalHeapHugeObjectLayout>,
    huge_limits: HugeObjectReadLimits,
}

impl HeapObjectState {
    pub fn new(
        header: FractalHeapHeader,
        owner: RelativeAddress,
        access_mode: AccessMode,
        widths: FormatWidths,
    ) -> Self {
        Self::with_huge_limits(
            header,
            owner,
            access_mode,
            widths,
            HugeObjectReadLimits::UNLIMITED,
        )
    }

    pub fn with_huge_limits(
        header: FractalHeapHeader,
        owner: RelativeAddress,
        access_mode: AccessMode,
        widths: FormatWidths,
        huge_limits: HugeObjectReadLimits,
    ) -> Self {
        let layout = FractalHeapBlockLayout::new(&header, widths.offsets, widths.lengths, owner);
        Self {
            header,
            widths,
            access_mode,
            validated_direct: BTreeSet::new(),
            decoded_direct: None,
            layout,
            huge: None,
            huge_layout: None,
            huge_limits,
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private fractal-heap reader behind #[doc(hidden)] __private"
    )]
    pub fn read(
        &mut self,
        source: &HeapSource<'_>,
        id: FractalHeapIdView<'_>,
    ) -> Result<Vec<u8>, FormatError> {
        match id.kind() {
            FractalHeapIdKind::Managed {
                heap_offset,
                object_length,
            } => self.read_managed_object(source, heap_offset, object_length),
            FractalHeapIdKind::Huge(_) => self.read_huge(source, id),
            FractalHeapIdKind::Tiny { bytes } => Ok(bytes.to_vec()),
        }
    }

    pub fn header(&self) -> &FractalHeapHeader {
        &self.header
    }

    fn read_huge(
        &mut self,
        source: &HeapSource<'_>,
        id: FractalHeapIdView<'_>,
    ) -> Result<Vec<u8>, FormatError> {
        let origin = BaseAddress::new(source.origin()?.get());
        if self.huge_layout.is_none() {
            self.huge_layout = Some(FractalHeapHugeObjectLayout::new(
                &self.header,
                self.widths,
                origin,
                HugeIndirectKeyEncoding::Libhdf5,
            )?);
        }
        let layout = self.huge_layout.as_ref().ok_or_else(|| {
            FormatError::Internal("huge-object layout is initialized before use".into())
        })?;
        let reference = match layout.resolve_id(id)? {
            FractalHeapHugeObjectId::Direct(reference) => reference,
            FractalHeapHugeObjectId::Indirect(lookup) => {
                if self.huge.is_none() {
                    self.huge = Some(HugeObjectIndex::decode(
                        source,
                        origin,
                        layout,
                        self.widths,
                        self.huge_limits,
                    )?);
                }
                self.huge
                    .as_ref()
                    .ok_or_else(|| {
                        FormatError::Internal(
                            "huge-object index is initialized before lookup".into(),
                        )
                    })?
                    .locate(lookup.key().value())?
            }
        };
        HugeObjectReadLimits::require(self.huge_limits.encoded_bytes, reference.range().length())?;
        HugeObjectReadLimits::require(self.huge_limits.decoded_bytes, reference.decoded_size())?;
        let filters = reference.filters();
        if filters.is_some() {
            for value in [reference.range().length(), reference.decoded_size()] {
                isize::try_from(value).map_err(|_error| FormatError::ValueTooLargeForPlatform {
                    value,
                    target: "isize",
                })?;
            }
        }
        reference.range().length().to_usize()?;
        reference.decoded_size().to_usize()?;
        let encoded = source.read_huge_range(reference.range())?;
        let encoded_bytes = reference.parse(FileRegion::new(reference.range(), &encoded)?)?;
        let decoded = if let Some(filters) = filters {
            decode_heap_payload(
                encoded_bytes,
                filters.pipeline,
                filters.mask,
                reference.decoded_size(),
            )
            .map_err(|error| {
                #[expect(
                    clippy::wildcard_enum_match_arm,
                    reason = "FilterError is non_exhaustive and all other filter errors convert directly via From"
                )]
                match error {
                    FilterError::DataSizeMismatch { actual, .. } => {
                        FormatError::DecodedSizeMismatch {
                            expected: reference.decoded_size(),
                            actual: actual.to_u64(),
                        }
                    }
                    FilterError::DeflateSizeExceeded { limit, required } => {
                        FormatError::DecodedSizeLimitExceeded {
                            expected_decoded_size: reference.decoded_size(),
                            filter_id: FILTER_DEFLATE,
                            output_limit: limit.to_u64(),
                            minimum_output_size: required.to_u64(),
                        }
                    }
                    FilterError::LzfSizeExceeded { limit, required } => {
                        FormatError::DecodedSizeLimitExceeded {
                            expected_decoded_size: reference.decoded_size(),
                            filter_id: FILTER_LZF,
                            output_limit: limit.to_u64(),
                            minimum_output_size: required.to_u64(),
                        }
                    }
                    other => FormatError::from(other),
                }
            })?
        } else {
            encoded.into_vec()
        };
        layout.associate_decoded(&reference, &decoded)?;
        Ok(decoded)
    }

    fn read_managed_object(
        &mut self,
        source: &HeapSource<'_>,
        heap_offset: u64,
        object_length: u64,
    ) -> Result<Vec<u8>, FormatError> {
        let blocks = self.layout.as_ref().map_err(Clone::clone)?;
        let mut block = blocks.root()?.ok_or(FormatError::MissingFractalHeapBlock {
            heap_offset,
            object_length,
        })?;
        let origin = BaseAddress::new(source.origin()?.get());
        for _depth in 0..64 {
            match block {
                FractalHeapBlock::Direct(direct) => {
                    let reference = direct.at(origin.resolve(direct.address())?)?;
                    let require_checksum = self.access_mode == AccessMode::ReadWrite
                        && self.header.flags
                            & hdf5_pure_format::__private::FRACTAL_HEAP_DIRECT_BLOCKS_CHECKSUMMED
                            != 0
                        && !self.validated_direct.contains(&direct.address());
                    if let Some(filters) = direct.filters() {
                        let decoded = match self.decoded_direct.take() {
                            Some((address, decoded)) if address == direct.address() => decoded,
                            _ => decode_direct_block(
                                &source.read_range(reference.range())?,
                                filters,
                                direct.decoded_size(),
                            )?,
                        };
                        if require_checksum {
                            reference.parse_decoded_checked(&decoded)?;
                            self.validated_direct.insert(direct.address());
                        }
                        let object = reference
                            .parse_decoded_object(&decoded, heap_offset, object_length)?
                            .to_vec();
                        self.decoded_direct = Some((direct.address(), decoded));
                        return Ok(object);
                    }
                    let range = if require_checksum {
                        reference.parse_range()
                    } else {
                        reference.object_prefix_range()?
                    };
                    let bytes = source.read_range(range)?;
                    let region = FileRegion::new(range, &bytes)?;
                    let object = reference.parse_object(region, heap_offset, object_length)?;
                    if require_checksum {
                        reference.parse(region)?;
                        self.validated_direct.insert(direct.address());
                        return Ok(object.parse(region)?.to_vec());
                    }
                    return Ok(source.read_range(object.range())?.into_vec());
                }
                FractalHeapBlock::Indirect(indirect) => {
                    let reference = indirect.at(origin.resolve(indirect.address())?)?;
                    let range = reference.parse_range();
                    let bytes = source.read_range(range)?;
                    let view = reference.parse(FileRegion::new(range, &bytes)?)?;
                    let mut selected = None;
                    for child in view.children() {
                        let child = child?;
                        let (start, length) = match child {
                            FractalHeapBlock::Direct(direct) => {
                                (direct.heap_offset(), direct.decoded_size())
                            }
                            FractalHeapBlock::Indirect(indirect) => (
                                indirect.heap_offset(),
                                blocks
                                    .layout()
                                    .indirect_heap_size(indirect.rows())
                                    .map_err(|_error| FormatError::InvalidFractalHeapGeometry)?,
                            ),
                        };
                        if heap_offset >= start && heap_offset - start < length {
                            selected = Some(child);
                            break;
                        }
                    }
                    block = selected.ok_or(FormatError::MissingFractalHeapBlock {
                        heap_offset,
                        object_length,
                    })?;
                }
            }
        }
        Err(FormatError::ChunkedReadError(
            "fractal heap: maximum recursion depth exceeded".into(),
        ))
    }
}
