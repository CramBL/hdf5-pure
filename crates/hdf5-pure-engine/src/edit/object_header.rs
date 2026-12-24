//! Object-header traversal and reconstruction for staged edits.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::DataspaceExt;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::COMPACT_DATA_OFFSET;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataLayoutInspection;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::LAYOUT_CLASS_COMPACT;
use hdf5_pure_format::__private::LayoutVersion;
use hdf5_pure_format::__private::MessageBody;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecord;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::OBJECT_HEADER_PREFIX_MAX_LEN;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_BODY_MAX;
use hdf5_pure_format::__private::OHDR_SIGNATURE;
use hdf5_pure_format::__private::ObjectHeaderAllocationGeometry;
use hdf5_pure_format::__private::ObjectHeaderChunkFrame;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::ObjectHeaderV1ContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::ObjectHeaderWriter;
use hdf5_pure_format::__private::RecordSplice;
use hdf5_pure_format::__private::write::{self, HeaderMessage, HeaderMessageV1};
use hdf5_pure_format::__private::{ObjectHeaderPrefix, ParsedObjectHeaderPrefix};
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectHeaderChunk;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::ReservationRequest;

use super::WriteEngine;
use crate::error::{Error, FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::file_space_info::FileSpaceInfo;
use crate::source::Source;

pub(in crate::edit) mod fixed_v1;
pub(in crate::edit) mod fixed_v2;
pub(in crate::edit) mod fixed_v2_counts;
pub(in crate::edit) mod in_place;
pub(super) mod reference_count;
pub(in crate::edit) mod v1;

pub(crate) use self::v1::OBJECT_HEADER_V1_VERSION;
pub(in crate::edit) use self::v1::{
    OhV1Chunk, V1_MESSAGE_ALIGNMENT, build_v1_object_header_continuation_capable,
};

impl WriteEngine {
    /// Writes an encoded object header as one metadata block.
    ///
    /// Returns its object identity. In paged files, a header smaller than a page stays within
    /// one page, and a header at least one page long starts on a page boundary. Page boundaries
    /// are relative to the file's base address. The caller supplies one complete header,
    /// including its prefix and checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `bytes` is empty. Propagates reservation and write
    /// errors from [`reserve_request`](Self::reserve_request) and [`place`](Self::place).
    #[cfg(test)]
    pub(super) fn place_object_header(&mut self, bytes: &[u8]) -> Result<ObjectId, Error> {
        let size = NonZeroByteLength::new(bytes.len() as u64)
            .ok_or_else(|| FormatError::Internal("an object header is empty".into()))?;
        let request = ReservationRequest::new(size, AllocationClass::Metadata).for_block();
        let placement = self.reserve_request(request)?;
        self.place(placement, bytes)
            .map(PhysicalAddress::new)
            .map(ObjectId::new)
    }

    pub(super) fn reserve_sector_aligned_object_header(
        &mut self,
        len: usize,
    ) -> Result<super::Placement, Error> {
        let size = NonZeroByteLength::new(len as u64)
            .ok_or_else(|| FormatError::Internal("an object header is empty".into()))?;
        let request = ReservationRequest::new(size, AllocationClass::Metadata)
            .within_physical_sector(self.context.superblock().base_address());
        self.reserve_request(request)
    }

    pub(super) fn place_sector_aligned_object_header(
        &mut self,
        bytes: &[u8],
    ) -> Result<ObjectId, Error> {
        let placement = self.reserve_sector_aligned_object_header(bytes.len())?;
        self.place(placement, bytes)
            .map(PhysicalAddress::new)
            .map(ObjectId::new)
    }

    pub(super) fn place_v2_object_header_continuation_capable(
        &mut self,
        region: &OhRegion,
        timestamp_update: TimestampUpdate,
    ) -> Result<ObjectId, Error> {
        let (placement, encoded) = {
            let normalized = normalized_header(region)?;
            let props = normalized
                .v2_prefix()
                .ok_or(Error::EditUnsupported(VERSION_TWO_REQUIRED))?;
            let prefix = timestamp_update.update_prefix(props);
            let widths = normalized.widths();
            if let Some(layout) = inspect_extensible_dataspace(&normalized)? {
                let compact_len = prefix.prefix_len_for_messages(layout.messages_len)
                    + layout.messages_len
                    + V2_CHECKSUM_LEN;
                let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0)?;
                if compact_len >= min_len
                    && let Some(tail_plan) =
                        HeaderTailSectorPlan::root(prefix, layout.messages_len, layout.tail_len)
                {
                    let (placement, nil_padding) =
                        self.reserve_object_header_with_sector_tail(tail_plan)?;
                    let encoded = build_reordered_extensible_writer(
                        prefix,
                        &normalized,
                        &layout,
                        nil_padding,
                    )?
                    .serialize()?;
                    (Some(placement), encoded)
                } else {
                    let encoded =
                        build_reordered_extensible_writer(prefix, &normalized, &layout, 0)?
                            .serialize_continuation_capable(widths)?;
                    (None, encoded)
                }
            } else {
                let encoded =
                    encode_continuation_capable_from_records(prefix, widths, &normalized.bytes)?;
                (None, encoded)
            }
        };
        match placement {
            Some(placement) => self
                .place(placement, &encoded)
                .map(PhysicalAddress::new)
                .map(ObjectId::new),
            None => self.place_sector_aligned_object_header(&encoded),
        }
    }

    /// Reads the extension header and replaces its File Space Info message bodies.
    ///
    /// `ext_addr` is an absolute file offset. The replacement is a persistent version 1 message
    /// encoded at the file's widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the header cannot be traversed or has no File
    /// Space Info message. Propagates parsing, source-read, and encoding errors.
    pub(super) fn rewrite_extension_region(
        &self,
        ext_addr: PhysicalAddress,
        info: &FileSpaceInfo,
    ) -> Result<OhRegion, Error> {
        let widths = self.context.widths();
        let region =
            Self::gather_oh_messages(&self.image(), ext_addr, self.context.address_map(), widths)?;
        rewrite_extension_region_bytes(&region, info)
    }

    /// Collects a version 2 header's records into one region for reconstruction.
    ///
    /// Reads each chunk into a bounded buffer and omits continuation records and trailing gaps.
    /// Preserves `widths` and the chunk 0 prefix properties for [`build_v2_object_header`].
    /// Parses continuation addresses and lengths at `widths`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the header cannot be traversed. Propagates
    /// parsing, checksum, and source-read errors from [`visit_oh_chunks`].
    pub(super) fn gather_oh_messages<S: Source + ?Sized>(
        src: &S,
        addr: PhysicalAddress,
        base: AddressMap,
        widths: FormatWidths,
    ) -> Result<OhRegion, Error> {
        gather_records(src, addr, base, widths, HeaderRecords::All)
    }
}

/// Occupied extension records retained under an immutable source borrow.
///
/// NIL and continuation records are omitted. Record flags, creation indexes, and chunk 0 prefix
/// properties are preserved. The caller borrows the source immutably while sizing and encoding
/// replacement File Space Info bodies at the widths supplied to [`Self::read`].
pub(crate) struct ExtensionReconstruction<'a, S: Source + ?Sized> {
    _source: &'a S,
    region: OhRegion,
}

impl<'a, S: Source + ?Sized> ExtensionReconstruction<'a, S> {
    /// Reads occupied version 2 extension records from the physical address `addr`.
    ///
    /// Reads each chunk into a temporary buffer and retains its occupied records in traversal
    /// order. Parses continuation fields at `widths` and resolves their addresses through `base`.
    ///
    /// # Errors
    ///
    /// Returns the traversal errors from [`visit_oh_chunks`].
    pub(crate) fn read(
        src: &'a S,
        addr: PhysicalAddress,
        base: AddressMap,
        widths: FormatWidths,
    ) -> Result<Self, Error> {
        Ok(Self {
            _source: src,
            region: gather_records(src, addr, base, widths, HeaderRecords::Occupied)?,
        })
    }

    /// Replaces every retained File Space Info body without reading the source.
    ///
    /// Encodes the replacements at the widths supplied to [`Self::read`].
    ///
    /// # Errors
    ///
    /// Returns the encoding and missing-message errors from [`rewrite_extension_region_bytes`].
    pub(crate) fn rewrite(&self, info: &FileSpaceInfo) -> Result<OhRegion, Error> {
        rewrite_extension_region_bytes(&self.region, info)
    }
}

/// Owned normalized records, their file widths, and a stamped prefix for allocation planning.
pub(super) struct NormalizedHeader {
    prefix: ObjectHeaderPrefix,
    records: OhRegion,
}

impl NormalizedHeader {
    /// Normalizes attribute information and stamps existing modification and change times.
    ///
    /// Preserves the region's file widths for allocation sizing and serialization.
    ///
    /// # Errors
    ///
    /// Returns normalization errors from [`normalized_header`].
    pub(super) fn new(region: &OhRegion) -> Result<Self, Error> {
        let records = normalized_header(region)?;
        Ok(Self {
            prefix: stamped_prefix(&records)?,
            records,
        })
    }

    /// Measures allocation geometry at the retained region's file widths.
    ///
    /// # Errors
    ///
    /// Returns planning errors from [`ObjectHeaderAllocationGeometry::new`].
    pub(super) fn geometry(&self) -> Result<ObjectHeaderAllocationGeometry<'_>, FormatError> {
        ObjectHeaderAllocationGeometry::new(self.prefix, self.records.widths(), &self.records)
    }
}

fn gather_records<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    base: AddressMap,
    widths: FormatWidths,
    records: HeaderRecords,
) -> Result<OhRegion, Error> {
    let mut out = None;
    visit_oh_chunks(src, addr, base, widths, |chunk| {
        let out = out.get_or_insert_with(|| OhRegion::empty(widths, chunk.props()));
        let layout = chunk.layout();
        let (region, mut p) = chunk.message_region();
        while let Some((msg_type, _body, body_end)) = next_record(layout, region, p)? {
            if msg_type != MessageType::OBJECT_HEADER_CONTINUATION
                && (records == HeaderRecords::All || msg_type != MessageType::NIL)
            {
                out.push_bytes(&region[p..body_end]);
            }
            p = body_end;
        }
        Ok(())
    })?;
    out.ok_or_else(|| FormatError::Internal("object header has no root chunk".into()).into())
}

#[derive(Clone, Copy, PartialEq)]
enum HeaderRecords {
    All,
    Occupied,
}

/// Returns a copy of `region` whose first Data Layout message holds `raw` as its compact data.
///
/// The rewritten record keeps its flags, its creation index, and its layout version. Every
/// other record is copied unchanged, a later Data Layout message included. The compact fields
/// of layout versions 3 and 4 are defined in "The Data Layout Message" of the [format
/// specification, version 4.0][spec].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if `region` lacks a Data Layout message, if the body of a
/// record it reads runs past the end of `region`, if the byte after the version of the first
/// Data Layout message, the layout class in versions 3 and 4, is not the compact class, or if
/// `raw` is longer than [`OBJECT_HEADER_MESSAGE_MAX`] less [`COMPACT_DATA_OFFSET`]. Returns
/// [`Error::Format`] if that byte is the compact class and the version is neither 3 nor 4.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
pub(super) fn rebuild_compact_layout_region(
    region: &OhRegion,
    raw: &[u8],
) -> Result<OhRegion, Error> {
    // This guard applies the compact layout bound to the whole message body
    // the layout becomes (version, class, the 2-byte inline size and the data),
    // and rejects a body that does not fit with `EditUnsupported`.
    let max_body = if region.is_v1() {
        OBJECT_HEADER_V1_MESSAGE_BODY_MAX
    } else {
        OBJECT_HEADER_MESSAGE_MAX
    };
    if raw.len() > max_body - COMPACT_DATA_OFFSET {
        return Err(Error::EditUnsupported(
            "compact dataset data is too large to overwrite in place",
        ));
    }
    // libhdf5 reads the first Data Layout message of a header (`H5O_msg_read_oh`
    // in `H5Omessage.c`, HDF5 2.2.0).
    let splice = region
        .splice_first(MessageType::DATA_LAYOUT)?
        .ok_or(Error::EditUnsupported(
            "compact dataset header has no data-layout message",
        ))?;
    let &[version, LAYOUT_CLASS_COMPACT, ..] = splice.record().body() else {
        return Err(Error::EditUnsupported(
            "compact-layout overwrite found a non-compact data layout",
        ));
    };
    let layout = write::DataLayout::compact(LayoutVersion::try_from(version)?, raw)?;
    Ok(region.with_bytes(splice.replace_typed_body(layout)?))
}

/// Replaces every File Space Info body with a persistent version 1 encoding of `info`.
///
/// Preserves the original record flags, creation indexes, prefix properties, and unrelated
/// bytes. Encodes the replacement bodies at the region's file widths.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or no File Space Info
/// message is present. Returns [`Error::Format`] if `info` cannot be encoded.
pub(crate) fn rewrite_extension_region_bytes(
    region: &OhRegion,
    info: &FileSpaceInfo,
) -> Result<OhRegion, Error> {
    let replacement = write::FileSpaceInfo::new(region.widths(), info)?;
    HeaderRewrite::parse(region)?
        .replace_bodies(&replacement)?
        .ok_or(Error::EditUnsupported(
            "a persisting file's superblock extension has no File Space Info message",
        ))
}

/// The physical ranges of the chunks of a version 2 superblock extension header, in the order the
/// source parser reads them.
///
/// Retains the first error while the source parser completes the header. The caller must finish
/// that parse before calling [`finish`](Self::finish).
pub(super) struct ExtensionAllocations {
    ranges: ExtensionRanges,
    error: Option<Error>,
}

impl ExtensionAllocations {
    pub(super) fn new() -> Self {
        Self {
            ranges: ExtensionRanges::Empty,
            error: None,
        }
    }

    /// Records a chunk's physical range and the first chunk-count or version error.
    pub(super) fn observe(&mut self, chunk: ObjectHeaderChunk<'_>) {
        self.ranges.push(chunk.allocation());
        if self.ranges.len() > MAX_OH_CHUNKS {
            self.error.get_or_insert(Error::EditUnsupported(
                "object header has too many continuation chunks",
            ));
        }
        if chunk.v2_frame().is_none() {
            self.error.get_or_insert(Error::EditUnsupported(
                "an object does not use a version 2 object header",
            ));
        }
    }

    pub(super) fn into_observed_ranges(self) -> ExtensionRanges {
        self.ranges
    }

    /// Returns the observed ranges as a `Vec` on success, or retains them beside the first error
    /// from [`observe`](Self::observe).
    pub(super) fn finish(self) -> (ExtensionRanges, Result<Vec<FileRange>, Error>) {
        match self.error {
            Some(error) => (self.ranges, Err(error)),
            None => (ExtensionRanges::Empty, Ok(self.ranges.into_vec())),
        }
    }
}

/// Inline chunk ranges up to `MAX_OH_CHUNKS`, spilling to a vector beyond that.
#[expect(
    clippy::large_enum_variant,
    variant_size_differences,
    reason = "continuation geometry stays inline within the editor chunk limit until persistence requires a vector"
)]
pub(super) enum ExtensionRanges {
    Empty,
    Many {
        slots: [FileRange; MAX_OH_CHUNKS],
        len: usize,
    },
    Single(FileRange),
    Spilled(Vec<FileRange>),
}

impl ExtensionRanges {
    /// Appends a chunk range, spilling to a vector once the inline array is full.
    fn push(&mut self, range: FileRange) {
        match self {
            Self::Empty => *self = Self::Single(range),
            Self::Single(first) => {
                let mut slots = [*first; MAX_OH_CHUNKS];
                slots[1] = range;
                *self = Self::Many { slots, len: 2 };
            }
            Self::Many { slots, len } => {
                if let Some(slot) = slots.get_mut(*len) {
                    *slot = range;
                    *len += 1;
                } else {
                    let mut spilled = Vec::with_capacity(MAX_OH_CHUNKS + 1);
                    spilled.extend(slots.iter().take(*len).copied());
                    spilled.push(range);
                    *self = Self::Spilled(spilled);
                }
            }
            Self::Spilled(ranges) => ranges.push(range),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Many { len, .. } => *len,
            Self::Single(_) => 1,
            Self::Spilled(ranges) => ranges.len(),
        }
    }

    pub(super) fn into_vec(self) -> Vec<FileRange> {
        match self {
            Self::Empty => Vec::new(),
            Self::Many { slots, len } => slots.iter().take(len).copied().collect(),
            Self::Single(range) => vec![range],
            Self::Spilled(ranges) => ranges,
        }
    }
}

/// A source region whose record boundaries have been checked before rewriting.
///
/// The immutable borrow retains the bytes and prefix properties used during that check.
struct HeaderRewrite<'a> {
    region: &'a OhRegion,
}

impl<'a> HeaderRewrite<'a> {
    /// Checks every record boundary, including records after a possible replacement.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a record extends past the region.
    fn parse(region: &'a OhRegion) -> Result<Self, Error> {
        let mut msg_start = 0;
        while let Some((_, _, body_end)) = region.next_message(msg_start)? {
            msg_start = body_end;
        }
        Ok(Self { region })
    }

    /// Replaces every body of `B::MESSAGE_TYPE`, preserving record metadata and unrelated bytes.
    ///
    /// Returns `None` if the region contains no record of `B::MESSAGE_TYPE`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `body` exceeds the message size limit.
    fn replace_bodies<B: MessageBody>(&self, body: &B) -> Result<Option<OhRegion>, Error> {
        let region = self.region;
        let layout = region
            .v2_layout()
            .ok_or(Error::EditUnsupported(VERSION_TWO_REQUIRED))?;
        let mut out = Vec::with_capacity(region.len());
        let mut msg_start = 0;
        let mut replaced = false;
        while let Some(record) = layout
            .next_message(region, msg_start)
            .map_err(record_error)?
        {
            let range = record.range();
            if record.msg_type() == B::MESSAGE_TYPE {
                HeaderMessage::new(
                    layout,
                    record.flags(),
                    record.creation_index().unwrap_or(0),
                    body,
                )?
                .append_to(&mut out)?;
                replaced = true;
            } else {
                out.extend_from_slice(&region[range.clone()]);
            }
            msg_start = range.end;
        }
        out.extend_from_slice(&region[msg_start..]);
        Ok(replaced.then(|| region.with_bytes(out)))
    }
}

/// Returns the physical chunk 0 message range and parsed prefix properties.
///
/// `prefix` starts at `addr` and contains up to [`OBJECT_HEADER_PREFIX_MAX_LEN`] bytes. The returned
/// [`FileRange`] excludes the prefix and trailing checksum. Both the message region and checksum
/// must end at or before the exclusive physical endpoint `file_end`. The version 2 prefix and chunk
/// fields are defined in "Version 2 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the header is not version 2, the prefix is truncated,
/// or the chunk or its checksum extends past `file_end`. Returns [`Error::Format`] for other
/// prefix errors.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub(super) fn oh_region_at(
    prefix: &[u8],
    addr: PhysicalAddress,
    file_end: PhysicalAddress,
) -> Result<(FileRange, ObjectHeaderPrefix), Error> {
    let addr = addr.get();
    let file_len = file_end.get();
    let parsed = ParsedObjectHeaderPrefix::parse_prefix(prefix).map_err(|err| match err {
        FormatError::InvalidObjectHeaderSignature | FormatError::InvalidObjectHeaderVersion(_) => {
            Error::EditUnsupported(VERSION_TWO_REQUIRED)
        }
        FormatError::UnexpectedEof { .. } => Error::EditUnsupported("truncated object header"),
        err => Error::Format(err),
    })?;
    let region_start = addr
        .checked_add(parsed.consumed().to_u64())
        .ok_or(Error::EditUnsupported("truncated object header"))?;
    // The region is followed by a 4-byte checksum, which must also be present.
    let region_end = region_start
        .checked_add(parsed.chunk0_size())
        .filter(|e| {
            e.checked_add(OBJECT_HEADER_CHECKSUM_SIZE.to_u64())
                .is_some_and(|end| end <= file_len)
        })
        .ok_or(Error::EditUnsupported("truncated object header"))?;
    Ok((
        FileRange::new(
            PhysicalAddress::new(region_start),
            region_end - region_start,
        )?,
        parsed.prefix(),
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum OhChunkKind {
    Continuation,
    Root,
}

/// A bounded version 2 header chunk and its full on-disk extent.
#[derive(Clone)]
pub struct OhChunk {
    /// The complete physical range, including the trailing checksum.
    pub span: FileRange,
    /// Complete on-disk bytes of [`span`](Self::span), including the trailing checksum.
    buf: Vec<u8>,
    /// Offset of the first message within [`buf`](Self::buf).
    messages_start: usize,
    /// End offset of the message region within [`buf`](Self::buf).
    messages_end: usize,
    /// The prefix properties shared by every chunk of the header.
    props: ObjectHeaderPrefix,
    kind: OhChunkKind,
}

impl OhChunk {
    pub(in crate::edit) fn from_root_bytes(
        span: FileRange,
        buf: Vec<u8>,
    ) -> Result<Self, FormatError> {
        if buf.len().to_u64() != span.length() {
            return Err(FormatError::Internal(
                "object header root chunk bytes do not match its span length".into(),
            ));
        }
        let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&buf)?;
        if consumed != buf.len() {
            return Err(FormatError::TrailingMetadataBytes {
                consumed,
                frame_len: buf.len(),
            });
        }
        let records = root.frame().records_range();
        let props = root.prefix().prefix();
        Ok(Self {
            span,
            buf,
            messages_start: records.start,
            messages_end: records.end,
            props,
            kind: OhChunkKind::Root,
        })
    }

    pub(in crate::edit) fn from_continuation_bytes(
        span: FileRange,
        buf: Vec<u8>,
        props: ObjectHeaderPrefix,
    ) -> Result<Self, FormatError> {
        if buf.len().to_u64() != span.length() {
            return Err(FormatError::Internal(
                "object header continuation chunk bytes do not match its span length".into(),
            ));
        }
        let messages =
            ObjectHeaderChunkFrame::parse_continuation(&buf, props.layout)?.records_range();
        Ok(Self {
            span,
            buf,
            messages_start: messages.start,
            messages_end: messages.end,
            props,
            kind: OhChunkKind::Continuation,
        })
    }

    pub(in crate::edit) fn kind(&self) -> OhChunkKind {
        self.kind
    }

    /// Returns the complete on-disk bytes of this chunk, including its checksum.
    pub(in crate::edit) fn raw_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub(in crate::edit) fn root_chunk(&self) -> Result<ObjectHeaderRootChunk<'_>, FormatError> {
        if self.kind != OhChunkKind::Root {
            return Err(FormatError::Internal(
                "a continuation chunk is not an object header root chunk".into(),
            ));
        }
        let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&self.buf)?;
        if consumed != self.buf.len() {
            return Err(FormatError::TrailingMetadataBytes {
                consumed,
                frame_len: self.buf.len(),
            });
        }
        Ok(root)
    }

    /// Returns the chunk bytes and the offset at which its records start.
    ///
    /// The slice ends before the checksum.
    pub(crate) fn message_region(&self) -> (&[u8], usize) {
        (&self.buf[..self.messages_end], self.messages_start)
    }

    /// Returns the record layout parsed from the header's chunk 0 prefix.
    pub(crate) fn layout(&self) -> MessageRecordLayout {
        self.props.layout
    }

    /// Returns the prefix properties shared by every chunk of this header.
    pub(crate) fn props(&self) -> ObjectHeaderPrefix {
        self.props
    }

    /// Returns the record at `msg_start` in the message region, or `None` where fewer bytes remain
    /// than a record prefix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the record extends past the region.
    pub(crate) fn next_record(&self, msg_start: usize) -> Result<Option<MessageRecord<'_>>, Error> {
        self.props
            .layout
            .next_message(&self.buf[..self.messages_end], msg_start)
            .map_err(record_error)
    }
}

/// Reads and verifies chunk 0 at `addr`, returning its complete bytes and message bounds.
fn read_oh_chunk0<S: Source + ?Sized>(src: &S, addr: PhysicalAddress) -> Result<OhChunk, Error> {
    let file_len = src.len();
    let window = file_len
        .saturating_sub(addr.get())
        .min(OBJECT_HEADER_PREFIX_MAX_LEN as u64)
        .to_usize()?;
    let prefix = src.read_metadata_at(addr.get(), window)?;
    read_oh_chunk0_from_prefix(src, addr, &prefix)
}

fn read_oh_chunk0_from_prefix<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    prefix: &[u8],
) -> Result<OhChunk, Error> {
    let file_len = src.len();
    let (region, _) = oh_region_at(prefix, addr, PhysicalAddress::new(file_len))?;
    // `region` ends after `addr`, and `oh_region_at` has checked that the 4-byte
    // checksum past its end is present.
    let span = FileRange::new(
        addr,
        region.end().get() - addr.get() + OBJECT_HEADER_CHECKSUM_SIZE.to_u64(),
    )?;
    let buf = src.read_metadata_at(addr.get(), span.length().to_usize()?)?;
    OhChunk::from_root_bytes(span, buf).map_err(Error::from)
}

/// Reads every chunk of a version 2 header, following continuation records.
///
/// Returns chunk 0 first, followed by continuation chunks in breadth-first order. Retains every
/// chunk buffer and its complete physical range. Parses continuation fields at `widths` and
/// resolves their stored addresses through `base`.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the header is not version 2, a chunk or record extends
/// past its source bounds, or the traversal exceeds `MAX_OH_CHUNKS`. Returns errors from
/// `read_oh_chunk0` and `ContinuationChunk::read`.
pub fn read_oh_chunks<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    base: AddressMap,
    widths: FormatWidths,
) -> Result<Vec<OhChunk>, Error> {
    let mut chunks = Vec::with_capacity(1);
    visit_oh_chunks(src, addr, base, widths, |chunk| {
        chunks.push(chunk);
        Ok(())
    })?;
    Ok(chunks)
}

fn read_oh_chunks_from_prefix<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    prefix: &[u8],
    base: AddressMap,
    widths: FormatWidths,
) -> Result<Vec<OhChunk>, Error> {
    let chunk0 = read_oh_chunk0_from_prefix(src, addr, prefix)?;
    let mut chunks = Vec::with_capacity(1);
    visit_oh_chunks_from_chunk0(src, chunk0, base, widths, |chunk| {
        chunks.push(chunk);
        Ok(())
    })?;
    Ok(chunks)
}

/// Visits version 2 header chunks in breadth-first continuation order.
///
/// Reads the next chunk after the visitor consumes the current chunk. Pending continuations
/// contain complete physical ranges and inherited prefix properties. Parses continuation
/// fields at `widths` before resolving their addresses through `base`.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a chunk or record is unsupported or truncated, or if
/// the traversal exceeds [`MAX_OH_CHUNKS`]. Propagates source-read, address-conversion, parsing,
/// checksum, and visitor errors.
fn visit_oh_chunks<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    base: AddressMap,
    widths: FormatWidths,
    visit: impl FnMut(OhChunk) -> Result<(), Error>,
) -> Result<(), Error> {
    let chunk0 = read_oh_chunk0(src, addr)?;
    visit_oh_chunks_from_chunk0(src, chunk0, base, widths, visit)
}

fn visit_oh_chunks_from_chunk0<S: Source + ?Sized>(
    src: &S,
    mut chunk: OhChunk,
    base: AddressMap,
    widths: FormatWidths,
    mut visit: impl FnMut(OhChunk) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut pending = VecDeque::new();
    let mut count = 1;
    loop {
        let props = chunk.props();
        let layout = props.layout;
        let (region, mut p) = chunk.message_region();
        while let Some(record) = layout.next_message(region, p).map_err(record_error)? {
            p = record.range().end;
            if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
                pending.push_back(ContinuationChunk::parse(
                    record.body_with_origin(),
                    base,
                    widths,
                    props,
                    src.len(),
                )?);
                count += 1;
                if count > MAX_OH_CHUNKS {
                    return Err(Error::EditUnsupported(
                        "object header has too many continuation chunks",
                    ));
                }
            }
        }
        visit(chunk)?;
        let Some(next) = pending.pop_front() else {
            return Ok(());
        };
        chunk = next.read(src)?;
    }
}

/// A continuation's complete physical range and inherited prefix properties.
///
/// The range is resolved from the stored address before reading. Version 2 block framing is
/// defined in "The Object Header Continuation Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation
struct ContinuationChunk {
    span: FileRange,
    props: ObjectHeaderPrefix,
}

impl ContinuationChunk {
    /// Resolves a continuation's complete allocation within `file_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `body` is truncated or the block is out of bounds.
    /// Returns [`Error::Format`] for an undefined address or address-conversion overflow.
    fn parse(
        body: BorrowedBody<'_>,
        base: AddressMap,
        widths: FormatWidths,
        props: ObjectHeaderPrefix,
        file_len: u64,
    ) -> Result<Self, Error> {
        Ok(Self {
            span: Self::parse_span(body, base, widths, file_len)?,
            props,
        })
    }

    /// Resolves a continuation's complete physical range within `file_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if `body` is truncated or the block is out of bounds.
    /// Returns [`Error::Format`] for an undefined address or address-conversion overflow.
    fn parse_span(
        body: BorrowedBody<'_>,
        base: AddressMap,
        widths: FormatWidths,
        file_len: u64,
    ) -> Result<FileRange, Error> {
        let continuation = match ObjectHeaderContinuation::decode(body, widths) {
            Ok(continuation) => continuation.into_value(),
            Err(FormatError::UnexpectedEof { .. }) => {
                return Err(Error::EditUnsupported("malformed continuation message"));
            }
            Err(err) => return Err(Error::Format(err)),
        };
        let len = continuation.length();
        let off = base.to_physical(continuation.address())?;
        off.get()
            .checked_add(len)
            .filter(|&end| end <= file_len && len >= MIN_CONTINUATION_CHUNK_LEN)
            .ok_or(Error::EditUnsupported("continuation block out of bounds"))?;
        FileRange::new(off, len).map_err(Error::from)
    }

    /// Reads and verifies the continuation block, returning its complete bytes and message bounds.
    fn read<S: Source + ?Sized>(self, src: &S) -> Result<OhChunk, Error> {
        let buf = src.read_metadata_at(self.span.start().get(), self.span.length().to_usize()?)?;
        OhChunk::from_continuation_bytes(self.span, buf, self.props).map_err(|err| match err {
            FormatError::InvalidObjectHeaderSignature => {
                Error::EditUnsupported("invalid continuation block signature")
            }
            err => Error::Format(err),
        })
    }
}

/// Returns the type and the body range of the message record at `msg_start` in `region`,
/// as [`MessageRecordLayout::next_message`] reads it.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if the body of the record runs past the end
/// of `region`.
pub(crate) fn next_record(
    layout: MessageRecordLayout,
    region: &[u8],
    msg_start: usize,
) -> Result<Option<(MessageType, usize, usize)>, Error> {
    Ok(layout
        .next_message(region, msg_start)
        .map_err(record_error)?
        .map(|record| {
            let body = record.body_range();
            (record.msg_type(), body.start, body.end)
        }))
}

/// Maps a truncated record to [`Error::EditUnsupported`] and other failures to [`Error::Format`].
pub(super) fn record_error(err: FormatError) -> Error {
    match err {
        FormatError::UnexpectedEof { .. } => {
            Error::EditUnsupported("malformed object header message")
        }
        err => Error::Format(err),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum HeaderRecordFormat {
    V1,
    V2(MessageRecordLayout),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RegionRecord<'a>(RegionRecordInner<'a>);

#[derive(Clone, Copy, Debug)]
enum RegionRecordInner<'a> {
    V1(v1::V1RegionRecord<'a>),
    V2(MessageRecord<'a>),
}

impl<'a> RegionRecord<'a> {
    fn from_v1(record: v1::V1RegionRecord<'a>) -> Self {
        Self(RegionRecordInner::V1(record))
    }

    fn from_v2(record: MessageRecord<'a>) -> Self {
        Self(RegionRecordInner::V2(record))
    }

    pub(crate) fn msg_type(&self) -> MessageType {
        match &self.0 {
            RegionRecordInner::V1(record) => record.msg_type(),
            RegionRecordInner::V2(record) => record.msg_type(),
        }
    }

    pub(crate) fn flags(&self) -> MessageFlags {
        match &self.0 {
            RegionRecordInner::V1(record) => record.flags(),
            RegionRecordInner::V2(record) => record.flags(),
        }
    }

    pub(crate) fn creation_index(&self) -> Option<u16> {
        match &self.0 {
            RegionRecordInner::V1(_) => None,
            RegionRecordInner::V2(record) => record.creation_index(),
        }
    }

    pub(crate) fn range(&self) -> Range<usize> {
        match &self.0 {
            RegionRecordInner::V1(record) => record.range(),
            RegionRecordInner::V2(record) => record.range(),
        }
    }

    pub(crate) fn body_range(&self) -> Range<usize> {
        match &self.0 {
            RegionRecordInner::V1(record) => record.body_range(),
            RegionRecordInner::V2(record) => record.body_range(),
        }
    }

    pub(crate) fn body(&self) -> &'a [u8] {
        match &self.0 {
            RegionRecordInner::V1(record) => record.body(),
            RegionRecordInner::V2(record) => record.body(),
        }
    }

    pub(crate) fn body_with_origin(&self) -> BorrowedBody<'a> {
        match &self.0 {
            RegionRecordInner::V1(record) => record.body_with_origin(),
            RegionRecordInner::V2(record) => record.body_with_origin(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum RegionSplice<'a> {
    V1(v1::V1RecordSplice<'a>),
    V2(RecordSplice<'a>),
}

impl<'a> RegionSplice<'a> {
    pub(super) fn record(&self) -> RegionRecord<'a> {
        match self {
            Self::V1(splice) => RegionRecord::from_v1(splice.record()),
            Self::V2(splice) => RegionRecord::from_v2(*splice.record()),
        }
    }

    pub(super) fn replace_typed_body<B: MessageBody>(
        &self,
        body: B,
    ) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::V1(splice) => splice.replace_typed_body(body),
            Self::V2(splice) => splice.replace_typed_body(body),
        }
    }

    pub(super) fn replace_typed_record<B: MessageBody>(
        &self,
        flags: MessageFlags,
        creation_index: u16,
        body: B,
    ) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::V1(splice) => splice.replace_typed_record(flags, body),
            Self::V2(splice) => splice.replace_typed_record(flags, creation_index, body),
        }
    }

    #[cfg(test)]
    pub(super) fn replace_body(&self, body: &[u8]) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::V1(splice) => splice.replace_record(splice.record().flags(), body),
            Self::V2(splice) => splice.replace_body(body),
        }
    }

    pub(super) fn replace_record(
        &self,
        flags: MessageFlags,
        creation_index: u16,
        body: &[u8],
    ) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::V1(splice) => splice.replace_record(flags, body),
            Self::V2(splice) => splice.replace_record(flags, creation_index, body),
        }
    }
}

#[derive(Clone)]
pub(in crate::edit) enum ObjectHeaderChunks {
    V1(Vec<OhV1Chunk>),
    V2(Vec<OhChunk>),
}

impl ObjectHeaderChunks {
    #[cfg(test)]
    pub(in crate::edit) fn is_v1(&self) -> bool {
        matches!(self, Self::V1(_))
    }

    pub(in crate::edit) fn spans(&self) -> Vec<FileRange> {
        match self {
            Self::V1(chunks) => chunks.iter().map(|chunk| chunk.span).collect(),
            Self::V2(chunks) => chunks.iter().map(|chunk| chunk.span).collect(),
        }
    }

    pub(in crate::edit) fn any_span_overlaps(&self, range: FileRange) -> bool {
        match self {
            Self::V1(chunks) => chunks.iter().any(|chunk| chunk.span.overlaps(range)),
            Self::V2(chunks) => chunks.iter().any(|chunk| chunk.span.overlaps(range)),
        }
    }

    pub(in crate::edit) fn v2_prefix(&self) -> Option<ObjectHeaderPrefix> {
        match self {
            Self::V1(_) => None,
            Self::V2(chunks) => chunks.first().map(OhChunk::props),
        }
    }

    pub(in crate::edit) fn to_region(&self, widths: FormatWidths) -> Result<OhRegion, Error> {
        match self {
            Self::V1(chunks) => OhRegion::from_v1_chunks(chunks, widths),
            Self::V2(chunks) => OhRegion::from_chunks(chunks, widths),
        }
    }

    pub(in crate::edit) fn has_symbol_table(&self) -> Result<bool, Error> {
        self.has_message_matching(|msg_type| msg_type == MessageType::SYMBOL_TABLE)
    }

    pub(in crate::edit) fn describes_group(&self) -> Result<bool, Error> {
        self.has_message_matching(|msg_type| {
            matches!(
                msg_type,
                MessageType::LINK_INFO
                    | MessageType::LINK
                    | MessageType::SYMBOL_TABLE
                    | MessageType::GROUP_INFO
            )
        })
    }

    pub(in crate::edit) fn has_message_matching(
        &self,
        predicate: impl Fn(MessageType) -> bool,
    ) -> Result<bool, Error> {
        match self {
            Self::V1(chunks) => {
                for chunk in chunks {
                    for record in chunk.frame()?.records() {
                        let record = record.map_err(record_error)?;
                        if predicate(record.msg_type()) {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            Self::V2(chunks) => {
                for chunk in chunks {
                    let (_, mut cursor) = chunk.message_region();
                    while let Some(record) = chunk.next_record(cursor)? {
                        if predicate(record.msg_type()) {
                            return Ok(true);
                        }
                        cursor = record.range().end;
                    }
                }
                Ok(false)
            }
        }
    }

    pub(in crate::edit) fn reference_count(&self) -> Result<u32, Error> {
        match self {
            Self::V1(chunks) => {
                let root = chunks.first().ok_or_else(|| {
                    FormatError::Internal("version 1 object header has no root chunk".into())
                })?;
                let prefix = root.prefix().ok_or_else(|| {
                    FormatError::Internal("version 1 object header root chunk has no prefix".into())
                })?;
                Ok(prefix.reference_count())
            }
            Self::V2(chunks) => reference_count::reference_count_in_chunks(chunks)
                .map_err(fixed_v2_counts::V2ReferenceCountError::from)
                .map_err(Error::from),
        }
    }

    pub(in crate::edit) fn is_undersized_chunk0(
        &self,
        widths: FormatWidths,
    ) -> Result<bool, FormatError> {
        match self {
            Self::V1(chunks) => {
                let Some(first) = chunks.first() else {
                    return Ok(false);
                };
                let min_chunk_zero_len =
                    ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0)?.to_u64();
                Ok(first.span.length() < min_chunk_zero_len)
            }
            Self::V2(chunks) => {
                let Some(first) = chunks.first() else {
                    return Ok(false);
                };
                let min_chunk_zero_len =
                    ObjectHeaderContinuedChunkZero::minimum_chunk_len(first.props(), widths, 0)?
                        .to_u64();
                Ok(first.span.length() < min_chunk_zero_len)
            }
        }
    }
}

pub(in crate::edit) fn read_header_chunks<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    base: AddressMap,
    widths: FormatWidths,
) -> Result<ObjectHeaderChunks, Error> {
    let available = src.len().saturating_sub(addr.get());
    if available == 0 {
        return Err(Error::EditUnsupported("truncated object header"));
    }
    let window = available
        .min(OBJECT_HEADER_PREFIX_MAX_LEN.to_u64())
        .to_usize()?;
    let prefix = src.read_metadata_at(addr.get(), window)?;
    if prefix.starts_with(&OHDR_SIGNATURE) {
        return read_oh_chunks_from_prefix(src, addr, &prefix, base, widths)
            .map(ObjectHeaderChunks::V2);
    }
    if prefix.first() == Some(&OBJECT_HEADER_V1_VERSION) {
        return v1::read_oh_v1_chunks_from_prefix(src, addr, &prefix, base, widths)
            .map(ObjectHeaderChunks::V1);
    }
    Err(Error::EditUnsupported(VERSION_TWO_REQUIRED))
}

/// A version 2 message region, its file widths, and its header-prefix properties.
///
/// [`WriteEngine::gather_oh_messages`] collects records into this region, and
/// [`build_v2_object_header`] serializes it. The record layout and optional prefix fields are
/// retained with the file widths when the bytes are replaced. The caller supplies records
/// whose file-width fields are encoded at these widths. The default region is empty, with
/// eight-byte offsets and lengths and default prefix properties.
#[derive(Clone, Debug)]
pub(crate) struct OhRegion {
    widths: FormatWidths,
    bytes: Vec<u8>,
    format: HeaderRegionFormat,
}

impl OhRegion {
    /// Creates a region from records encoded at `widths` and the supplied prefix properties.
    pub(crate) fn new(widths: FormatWidths, bytes: Vec<u8>, props: ObjectHeaderPrefix) -> Self {
        Self {
            widths,
            bytes,
            format: HeaderRegionFormat::V2(props),
        }
    }

    pub(in crate::edit) fn new_v1(widths: FormatWidths, bytes: Vec<u8>) -> Self {
        Self {
            widths,
            bytes,
            format: HeaderRegionFormat::V1,
        }
    }

    pub(in crate::edit) fn empty_v1(widths: FormatWidths) -> Self {
        Self::new_v1(widths, Vec::new())
    }

    pub(in crate::edit) fn from_v1_chunks(
        chunks: &[OhV1Chunk],
        widths: FormatWidths,
    ) -> Result<Self, Error> {
        if chunks.is_empty() {
            return Err(FormatError::Internal("object header has no root chunk".into()).into());
        }
        let mut region = Self::empty_v1(widths);
        for chunk in chunks {
            let frame = chunk.frame()?;
            let records_bytes = frame.records_region();
            let mut position = 0;
            while let Some(record) = v1::next_v1_record(records_bytes, position)? {
                let range = record.range();
                if record.msg_type() != MessageType::OBJECT_HEADER_CONTINUATION {
                    region.push_bytes(&records_bytes[range.clone()]);
                }
                position = range.end;
            }
        }
        Ok(region)
    }

    pub(in crate::edit) fn from_chunks(
        chunks: &[OhChunk],
        widths: FormatWidths,
    ) -> Result<Self, Error> {
        let root = chunks
            .first()
            .ok_or_else(|| FormatError::Internal("object header has no root chunk".into()))?;
        let mut region = Self::empty(widths, root.props());
        for chunk in chunks {
            let (bytes, mut position) = chunk.message_region();
            while let Some(record) = chunk.next_record(position)? {
                let range = record.range();
                if record.msg_type() != MessageType::OBJECT_HEADER_CONTINUATION {
                    region.push_bytes(&bytes[range.clone()]);
                }
                position = range.end;
            }
        }
        Ok(region)
    }

    /// Creates an empty region for records encoded at `widths`.
    pub(super) fn empty(widths: FormatWidths, props: ObjectHeaderPrefix) -> Self {
        Self::new(widths, Vec::new(), props)
    }

    pub(super) fn empty_like(&self) -> Self {
        Self {
            widths: self.widths,
            bytes: Vec::new(),
            format: self.format,
        }
    }

    /// Creates a region with replacement bytes and the same file widths and prefix properties.
    pub(super) fn with_bytes(&self, bytes: Vec<u8>) -> Self {
        Self {
            widths: self.widths,
            bytes,
            format: self.format,
        }
    }

    pub(in crate::edit) fn is_v1(&self) -> bool {
        matches!(self.format, HeaderRegionFormat::V1)
    }

    pub(in crate::edit) fn version(&self) -> ObjectHeaderVersion {
        match self.format {
            HeaderRegionFormat::V1 => ObjectHeaderVersion::One,
            HeaderRegionFormat::V2(_) => ObjectHeaderVersion::Two,
        }
    }

    pub(in crate::edit) fn record_format(&self) -> HeaderRecordFormat {
        match self.format {
            HeaderRegionFormat::V1 => HeaderRecordFormat::V1,
            HeaderRegionFormat::V2(props) => HeaderRecordFormat::V2(props.layout),
        }
    }

    /// Returns the file widths used to encode this region's message bodies.
    pub(crate) fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub(crate) fn v2_prefix(&self) -> Option<ObjectHeaderPrefix> {
        match self.format {
            HeaderRegionFormat::V1 => None,
            HeaderRegionFormat::V2(props) => Some(props),
        }
    }

    pub(crate) fn v2_layout(&self) -> Option<MessageRecordLayout> {
        self.v2_prefix().map(|prefix| prefix.layout)
    }

    /// Returns the type and body range of the record at `msg_start`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the record extends past the region.
    pub(crate) fn next_message(
        &self,
        msg_start: usize,
    ) -> Result<Option<(MessageType, usize, usize)>, Error> {
        Ok(self.next_record(msg_start)?.map(|record| {
            let body = record.body_range();
            (record.msg_type(), body.start, body.end)
        }))
    }

    /// Returns the record at `msg_start`, or `None` where fewer bytes remain than a record prefix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the record extends past the region.
    pub(crate) fn next_record(&self, msg_start: usize) -> Result<Option<RegionRecord<'_>>, Error> {
        match self.format {
            HeaderRegionFormat::V1 => {
                Ok(v1::next_v1_record(&self.bytes, msg_start)?.map(RegionRecord::from_v1))
            }
            HeaderRegionFormat::V2(props) => Ok(props
                .layout
                .next_message(&self.bytes, msg_start)
                .map_err(record_error)?
                .map(RegionRecord::from_v2)),
        }
    }

    /// Selects the first record of `msg_type` for replacement, or returns `None` if absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the body of a record it reads runs past the end of
    /// the region.
    pub(super) fn splice_first(
        &self,
        msg_type: MessageType,
    ) -> Result<Option<RegionSplice<'_>>, Error> {
        match self.format {
            HeaderRegionFormat::V1 => Ok(v1::V1RecordSplice::first(&self.bytes, msg_type)
                .map_err(record_error)?
                .map(RegionSplice::V1)),
            HeaderRegionFormat::V2(props) => {
                Ok(RecordSplice::first(props.layout, &self.bytes, msg_type)
                    .map_err(record_error)?
                    .map(RegionSplice::V2))
            }
        }
    }

    /// Returns a record's attribute creation index, or `None` if it is not stored.
    pub(super) fn creation_index(&self, msg_start: usize) -> Option<u16> {
        match self.format {
            HeaderRegionFormat::V1 => None,
            HeaderRegionFormat::V2(props) => props.layout.creation_index(&self.bytes, msg_start),
        }
    }

    /// Appends records already encoded at this region's file widths and record layout.
    pub(super) fn push_bytes(&mut self, record: &[u8]) {
        self.bytes.extend_from_slice(record);
    }

    /// Appends an inline message encoded with this region's record layout.
    ///
    /// The caller supplies a body prepared at this region's file widths.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`HeaderMessage::new`] and [`HeaderMessage::append_to`].
    pub(super) fn push_message<B: MessageBody>(
        &mut self,
        body: B,
        flags: MessageFlags,
        creation_index: u16,
    ) -> Result<(), FormatError> {
        match self.format {
            HeaderRegionFormat::V1 => HeaderMessageV1::new(flags, body)?.append_to(&mut self.bytes),
            HeaderRegionFormat::V2(props) => {
                HeaderMessage::new(props.layout, flags, creation_index, body)?
                    .append_to(&mut self.bytes)
            }
        }
    }

    /// Appends an encoded body with the supplied message type and flags.
    ///
    /// Writes the creation index when the layout tracks creation order.
    ///
    /// # Errors
    ///
    /// Propagates preparation and append errors from [`HeaderMessage::raw`] and
    /// [`HeaderMessage::append_to`].
    pub(super) fn push_raw_record(
        &mut self,
        msg_type: MessageType,
        flags: MessageFlags,
        creation_index: u16,
        body: &[u8],
    ) -> Result<(), FormatError> {
        match self.format {
            HeaderRegionFormat::V1 => {
                HeaderMessageV1::raw(flags, msg_type, body)?.append_to(&mut self.bytes)
            }
            HeaderRegionFormat::V2(props) => {
                HeaderMessage::raw(props.layout, flags, creation_index, msg_type, body)?
                    .append_to(&mut self.bytes)
            }
        }
    }

    /// Appends `source` with the first record of the body's message type replaced.
    ///
    /// The caller supplies `source` at this region's layout and the body at its file widths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the record type is absent from `source`. Propagates
    /// errors from [`RecordSplice::first`] and [`RecordSplice::replace_typed_body_into`].
    pub(super) fn push_replaced_body<B: MessageBody>(
        &mut self,
        source: &[u8],
        body: B,
    ) -> Result<(), FormatError> {
        match self.format {
            HeaderRegionFormat::V1 => {
                let splice =
                    v1::V1RecordSplice::first(source, B::MESSAGE_TYPE)?.ok_or_else(|| {
                        FormatError::Internal(
                            "the replacement record is absent from its source range".into(),
                        )
                    })?;
                splice.replace_typed_body_into(&mut self.bytes, body)
            }
            HeaderRegionFormat::V2(props) => {
                let splice = RecordSplice::first(props.layout, source, B::MESSAGE_TYPE)?
                    .ok_or_else(|| {
                        FormatError::Internal(
                            "the replacement record is absent from its source range".into(),
                        )
                    })?;
                splice.replace_typed_body_into(&mut self.bytes, body)
            }
        }
    }

    /// Returns the record bytes for a patch that preserves record lengths.
    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Default for OhRegion {
    fn default() -> Self {
        Self::empty(crate::file_writer::WIDTHS, ObjectHeaderPrefix::default())
    }
}

impl core::ops::Deref for OhRegion {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HeaderRegionFormat {
    V1,
    V2(ObjectHeaderPrefix),
}

/// Builds a single-chunk version 2 header with normalized attribute information.
///
/// Calls [`super::attributes::ensure_attribute_info`] before serializing the prefix, records,
/// and checksum.
/// Preserves the prefix's optional fields and updates existing modification and change times
/// when the system clock is available.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region. Propagates other
/// errors from [`super::attributes::ensure_attribute_info`].
pub(crate) fn build_v2_object_header(region: &OhRegion) -> Result<Vec<u8>, Error> {
    build_v2_object_header_verbatim(&normalized_header(region)?)
}

pub(super) fn build_v2_object_header_continuation_capable(
    region: &OhRegion,
    timestamp_update: TimestampUpdate,
) -> Result<Vec<u8>, Error> {
    let normalized = normalized_header(region)?;
    let props = normalized
        .v2_prefix()
        .ok_or(Error::EditUnsupported(VERSION_TWO_REQUIRED))?;
    let prefix = timestamp_update.update_prefix(props);
    let widths = normalized.widths();
    if let Some(layout) = inspect_extensible_dataspace(&normalized)? {
        return Ok(
            build_reordered_extensible_writer(prefix, &normalized, &layout, 0)?
                .serialize_continuation_capable(widths)?,
        );
    }
    encode_continuation_capable_from_records(prefix, widths, &normalized.bytes)
}

pub(in crate::edit) fn extensible_chunked_dataspace_tail_len(
    region: &OhRegion,
    widths: FormatWidths,
) -> Option<usize> {
    let mut dataspace_tail = None;
    let mut chunked_layout = false;
    let mut seen_dataspace = false;
    let mut seen_layout = false;
    let mut position = 0;

    while let Ok(Some(record)) = region.next_record(position) {
        position = record.range().end;
        match record.msg_type() {
            MessageType::DATASPACE if !seen_dataspace => {
                seen_dataspace = true;
                if !record.flags().is_shared()
                    && let Ok(parsed) =
                        DataspaceRecord::decode(record.body_with_origin(), widths.lengths)
                    && parsed.shape().extensible_max_dimensions().is_some()
                {
                    let body_len = record.body().len();
                    let dim_start = parsed.dimension_fields().start;
                    dataspace_tail = body_len
                        .checked_sub(dim_start)
                        .and_then(|remaining| remaining.checked_add(V2_CHECKSUM_LEN));
                }
            }
            MessageType::DATA_LAYOUT if !seen_layout => {
                seen_layout = true;
                if !record.flags().is_shared()
                    && let Ok(DataLayoutInspection::Complete(parsed)) =
                        DataLayout::inspect_prefix(record.body(), widths)
                {
                    chunked_layout = matches!(
                        parsed.into_value().into_layout(),
                        DataLayout::Chunked { .. }
                    );
                }
            }
            _ => {}
        }
        if seen_dataspace && seen_layout {
            break;
        }
    }

    if chunked_layout { dataspace_tail } else { None }
}

struct ExtensibleDataspaceLayout {
    messages_len: usize,
    layout_offset: usize,
    dataspace_offset: usize,
    tail_len: usize,
    nil_before_layout: bool,
}

const V2_CHECKSUM_LEN: usize = size_of::<u32>();

fn inspect_extensible_dataspace(
    region: &OhRegion,
) -> Result<Option<ExtensibleDataspaceLayout>, Error> {
    let Some(dataspace_tail_len) = extensible_chunked_dataspace_tail_len(region, region.widths())
    else {
        return Ok(None);
    };
    let mut messages_len = 0usize;
    let mut layout_span = None;
    let mut dataspace_span = None;
    let mut position = 0;
    while let Some(record) = region.next_record(position)? {
        let range = record.range();
        position = range.end;
        if record.msg_type() == MessageType::NIL {
            continue;
        }
        if record.msg_type() == MessageType::DATA_LAYOUT && layout_span.is_none() {
            layout_span = Some((range.start, range.len()));
        }
        if record.msg_type() == MessageType::DATASPACE && dataspace_span.is_none() {
            dataspace_span = Some((range.start, range.len()));
        }
        messages_len += range.len();
    }
    let (Some((layout_offset, layout_len)), Some((dataspace_offset, dataspace_len))) =
        (layout_span, dataspace_span)
    else {
        return Ok(None);
    };
    let combined_tail_len = layout_len + dataspace_len + V2_CHECKSUM_LEN;
    let (tail_len, nil_before_layout) = if combined_tail_len as u64 <= PHYSICAL_SECTOR_SIZE {
        (combined_tail_len, true)
    } else {
        (dataspace_tail_len, false)
    };
    Ok(Some(ExtensibleDataspaceLayout {
        messages_len,
        layout_offset,
        dataspace_offset,
        tail_len,
        nil_before_layout,
    }))
}

fn build_reordered_extensible_writer(
    prefix: ObjectHeaderPrefix,
    region: &OhRegion,
    layout: &ExtensibleDataspaceLayout,
    nil_padding: usize,
) -> Result<ObjectHeaderWriter, Error> {
    let reserved_len = layout
        .messages_len
        .checked_add(nil_padding)
        .ok_or_else(|| FormatError::OffsetOverflow {
            offset: layout.messages_len.to_u64(),
            length: nil_padding.to_u64(),
        })?;
    let mut writer =
        ObjectHeaderWriter::with_records_and_extra_capacity(prefix, &[], reserved_len)?;
    let mut position = 0;
    while let Some(record) = region.next_record(position)? {
        let range = record.range();
        position = range.end;
        if record.msg_type() == MessageType::NIL
            || range.start == layout.layout_offset
            || range.start == layout.dataspace_offset
        {
            continue;
        }
        writer.append_raw_record(
            record.msg_type(),
            record.body(),
            record.flags(),
            record.creation_index().unwrap_or(0),
        )?;
    }
    let data_layout = region
        .next_record(layout.layout_offset)?
        .ok_or_else(|| FormatError::Internal("extensible data layout record vanished".into()))?;
    if layout.nil_before_layout {
        writer.append_nil_record(nil_padding)?;
        writer.append_raw_record(
            data_layout.msg_type(),
            data_layout.body(),
            data_layout.flags(),
            data_layout.creation_index().unwrap_or(0),
        )?;
    } else {
        writer.append_raw_record(
            data_layout.msg_type(),
            data_layout.body(),
            data_layout.flags(),
            data_layout.creation_index().unwrap_or(0),
        )?;
        writer.append_nil_record(nil_padding)?;
    }
    let dataspace = region
        .next_record(layout.dataspace_offset)?
        .ok_or_else(|| FormatError::Internal("extensible dataspace record vanished".into()))?;
    writer.append_raw_record(
        dataspace.msg_type(),
        dataspace.body(),
        dataspace.flags(),
        dataspace.creation_index().unwrap_or(0),
    )?;
    Ok(writer)
}

fn encode_continuation_capable_from_records(
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    records: &[u8],
) -> Result<Vec<u8>, Error> {
    let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0)?;
    let encoded = prefix.encode_header(records);
    if encoded.len() >= min_len {
        return Ok(encoded);
    }
    let geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, records)?;
    let encoding = geometry.root_chunk_encoding(min_len.to_u64())?;
    let mut padded = vec![0u8; encoding.encoded_len()];
    encoding
        .encode_into(&mut padded)
        .map_err(FormatError::from)?;
    Ok(padded)
}

/// Returns a copy with compact Attribute Info metadata present where required.
///
/// Preserves existing Attribute Info messages, including those naming dense storage.
///
/// # Errors
///
/// Returns [`Error::EditUnsupported`] if a record extends past the region or the next attribute
/// creation index cannot be represented.
fn normalized_header(region: &OhRegion) -> Result<OhRegion, Error> {
    let mut owned = region.clone();
    super::attributes::ensure_attribute_info(&mut owned)?;
    Ok(owned)
}

/// Serializes a normalized region and updates existing modification and change times.
///
/// Preserves access and birth times, and the optional attribute phase-change thresholds.
/// Preserves all timestamps if the system clock is unavailable.
fn build_v2_object_header_verbatim(region: &OhRegion) -> Result<Vec<u8>, Error> {
    Ok(stamped_prefix(region)?.encode_header(region))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum TimestampUpdate {
    CurrentTime,
    Preserve,
    Touch(u32),
}

impl TimestampUpdate {
    pub(in crate::edit) fn resolved_now() -> Self {
        unix_time_now().map_or(Self::Preserve, Self::Touch)
    }

    pub(in crate::edit) fn update_prefix(self, prefix: ObjectHeaderPrefix) -> ObjectHeaderPrefix {
        let now = match self {
            Self::CurrentTime => unix_time_now(),
            Self::Preserve => return prefix,
            Self::Touch(now) => Some(now),
        };
        ObjectHeaderPrefix {
            times: prefix
                .times
                .map(|times| now.map_or(times, |now| times.touched(now))),
            ..prefix
        }
    }
}

/// Returns prefix properties with existing modification and change times updated.
///
/// Preserves access and birth times, and all timestamps if the system clock is unavailable.
fn stamped_prefix(region: &OhRegion) -> Result<ObjectHeaderPrefix, Error> {
    region
        .v2_prefix()
        .map(|props| TimestampUpdate::CurrentTime.update_prefix(props))
        .ok_or(Error::EditUnsupported(VERSION_TWO_REQUIRED))
}

/// Returns the current Unix time, saturated to the timestamp field's maximum.
///
/// Returns `None` if the system clock is before the Unix epoch.
#[cfg(feature = "std")]
pub(super) fn unix_time_now() -> Option<u32> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| u32::try_from(d.as_secs()).unwrap_or(u32::MAX))
}

/// Returns `None` when the system clock is unavailable.
#[cfg(not(feature = "std"))]
pub(super) fn unix_time_now() -> Option<u32> {
    None
}

// "Version 2 Data Object Header Prefix" of the format specification, version 4.0, defines a
// four-byte checksum.
pub(in crate::edit) const OBJECT_HEADER_CHECKSUM_SIZE: usize = 4;

// "The Object Header Continuation Message" of the format specification, version 4.0, defines a
// 4-byte OCHK signature and a 4-byte checksum.
pub(in crate::edit) const MIN_CONTINUATION_CHUNK_LEN: u64 = 8;

/// The traversal limit for header chunks, including cyclic continuation chains.
pub(super) const MAX_OH_CHUNKS: usize = 256;

/// The unsupported-header error used to select parsed-header traversal for other versions.
pub(crate) const VERSION_TWO_REQUIRED: &str = "an object does not use a version 2 object header";

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::AttrValue;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::AttributePhaseChange;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::ObjectTimes;
    use hdf5_pure_space::__private::Extent;
    use rstest::rstest;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use test_util::allocation;
    use test_util::file_space_info as info_bytes;
    use test_util::object_header::v2::HeaderFlags;
    use test_util::widths::Widths;

    use super::*;
    use crate::attribute_request::AttributeName;
    use crate::edit::test_util as edit_test_util;
    use crate::file_space_info::{self, FileSpacePageSize, FileSpaceStrategy};
    use crate::file_writer::WIDTHS;
    use crate::source::BytesSource;

    mod fixture;
    mod reconstruction;

    #[rstest]
    #[case::wide_type(
        MessageType::from_u16(u16::MAX),
        FormatError::ObjectHeaderMessageTypeTooLarge(u16::MAX)
    )]
    #[case::wide_body(
        MessageType::ATTRIBUTE,
        FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::ATTRIBUTE.to_u16(),
            size: OBJECT_HEADER_MESSAGE_MAX + 1,
        },
    )]
    fn editor_preserves_existing_records_after_a_failed_raw_append(
        #[case] message_type: MessageType,
        #[case] error: FormatError,
    ) {
        let original = edit_test_util::fixture_record(
            TRACKED,
            MessageType::from_u16(u16::from(u8::MAX)),
            MessageFlags::MARK_IF_UNKNOWN,
            13,
            b"preserved",
        );
        let mut region = OhRegion::new(
            WIDTHS,
            original.clone(),
            ObjectHeaderPrefix::with_layout(TRACKED),
        );

        assert_eq!(
            region.push_raw_record(
                message_type,
                MessageFlags::NONE,
                0,
                &vec![0; OBJECT_HEADER_MESSAGE_MAX + 1],
            ),
            Err(error)
        );
        assert_eq!(&*region, original);
    }

    #[rstest]
    #[case::one_message(false, vec![1, 2, 3, 4])]
    #[case::repeated_message(true, vec![1, 2, 3, 4])]
    #[case::version_0(false, info_bytes::version_0(
        Widths::EIGHT,
        info_bytes::ALL_PERSIST,
        1,
        &[u64::MAX; info_bytes::VERSION_0_MANAGERS],
    ))]
    fn an_extension_rewrite_preserves_record_metadata_and_unrelated_bytes(
        #[values(MessageRecordLayout::CREATION_ORDER_UNTRACKED, TRACKED)]
        layout: MessageRecordLayout,
        #[case] repeated: bool,
        #[case] source_body: Vec<u8>,
    ) {
        let info = file_space_info::persistent_placeholder(
            FileSpaceStrategy::Page,
            ByteLength::new(7),
            FileSpacePageSize::DEFAULT,
        );
        let body = write::FileSpaceInfo::new(WIDTHS, &info)
            .unwrap()
            .to_bytes()
            .unwrap();
        let props = ObjectHeaderPrefix {
            layout,
            times: Some(ObjectTimes {
                access: 1,
                modification: 2,
                change: 3,
                birth: 4,
            }),
            attribute_phase_change: Some(AttributePhaseChange {
                max_compact: 12,
                min_dense: 5,
            }),
        };
        let region_bytes = |body: &[u8]| {
            [
                edit_test_util::fixture_record(
                    layout,
                    MessageType::DATATYPE,
                    MessageFlags::SHARED,
                    9,
                    &[0xAB; 7],
                ),
                edit_test_util::fixture_record(
                    layout,
                    MessageType::FILE_SPACE_INFO,
                    MessageFlags::FORBID_SHARING | MessageFlags::MARK_IF_UNKNOWN,
                    3,
                    body,
                ),
                edit_test_util::fixture_message(layout, MessageType::GROUP_INFO, &[0; 2]),
                if repeated {
                    edit_test_util::fixture_record(
                        layout,
                        MessageType::FILE_SPACE_INFO,
                        MessageFlags::CONSTANT,
                        11,
                        body,
                    )
                } else {
                    Vec::new()
                },
                vec![0x11, 0x22, 0x33],
            ]
            .concat()
        };
        let source = OhRegion::new(
            crate::file_writer::WIDTHS,
            region_bytes(&source_body),
            props,
        );

        let rewritten = rewrite_extension_region_bytes(&source, &info).unwrap();

        assert_eq!(rewritten.v2_prefix(), Some(props));
        assert_eq!(&rewritten[..], &region_bytes(&body));

        let allocation =
            Extent::new(RelativeAddress::new(1_024), ByteLength::new(131_123)).unwrap();
        let header = NormalizedHeader::new(&rewritten).unwrap();
        let encoded = header
            .geometry()
            .unwrap()
            .into_allocation(allocation.start(), allocation.len().get())
            .unwrap()
            .encode()
            .unwrap();
        let addresses = AddressMap::from_effective_base(BaseAddress::new(4_096));
        let physical = addresses.to_physical(allocation.start()).unwrap();
        let mut image = vec![0; usize::try_from(physical.get()).unwrap()];
        image.extend(encoded);
        let src = BytesSource::new(&image);
        let chunks = read_oh_chunks(&src, physical, addresses, crate::file_writer::WIDTHS).unwrap();
        assert!(chunks.len() > 1);
        assert_eq!(
            chunks.iter().map(|chunk| chunk.span.length()).sum::<u64>(),
            allocation.len().get()
        );
        let actual =
            WriteEngine::gather_oh_messages(&src, physical, addresses, crate::file_writer::WIDTHS)
                .unwrap()
                .without_nil()
                .unwrap();
        assert_eq!(&actual[..], &rewritten.without_nil().unwrap()[..]);
        let actual_props = actual.v2_prefix().unwrap();
        assert_eq!(actual_props.layout, props.layout);
        assert_eq!(
            actual_props.attribute_phase_change,
            props.attribute_phase_change
        );
        let times = actual_props.times.unwrap();
        assert_eq!((times.access, times.birth), (1, 4));
        assert!(times.modification >= 2);
        assert!(times.change >= 3);
    }

    #[rstest]
    #[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED)]
    #[case::tracked(TRACKED)]
    fn allocated_headers_keep_compact_attribute_normalization(#[case] layout: MessageRecordLayout) {
        let message = AttributeName::try_from("audit_counter")
            .unwrap()
            .build_value(&AttrValue::U32(7))
            .unwrap();
        let body = write::AttributeBody::new(&message, WIDTHS)
            .unwrap()
            .to_bytes()
            .unwrap();
        let region = OhRegion::new(
            crate::file_writer::WIDTHS,
            edit_test_util::fixture_record(
                layout,
                MessageType::ATTRIBUTE,
                MessageFlags::NONE,
                17,
                &body,
            ),
            ObjectHeaderPrefix::with_layout(layout),
        );
        assert!(
            region
                .splice_first(MessageType::ATTRIBUTE_INFO)
                .unwrap()
                .is_none()
        );
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let expected = build_v2_object_header(&region).unwrap();
        let expected = WriteEngine::gather_oh_messages(
            &BytesSource::new(expected),
            PhysicalAddress::new(0),
            addresses,
            crate::file_writer::WIDTHS,
        )
        .unwrap();
        let header = NormalizedHeader::new(&region).unwrap();
        let bytes = header
            .geometry()
            .unwrap()
            .into_allocation(RelativeAddress::ZERO, 8_192)
            .unwrap()
            .encode()
            .unwrap();
        let actual = WriteEngine::gather_oh_messages(
            &BytesSource::new(bytes),
            PhysicalAddress::new(0),
            addresses,
            crate::file_writer::WIDTHS,
        )
        .unwrap()
        .without_nil()
        .unwrap();
        assert_eq!(&actual[..], &expected[..]);
        assert!(
            actual
                .splice_first(MessageType::ATTRIBUTE_INFO)
                .unwrap()
                .is_some()
        );
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[rstest]
    #[case::untracked(
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        "untracked_extension_growth"
    )]
    #[case::tracked(TRACKED, "tracked_extension_growth")]
    fn a_growing_extension_rewrite_keeps_the_allocation_count(
        #[case] layout: MessageRecordLayout,
        #[case] measurement: &'static str,
    ) {
        let old_body = info_bytes::version_0(
            Widths::EIGHT,
            info_bytes::ALL_PERSIST,
            1,
            &[u64::MAX; info_bytes::VERSION_0_MANAGERS],
        );
        let source = OhRegion::new(
            crate::file_writer::WIDTHS,
            [
                edit_test_util::fixture_message(layout, MessageType::FILE_SPACE_INFO, &old_body),
                edit_test_util::fixture_message(layout, MessageType::NIL, &[0; 2]),
            ]
            .concat(),
            ObjectHeaderPrefix::with_layout(layout),
        );
        let info = file_space_info::persistent_placeholder(
            FileSpaceStrategy::FsmAggr,
            ByteLength::new(1),
            FileSpacePageSize::DEFAULT,
        );

        let (rewritten, measured) = allocation::measure(measurement, || {
            rewrite_extension_region_bytes(&source, &info).unwrap()
        });

        assert_eq!(measured.blocks, 2, "{measured}");
        let new_body = write::FileSpaceInfo::new(WIDTHS, &info)
            .unwrap()
            .to_bytes()
            .unwrap();
        assert_eq!(
            &rewritten[..],
            &[
                edit_test_util::fixture_message(layout, MessageType::FILE_SPACE_INFO, &new_body),
                edit_test_util::fixture_message(layout, MessageType::NIL, &[0; 2]),
            ]
            .concat(),
        );
    }

    #[rstest]
    #[case::before_replacement(false)]
    #[case::after_replacement(true)]
    fn an_extension_rewrite_rejects_a_record_past_the_source_region(
        #[values(MessageRecordLayout::CREATION_ORDER_UNTRACKED, TRACKED)]
        layout: MessageRecordLayout,
        #[case] after_replacement: bool,
    ) {
        let info = file_space_info::persistent_placeholder(
            FileSpaceStrategy::Page,
            ByteLength::new(7),
            FileSpacePageSize::DEFAULT,
        );
        let mut bytes = if after_replacement {
            edit_test_util::fixture_message(layout, MessageType::FILE_SPACE_INFO, &[1, 2])
        } else {
            Vec::new()
        };
        let mut malformed =
            edit_test_util::fixture_message(layout, MessageType::GROUP_INFO, &[0; 2]);
        malformed.pop();
        bytes.extend_from_slice(&malformed);
        let source = OhRegion::new(
            crate::file_writer::WIDTHS,
            bytes,
            ObjectHeaderPrefix::with_layout(layout),
        );

        let err = rewrite_extension_region_bytes(&source, &info).unwrap_err();

        let Error::EditUnsupported(reason) = err else {
            panic!("expected EditUnsupported, got {err:?}");
        };
        assert_eq!(reason, "malformed object header message");
    }

    #[rstest]
    fn an_extension_without_file_space_info_is_rejected(
        #[values(MessageRecordLayout::CREATION_ORDER_UNTRACKED, TRACKED)]
        layout: MessageRecordLayout,
    ) {
        let info = file_space_info::persistent_placeholder(
            FileSpaceStrategy::Page,
            ByteLength::new(7),
            FileSpacePageSize::DEFAULT,
        );
        let source = OhRegion::new(
            crate::file_writer::WIDTHS,
            edit_test_util::fixture_message(layout, MessageType::GROUP_INFO, &[0; 2]),
            ObjectHeaderPrefix::with_layout(layout),
        );

        let err = rewrite_extension_region_bytes(&source, &info).unwrap_err();

        let Error::EditUnsupported(reason) = err else {
            panic!("expected EditUnsupported, got {err:?}");
        };
        assert_eq!(
            reason,
            "a persisting file's superblock extension has no File Space Info message"
        );
    }

    #[rstest]
    #[case::paged_index(test_util::paged_index::paged_index())]
    #[case::generic_large(test_util::generic_large::generic_large())]
    fn an_extension_keeps_its_unmodified_record_bytes(#[case] image: Vec<u8>) {
        let source = BytesSource::new(image);
        crate::edit::test_util::assert_extension_records(&source);
    }

    const TRACKED: MessageRecordLayout =
        MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0);
}
