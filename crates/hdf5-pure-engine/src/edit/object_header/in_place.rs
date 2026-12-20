use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::ObjectHeaderAllocationGeometry;
use hdf5_pure_format::__private::ObjectHeaderAnchor;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderPrefix;

use super::{MIN_CONTINUATION_CHUNK_LEN, OhChunk, OhChunkKind, OhRegion, TimestampUpdate};
use crate::edit::commit::fixed_header::LiveWrite;
use crate::error::{Error, FormatError};

#[derive(Debug, Default)]
pub(in crate::edit) struct InPlaceRewriteBatch {
    blocks: BTreeMap<PhysicalAddress, V2HeaderBlock>,
}

impl InPlaceRewriteBatch {
    pub(in crate::edit) fn new() -> Self {
        Self::default()
    }

    pub(in crate::edit) fn edit_chunk(
        &mut self,
        chunk: &OhChunk,
        widths: FormatWidths,
        edit: impl FnOnce(&mut V2HeaderBlock) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let start = chunk.span.start();
        if let Some(existing) = self.blocks.get_mut(&start) {
            if !existing.matches_chunk(chunk, widths) {
                return Err(FormatError::Internal(
                    "conflicting metadata for the same object header block".into(),
                )
                .into());
            }
            return edit(existing);
        }
        self.require_disjoint(chunk.span)?;
        let mut block = V2HeaderBlock::from_chunk(chunk, widths)?;
        edit(&mut block)?;
        self.blocks.insert(start, block);
        Ok(())
    }

    pub(in crate::edit) fn encode_all(&self) -> Result<BatchInPlaceOutcome, Error> {
        let mut writes = Vec::with_capacity(self.blocks.len());
        for block in self.blocks.values() {
            match block.encode_in_place()? {
                InPlaceOutcome::Encoded(write) => writes.push(write),
                InPlaceOutcome::Declined(reason) => {
                    return Ok(BatchInPlaceOutcome::Declined {
                        span: block.span(),
                        reason,
                    });
                }
            }
        }
        Ok(BatchInPlaceOutcome::Encoded(writes))
    }

    pub(in crate::edit) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub(in crate::edit) fn len(&self) -> usize {
        self.blocks.len()
    }

    fn require_disjoint(&self, span: FileRange) -> Result<(), FormatError> {
        if let Some((_, previous)) = self.blocks.range(..span.start()).next_back()
            && previous.span().overlaps(span)
        {
            return Err(FormatError::Internal(
                "in-place object header blocks overlap".into(),
            ));
        }
        if let Some((_, next)) = self.blocks.range(span.start()..).next()
            && next.span().overlaps(span)
        {
            return Err(FormatError::Internal(
                "in-place object header blocks overlap".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(in crate::edit) struct V2HeaderBlock {
    span: FileRange,
    kind: OhChunkKind,
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    continuation: BlockContinuation,
    records: OhRegion,
}

impl V2HeaderBlock {
    pub(in crate::edit) fn from_chunk(
        chunk: &OhChunk,
        widths: FormatWidths,
    ) -> Result<Self, Error> {
        if chunk.span.length() == 0 {
            return Err(FormatError::Internal("an object header block is empty".into()).into());
        }
        let props = chunk.props();
        let (region, mut position) = chunk.message_region();
        let mut records = OhRegion::empty(widths, props);
        let mut continuation = BlockContinuation::None;
        while let Some(record) = chunk.next_record(position)? {
            let range = record.range();
            position = range.end;
            match record.msg_type() {
                MessageType::NIL => {}
                MessageType::OBJECT_HEADER_CONTINUATION => {
                    let parsed =
                        match ObjectHeaderContinuation::decode(record.body_with_origin(), widths) {
                            Ok(parsed) => parsed,
                            Err(FormatError::UnexpectedEof { .. }) => {
                                return Err(Error::EditUnsupported(
                                    "malformed continuation message",
                                ));
                            }
                            Err(error) => return Err(error.into()),
                        };
                    if parsed.value().length() < MIN_CONTINUATION_CHUNK_LEN {
                        return Err(Error::EditUnsupported("continuation block out of bounds"));
                    }
                    let canonical = parsed.tail().is_empty()
                        && record.flags() == MessageFlags::NONE
                        && record.creation_index().unwrap_or(0) == 0;
                    continuation = match (continuation, canonical) {
                        (BlockContinuation::None, true) => {
                            BlockContinuation::Single(parsed.into_value())
                        }
                        _ => BlockContinuation::Unsupported,
                    };
                }
                _ => {
                    records.push_bytes(&region[range]);
                }
            }
        }
        Ok(Self {
            span: chunk.span,
            kind: chunk.kind(),
            prefix: props,
            widths,
            continuation,
            records,
        })
    }

    pub(in crate::edit) fn records_mut(&mut self) -> &mut OhRegion {
        &mut self.records
    }

    pub(in crate::edit) fn replace_records(
        &mut self,
        records: OhRegion,
    ) -> Result<(), FormatError> {
        if records.widths() != self.widths || records.layout() != self.prefix.layout {
            return Err(FormatError::Internal(
                "replacement records do not match the object header block layout".into(),
            ));
        }
        self.records = records;
        Ok(())
    }

    pub(in crate::edit) fn apply_timestamp_update(
        &mut self,
        update: TimestampUpdate,
    ) -> Result<(), FormatError> {
        if update == TimestampUpdate::Preserve {
            return Ok(());
        }
        if self.kind != OhChunkKind::Root {
            return Err(FormatError::Internal(
                "only chunk 0 stores object header timestamps".into(),
            ));
        }
        self.prefix = update.update_prefix(self.prefix);
        Ok(())
    }

    pub(in crate::edit) fn span(&self) -> FileRange {
        self.span
    }

    pub(in crate::edit) fn kind(&self) -> OhChunkKind {
        self.kind
    }

    pub(in crate::edit) fn is_root(&self) -> bool {
        self.kind == OhChunkKind::Root
    }

    pub(in crate::edit) fn prefix(&self) -> ObjectHeaderPrefix {
        self.prefix
    }

    pub(in crate::edit) fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub(in crate::edit) fn continuation(&self) -> Option<ObjectHeaderContinuation> {
        match self.continuation {
            BlockContinuation::Single(continuation) => Some(continuation),
            BlockContinuation::None | BlockContinuation::Unsupported => None,
        }
    }

    pub(in crate::edit) fn records(&self) -> &OhRegion {
        &self.records
    }

    pub(in crate::edit) fn encode_in_place(&self) -> Result<InPlaceOutcome, Error> {
        encode_block_in_place(
            self.span,
            self.kind,
            self.prefix,
            self.widths,
            self.continuation,
            &self.records,
        )
    }

    fn matches_chunk(&self, chunk: &OhChunk, widths: FormatWidths) -> bool {
        let props = chunk.props();
        self.span == chunk.span
            && self.kind == chunk.kind()
            && self.widths == widths
            && self.prefix.layout == props.layout
            && self.prefix.attribute_phase_change == props.attribute_phase_change
            && self.prefix.times.is_some() == props.times.is_some()
    }
}

pub(super) fn encode_uncontinued_block_in_place(
    span: FileRange,
    kind: OhChunkKind,
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    records: &[u8],
) -> Result<InPlaceOutcome, Error> {
    encode_block_in_place(span, kind, prefix, widths, BlockContinuation::None, records)
}

fn encode_block_in_place(
    span: FileRange,
    kind: OhChunkKind,
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    continuation: BlockContinuation,
    records: &[u8],
) -> Result<InPlaceOutcome, Error> {
    if !span.within_single_physical_sector() {
        return Ok(InPlaceOutcome::Declined(
            InPlaceDecline::StraddlesPhysicalSector,
        ));
    }
    let next = match continuation {
        BlockContinuation::None => None,
        BlockContinuation::Single(continuation) => Some(continuation),
        BlockContinuation::Unsupported => {
            return Ok(InPlaceOutcome::Declined(
                InPlaceDecline::UnsupportedContinuation,
            ));
        }
    };
    match (kind, next) {
        (OhChunkKind::Root, None) => {
            let geometry = ObjectHeaderAllocationGeometry::new(prefix, widths, records)?;
            match geometry.root_chunk_encoding(span.length()) {
                Ok(encoding) => finish_in_place_encoding(span, encoding),
                Err(FormatError::InvalidObjectHeaderChunkLength { index: 0, .. }) => {
                    Ok(InPlaceOutcome::Declined(classify_root_decline(
                        span,
                        prefix.layout,
                        records,
                        &geometry,
                    )?))
                }
                Err(error) => Err(error.into()),
            }
        }
        (OhChunkKind::Root, Some(continuation)) => {
            match ObjectHeaderAnchor::with_smallest_size_width(
                prefix,
                widths,
                span.length(),
                records,
                continuation,
            ) {
                Ok(anchor) => finish_in_place_encoding(span, anchor),
                Err(FormatError::InvalidObjectHeaderChunkLength { index: 0, .. }) => {
                    Ok(InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength))
                }
                Err(error) => Err(error.into()),
            }
        }
        (OhChunkKind::Continuation, None) => {
            match ObjectHeaderContinuationChunk::with_length(
                prefix.layout,
                widths,
                span.length(),
                records,
            ) {
                Ok(chunk) => finish_in_place_encoding(span, chunk),
                Err(FormatError::InvalidObjectHeaderChunkLength { index: 1, .. }) => {
                    Ok(InPlaceOutcome::Declined(classify_continuation_decline(
                        span,
                        prefix.layout,
                        records,
                    )?))
                }
                Err(error) => Err(error.into()),
            }
        }
        (OhChunkKind::Continuation, Some(continuation)) => {
            match ObjectHeaderContinuationChunk::with_continuation(
                prefix.layout,
                widths,
                span.length(),
                records,
                continuation,
            ) {
                Ok(chunk) => finish_in_place_encoding(span, chunk),
                Err(FormatError::InvalidObjectHeaderChunkLength { index: 1, .. }) => {
                    Ok(InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength))
                }
                Err(error) => Err(error.into()),
            }
        }
    }
}

fn finish_in_place_encoding(
    span: FileRange,
    encoding: impl Encode<Error: Into<FormatError>>,
) -> Result<InPlaceOutcome, Error> {
    let bytes = encoding.to_bytes()?;
    if bytes.len().to_u64() != span.length() {
        return Err(FormatError::Internal(
            "in-place object header encoding changed the block length".into(),
        )
        .into());
    }
    Ok(InPlaceOutcome::Encoded(LiveWrite::new(
        span.start(),
        bytes,
    )?))
}

fn classify_root_decline(
    span: FileRange,
    layout: MessageRecordLayout,
    records: &[u8],
    geometry: &ObjectHeaderAllocationGeometry<'_>,
) -> Result<InPlaceDecline, Error> {
    if has_non_nil_record(layout, records)? {
        return Ok(InPlaceDecline::ExceedsBlockLength);
    }
    let min_empty_len = geometry
        .root_chunk_lengths(false)
        .next()
        .map_or(u64::MAX, |range| *range.start());
    Ok(if span.length() < min_empty_len {
        InPlaceDecline::ExceedsBlockLength
    } else {
        InPlaceDecline::UnrepresentablePadding
    })
}

fn classify_continuation_decline(
    span: FileRange,
    layout: MessageRecordLayout,
    records: &[u8],
) -> Result<InPlaceDecline, Error> {
    if has_non_nil_record(layout, records)? {
        return Ok(InPlaceDecline::ExceedsBlockLength);
    }
    Ok(if span.length() < MIN_CONTINUATION_CHUNK_LEN {
        InPlaceDecline::ExceedsBlockLength
    } else {
        InPlaceDecline::UnrepresentablePadding
    })
}

fn has_non_nil_record(layout: MessageRecordLayout, records: &[u8]) -> Result<bool, Error> {
    let mut position = 0;
    while let Some(record) = layout
        .next_message(records, position)
        .map_err(super::record_error)?
    {
        position = record.range().end;
        if record.msg_type() != MessageType::NIL {
            return Ok(true);
        }
    }
    Ok(false)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::edit) enum BatchInPlaceOutcome {
    Declined {
        span: FileRange,
        reason: InPlaceDecline,
    },
    Encoded(Vec<LiveWrite>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::edit) enum InPlaceOutcome {
    Declined(InPlaceDecline),
    Encoded(LiveWrite),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum InPlaceDecline {
    ExceedsBlockLength,
    StraddlesPhysicalSector,
    UnrepresentablePadding,
    UnsupportedContinuation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BlockContinuation {
    None,
    Single(ObjectHeaderContinuation),
    Unsupported,
}

#[cfg(test)]
mod tests;
