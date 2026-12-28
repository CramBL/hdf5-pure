use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::ObjectHeaderAllocationGeometry;
use hdf5_pure_format::__private::ObjectHeaderContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderPrefix;

use super::{MIN_CONTINUATION_CHUNK_LEN, OhChunkKind};
use crate::edit::commit::fixed_header::LiveWrite;
use crate::error::{Error, FormatError};

pub(super) fn encode_uncontinued_block_in_place(
    span: FileRange,
    kind: OhChunkKind,
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    records: &[u8],
) -> Result<InPlaceOutcome, Error> {
    if !span.within_single_physical_sector() {
        return Ok(InPlaceOutcome::Declined(
            InPlaceDecline::StraddlesPhysicalSector,
        ));
    }
    match kind {
        OhChunkKind::Root => {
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
        OhChunkKind::Continuation => {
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
pub(in crate::edit) enum InPlaceOutcome {
    Declined(InPlaceDecline),
    Encoded(LiveWrite),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum InPlaceDecline {
    ExceedsBlockLength,
    StraddlesPhysicalSector,
    UnrepresentablePadding,
}

#[cfg(test)]
mod tests;
