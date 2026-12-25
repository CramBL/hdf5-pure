use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageBody;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_PREFIX_LEN;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_PROBE_LEN;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderV1ChunkFrame;
use hdf5_pure_format::__private::ObjectHeaderV1ContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderV1LengthProbe;
use hdf5_pure_format::__private::ObjectHeaderV1MessageRecord;
use hdf5_pure_format::__private::ObjectHeaderV1Prefix;
use hdf5_pure_format::__private::ObjectHeaderV1RootBlock;
use hdf5_pure_format::__private::ObjectHeaderV1RootChunk;
use hdf5_pure_format::__private::write::HeaderMessageV1;
use hdf5_pure_metadata::__private::AddressMap;

use super::{MAX_OH_CHUNKS, OhChunkKind, OhRegion, record_error};
use crate::error::{Error, FormatError};
use crate::source::Source;

#[derive(Clone)]
pub(in crate::edit) struct OhV1Chunk {
    pub(in crate::edit) span: FileRange,
    buf: Vec<u8>,
    prefix: Option<ObjectHeaderV1Prefix>,
    record_count: u16,
}

impl OhV1Chunk {
    pub(in crate::edit) fn from_root_bytes(
        span: FileRange,
        buf: Vec<u8>,
    ) -> Result<Self, FormatError> {
        if buf.len().to_u64() != span.length() {
            return Err(FormatError::Internal(
                "version 1 object header root chunk bytes do not match its span length".into(),
            ));
        }
        let root = ObjectHeaderV1RootChunk::decode_frame(&buf, ())?;
        let prefix = *root.prefix();
        let record_count = validate_v1_frame_records(root.frame())?;
        Ok(Self {
            span,
            buf,
            prefix: Some(prefix),
            record_count,
        })
    }

    pub(in crate::edit) fn from_continuation_bytes(
        span: FileRange,
        buf: Vec<u8>,
    ) -> Result<Self, FormatError> {
        if buf.len().to_u64() != span.length() {
            return Err(FormatError::Internal(
                "version 1 object header continuation chunk bytes do not match its span length"
                    .into(),
            ));
        }
        if buf.len() < OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN
            || !buf.len().is_multiple_of(V1_MESSAGE_ALIGNMENT)
        {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: span.length(),
            });
        }
        let frame = ObjectHeaderV1ChunkFrame::decode_frame(&buf, ())?;
        let record_count = validate_v1_frame_records(frame)?;
        Ok(Self {
            span,
            buf,
            prefix: None,
            record_count,
        })
    }

    pub(in crate::edit) fn kind(&self) -> OhChunkKind {
        if self.prefix.is_some() {
            OhChunkKind::Root
        } else {
            OhChunkKind::Continuation
        }
    }

    pub(in crate::edit) fn raw_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub(in crate::edit) fn prefix(&self) -> Option<ObjectHeaderV1Prefix> {
        self.prefix
    }

    pub(in crate::edit) fn record_count(&self) -> u16 {
        self.record_count
    }

    pub(in crate::edit) fn root_chunk(&self) -> Result<ObjectHeaderV1RootChunk<'_>, FormatError> {
        if self.prefix.is_none() {
            return Err(FormatError::Internal(
                "a continuation chunk is not a version 1 object header root chunk".into(),
            ));
        }
        ObjectHeaderV1RootChunk::decode_frame(&self.buf, ())
    }

    pub(in crate::edit) fn frame(&self) -> Result<ObjectHeaderV1ChunkFrame<'_>, FormatError> {
        if self.prefix.is_some() {
            Ok(self.root_chunk()?.frame())
        } else {
            ObjectHeaderV1ChunkFrame::decode_frame(&self.buf, ())
        }
    }

    pub(in crate::edit) fn with_reference_count(
        &self,
        reference_count: u32,
    ) -> Result<Self, FormatError> {
        if self.prefix.is_none() {
            return Err(FormatError::Internal(
                "only chunk 0 stores the version 1 reference count".into(),
            ));
        }
        let mut buf = self.buf.clone();
        let start = OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET.to_usize()?;
        buf[start..start + 4].copy_from_slice(&reference_count.to_le_bytes());
        Self::from_root_bytes(self.span, buf)
    }

    pub(in crate::edit) fn with_patched_range(
        &self,
        offset: PhysicalAddress,
        bytes: &[u8],
    ) -> Result<Self, FormatError> {
        let rel_start = offset
            .get()
            .checked_sub(self.span.start().get())
            .ok_or_else(|| {
                FormatError::Internal("in-place write starts before version 1 chunk".into())
            })?
            .to_usize()?;
        let rel_end = rel_start.checked_add(bytes.len()).ok_or_else(|| {
            FormatError::Internal("in-place write end overflows version 1 chunk".into())
        })?;
        if rel_end > self.buf.len() {
            return Err(FormatError::Internal(
                "in-place write extends past version 1 chunk".into(),
            ));
        }
        let mut buf = self.buf.clone();
        buf[rel_start..rel_end].copy_from_slice(bytes);
        if self.prefix.is_some() {
            Self::from_root_bytes(self.span, buf)
        } else {
            Self::from_continuation_bytes(self.span, buf)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::edit) struct V1RegionRecord<'a> {
    record: ObjectHeaderV1MessageRecord<'a>,
    start: usize,
    end: usize,
}

impl<'a> V1RegionRecord<'a> {
    pub(in crate::edit) fn msg_type(&self) -> MessageType {
        self.record.msg_type()
    }

    pub(in crate::edit) fn flags(&self) -> MessageFlags {
        self.record.flags()
    }

    pub(in crate::edit) fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    pub(in crate::edit) fn body_range(&self) -> Range<usize> {
        self.start + OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN..self.end
    }

    pub(in crate::edit) fn body(&self) -> &'a [u8] {
        self.record.body()
    }

    pub(in crate::edit) fn body_with_origin(&self) -> BorrowedBody<'a> {
        self.record.body_with_origin()
    }
}

#[derive(Clone, Debug)]
pub(in crate::edit) struct V1RecordSplice<'a> {
    region: &'a [u8],
    record: V1RegionRecord<'a>,
}

impl<'a> V1RecordSplice<'a> {
    pub(super) fn first(
        region: &'a [u8],
        msg_type: MessageType,
    ) -> Result<Option<Self>, FormatError> {
        let mut position = 0;
        while let Some(record) = next_v1_record_raw(region, position)? {
            if record.msg_type() == msg_type {
                return Ok(Some(Self { region, record }));
            }
            position = record.end;
        }
        Ok(None)
    }

    pub(in crate::edit) fn record(&self) -> V1RegionRecord<'a> {
        self.record
    }

    pub(in crate::edit) fn replace_typed_body<B: MessageBody>(
        &self,
        body: B,
    ) -> Result<Vec<u8>, FormatError> {
        self.replace_typed_record(self.record.flags(), body)
    }

    pub(in crate::edit) fn replace_typed_record<B: MessageBody>(
        &self,
        flags: MessageFlags,
        body: B,
    ) -> Result<Vec<u8>, FormatError> {
        let replacement = HeaderMessageV1::new(flags, body)?;
        self.replace_with_encoder(&replacement)
    }

    pub(in crate::edit) fn replace_record(
        &self,
        flags: MessageFlags,
        body: &[u8],
    ) -> Result<Vec<u8>, FormatError> {
        let replacement = HeaderMessageV1::raw(flags, self.record.msg_type(), body)?;
        self.replace_with_encoder(&replacement)
    }

    pub(super) fn replace_typed_body_into<B: MessageBody>(
        &self,
        output: &mut Vec<u8>,
        body: B,
    ) -> Result<(), FormatError> {
        let replacement = HeaderMessageV1::new(self.record.flags(), body)?;
        output.extend_from_slice(&self.region[..self.record.start]);
        replacement.append_to(output)?;
        output.extend_from_slice(&self.region[self.record.end..]);
        Ok(())
    }

    fn replace_with_encoder<E: Encode<Error = FormatError>>(
        &self,
        replacement: &E,
    ) -> Result<Vec<u8>, FormatError> {
        let prefix = &self.region[..self.record.start];
        let suffix = &self.region[self.record.end..];
        let total = prefix.len() + replacement.encoded_len() + suffix.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(prefix);
        let start = out.len();
        out.resize(start + replacement.encoded_len(), 0);
        replacement.encode_into(&mut out[start..])?;
        out.extend_from_slice(suffix);
        Ok(out)
    }
}

#[cfg(test)]
pub(in crate::edit) fn read_oh_v1_chunks<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    base: AddressMap,
    widths: FormatWidths,
) -> Result<Vec<OhV1Chunk>, Error> {
    let available = src.len().saturating_sub(addr.get());
    let probe_len = available
        .min(OBJECT_HEADER_V1_PROBE_LEN.to_u64())
        .to_usize()?;
    let prefix = src.read_metadata_at(addr.get(), probe_len)?;
    read_oh_v1_chunks_from_prefix(src, addr, &prefix, base, widths)
}

pub(in crate::edit) fn read_oh_v1_chunks_from_prefix<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    prefix: &[u8],
    base: AddressMap,
    widths: FormatWidths,
) -> Result<Vec<OhV1Chunk>, Error> {
    let root = read_oh_v1_chunk0_from_prefix(src, addr, prefix)?;
    let declared_messages = usize::from(
        root.prefix()
            .ok_or_else(|| FormatError::Internal("version 1 root chunk has no prefix".into()))?
            .message_count(),
    );
    let mut chunks = Vec::with_capacity(1);
    let mut pending = VecDeque::new();
    let mut chunk_count = 1usize;
    let mut total_records = 0usize;
    let mut current = root;

    loop {
        let frame = current.frame()?;
        for record in frame.records() {
            let record = record.map_err(record_error)?;
            total_records += 1;
            if let Some(id) = record.msg_type().unknown_id()
                && record.flags().must_be_understood(AccessMode::ReadWrite)
            {
                return Err(FormatError::UnsupportedMessage(id).into());
            }
            if record.msg_type() == MessageType::OBJECT_REFERENCE_COUNT {
                return Err(FormatError::UnsupportedMessage(
                    MessageType::OBJECT_REFERENCE_COUNT.to_u16(),
                )
                .into());
            }
            if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
                let span =
                    parse_v1_continuation_span(record.body_with_origin(), base, widths, src.len())?;
                pending.push_back(span);
                chunk_count += 1;
                if chunk_count > MAX_OH_CHUNKS {
                    return Err(Error::EditUnsupported(
                        "object header has too many continuation chunks",
                    ));
                }
            }
        }
        chunks.push(current);
        let Some(next_span) = pending.pop_front() else {
            break;
        };
        let buf = src.read_metadata_at(next_span.start().get(), next_span.length().to_usize()?)?;
        current = OhV1Chunk::from_continuation_bytes(next_span, buf)?;
    }

    // H5O__cache_deserialize in H5Ocache.c, HDF5 2.2.0, rejects a version 1 header whose prefix
    // declares fewer messages than its chunks contain.
    if total_records > declared_messages {
        return Err(Error::EditUnsupported(
            "object header message count is smaller than its records",
        ));
    }

    Ok(chunks)
}

pub(super) fn next_v1_record(
    region: &[u8],
    msg_start: usize,
) -> Result<Option<V1RegionRecord<'_>>, Error> {
    next_v1_record_raw(region, msg_start).map_err(record_error)
}

pub(in crate::edit) fn build_v1_object_header_continuation_capable(
    region: &OhRegion,
    reference_count: u32,
) -> Result<Vec<u8>, Error> {
    if !region.is_v1() {
        return Err(FormatError::Internal(
            "version 1 object header builder requires a version 1 message region".into(),
        )
        .into());
    }
    let widths = region.widths();
    let minimal = ObjectHeaderV1RootBlock::with_minimum_len(reference_count, region)?;
    let min_chunk_zero_len = ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0)?;
    let target_len = minimal.encoded_len().max(min_chunk_zero_len);
    let block = if target_len == minimal.encoded_len() {
        minimal
    } else {
        ObjectHeaderV1RootBlock::new(reference_count, target_len.to_u64(), region)?
    };
    let mut encoded = vec![0u8; block.encoded_len()];
    block.encode_into(&mut encoded).map_err(FormatError::from)?;
    Ok(encoded)
}

fn read_oh_v1_chunk0_from_prefix<S: Source + ?Sized>(
    src: &S,
    addr: PhysicalAddress,
    prefix: &[u8],
) -> Result<OhV1Chunk, Error> {
    let file_len = src.len();
    if prefix.len() < OBJECT_HEADER_V1_PROBE_LEN {
        return Err(Error::EditUnsupported("truncated object header"));
    }
    let probe = ObjectHeaderV1LengthProbe::decode_prefix(prefix, ())?.into_value();
    let chunk_len = probe.chunk_len();
    if chunk_len < OBJECT_HEADER_V1_PREFIX_LEN.to_u64()
        || !chunk_len.is_multiple_of(V1_MESSAGE_ALIGNMENT.to_u64())
    {
        return Err(FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        }
        .into());
    }
    if addr
        .get()
        .checked_add(chunk_len)
        .is_none_or(|end| end > file_len)
    {
        return Err(Error::EditUnsupported("truncated object header"));
    }
    let span = FileRange::new(addr, chunk_len)?;
    let buf = src.read_metadata_at(addr.get(), chunk_len.to_usize()?)?;
    OhV1Chunk::from_root_bytes(span, buf).map_err(Error::from)
}

fn parse_v1_continuation_span(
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
        Err(error) => return Err(Error::Format(error)),
    };
    let len = continuation.length();
    let off = base.to_physical(continuation.address())?;
    if len < OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN.to_u64()
        || !len.is_multiple_of(V1_MESSAGE_ALIGNMENT.to_u64())
    {
        return Err(FormatError::InvalidObjectHeaderChunkLength {
            index: 1,
            length: len,
        }
        .into());
    }
    off.get()
        .checked_add(len)
        .filter(|&end| end <= file_len)
        .ok_or(Error::EditUnsupported("continuation block out of bounds"))?;
    FileRange::new(off, len).map_err(Error::from)
}

fn validate_v1_frame_records(frame: ObjectHeaderV1ChunkFrame<'_>) -> Result<u16, FormatError> {
    let mut count = 0usize;
    for record in frame.records() {
        let record = record?;
        if record.msg_type() == MessageType::OBJECT_REFERENCE_COUNT {
            return Err(FormatError::UnsupportedMessage(
                MessageType::OBJECT_REFERENCE_COUNT.to_u16(),
            ));
        }
        count += 1;
    }
    u16::try_from(count).map_err(|_error| FormatError::ValueTooLargeForRepresentation {
        value: count.to_u64(),
        target: "the version 1 object header message count",
    })
}

fn next_v1_record_raw(
    region: &[u8],
    msg_start: usize,
) -> Result<Option<V1RegionRecord<'_>>, FormatError> {
    if msg_start >= region.len() {
        return Ok(None);
    }
    let parsed = ObjectHeaderV1MessageRecord::decode_prefix(&region[msg_start..], ())?;
    let consumed = parsed.consumed();
    let record = parsed.into_value();
    Ok(Some(V1RegionRecord {
        record,
        start: msg_start,
        end: msg_start + consumed,
    }))
}

// Section `subsubsec_fmt4_dataobject_hdr_prefix_one`, version 4.0, defines version 1 of the object
// header and aligns version 1 header chunks and message bodies on 8-byte boundaries.
pub(crate) const OBJECT_HEADER_V1_VERSION: u8 = 1;
pub(in crate::edit) const V1_MESSAGE_ALIGNMENT: usize = 8;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
