use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::PhysicalAddress;

use super::HeaderMessage;
use super::MessageFilter;
use super::ObjectHeader;
use super::ObjectHeaderChunk;
use super::ObjectHeaderContinuation;
use super::ObjectHeaderVersion;
use super::context::ParseContext;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::bytes::{self, ByteCursor};
use crate::codec::{self, DecodeFrame, DecodePrefix};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::metadata_source::MetadataSource;
use chunk::{ChunkFrame, MESSAGE_PREFIX_LEN, MessageRecord, RootChunk};
use prefix::LengthProbe;

mod chunk;
mod prefix;

pub(super) use prefix::REFERENCE_COUNT_OFFSET;

/// The parser resource limit on continuation hops after the root chunk.
const MAX_V1_CONTINUATION_DEPTH: u16 = 32;

impl ObjectHeader {
    /// Parses the root and its continuations into one depth-first message sequence.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidObjectHeaderVersion`] if the version byte is not 1.
    /// Returns [`FormatError::NestingDepthExceeded`] if traversal exceeds 256 continuation
    /// visits or 32 continuation hops after the root.
    /// Returns [`FormatError::UnexpectedEof`] if the body of a framed continuation record is
    /// shorter than the combined offset and length widths, or
    /// [`FormatError::UndefinedContinuationAddress`] if its address is undefined.
    /// Propagates record, address-conversion, and buffer-bound errors.
    pub(super) fn parse_v1(
        data: &[u8],
        context: ParseContext,
        offset: usize,
        filter: &mut MessageFilter<'_>,
    ) -> Result<ObjectHeader, FormatError> {
        let mut root = ByteCursor::with_position(data, offset)?;
        let mut probe = root;
        let chunk_len = LengthProbe::read(&mut probe)?.chunk_len().to_usize()?;
        let root = codec::decode_exact::<RootChunk>(root.take(chunk_len)?, ())?;
        let message_count = root.prefix().message_count();
        let mut messages = root_messages(root.frame().records_region(), message_count, filter);
        let mut collector = HeaderCollector {
            context,
            traversal: Traversal::new(),
            messages: &mut messages,
            filter,
        };
        collector.collect_buffered(data, root.frame(), Some(message_count), 0)?;

        Ok(ObjectHeader {
            version: ObjectHeaderVersion::One,
            prefix: None,
            messages,
            reference_count: Some(root.prefix().reference_count()),
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        })
    }

    /// Parses a version 1 header and observes each chunk before decoding its records.
    ///
    /// Reads the prefix fields that hold the length of the root chunk, then the complete root
    /// chunk from its version byte, before reserving space for decoded messages.
    /// Continuations are visited depth-first. The observer borrows the current record buffer.
    ///
    /// # Errors
    ///
    /// Returns the errors from [`Self::parse_v1`] and source-read errors. The parser rejects
    /// an over-budget continuation before reading or observing its target.
    pub(super) fn parse_v1_from_source<S: MetadataSource + ?Sized>(
        source: &S,
        context: ParseContext,
        address: u64,
        filter: &mut MessageFilter<'_>,
        observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<ObjectHeader, FormatError> {
        let probe = codec::decode_exact::<LengthProbe>(
            &source.read_metadata(address, prefix::PROBE_LEN)?,
            (),
        )?;
        let allocation = FileRange::new(PhysicalAddress::new(address), probe.chunk_len())?;
        let image = source.read_metadata(address, allocation.length().to_usize()?)?;
        let root = codec::decode_exact::<RootChunk>(&image, ())?;
        let region = root.frame().records_region();
        let records = FileRange::new(
            allocation
                .start()
                .checked_add(root.frame().records_start().to_u64())?,
            region.len().to_u64(),
        )?;
        observe_chunk(region, records, allocation, observer)?;
        let message_count = root.prefix().message_count();
        let mut messages = root_messages(region, message_count, filter);
        let mut collector = HeaderCollector {
            context,
            traversal: Traversal::new(),
            messages: &mut messages,
            filter,
        };
        collector.collect_from_source(source, root.frame(), Some(message_count), 0, observer)?;

        Ok(ObjectHeader {
            version: ObjectHeaderVersion::One,
            prefix: None,
            messages,
            reference_count: Some(root.prefix().reference_count()),
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        })
    }
}

/// Reserves space for decoded messages from the acquired root chunk.
///
/// When the filter keeps all messages, caps the reservation by the declared count and
/// the number of record prefixes that fit in `records`. Returns an empty buffer with
/// zero capacity for a selective filter.
fn root_messages(
    records: &[u8],
    num_messages: u16,
    filter: &MessageFilter<'_>,
) -> Vec<HeaderMessage> {
    Vec::with_capacity(if filter.keeps_all() {
        usize::from(num_messages).min(records.len() / MESSAGE_PREFIX_LEN)
    } else {
        0
    })
}

/// Collects retained messages depth-first with one traversal allowance per header.
///
/// The parse context and filter apply to every chunk. Filtering affects retention only. The root
/// chunk is read up to the header's declared message count and a continuation block to its end.
/// A partial record prefix is an error in either, since a version 1 chunk has no gap.
struct HeaderCollector<'a, 'f> {
    context: ParseContext,
    traversal: Traversal,
    messages: &'a mut Vec<HeaderMessage>,
    filter: &'a mut MessageFilter<'f>,
}

impl HeaderCollector<'_, '_> {
    /// Parses root records up to `max_messages`, or a continuation's complete record area.
    ///
    /// `depth` counts continuation hops after the root. Each continuation is admitted before
    /// accessing its target bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`], with positions from the start of the chunk, if a
    /// chunk ends inside a record. Propagates record, continuation, and target-access errors.
    fn collect_buffered(
        &mut self,
        data: &[u8],
        chunk: ChunkFrame<'_>,
        max_messages: Option<u16>,
        depth: u16,
    ) -> Result<(), FormatError> {
        for record in chunk
            .records()
            .take(max_messages.map_or(usize::MAX, usize::from))
        {
            if let Some(permit) = self.ingest(record?, depth)? {
                self.follow_buffered(data, permit)?;
            }
        }
        Ok(())
    }

    fn follow_buffered(
        &mut self,
        data: &[u8],
        permit: ContinuationVisit,
    ) -> Result<(), FormatError> {
        let ContinuationVisit { range, depth } = permit;
        let offset = range.start().get().to_usize()?;
        let length = range.length().to_usize()?;
        bytes::ensure_len(data, offset, length)?;
        let chunk = ChunkFrame::decode_frame(&data[offset..offset + length], ())?;
        self.collect_buffered(data, chunk, None, depth)
    }

    /// Parses root records up to `max_messages`, or a continuation's complete record area.
    ///
    /// Active ancestor buffers remain borrowed during recursive continuation reads.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`], with positions from the start of the chunk, if a
    /// chunk ends inside a record. Propagates record, continuation, address-conversion, and
    /// source-read errors.
    fn collect_from_source<S: MetadataSource + ?Sized>(
        &mut self,
        source: &S,
        chunk: ChunkFrame<'_>,
        max_messages: Option<u16>,
        depth: u16,
        observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<(), FormatError> {
        for record in chunk
            .records()
            .take(max_messages.map_or(usize::MAX, usize::from))
        {
            if let Some(permit) = self.ingest(record?, depth)? {
                self.follow_from_source(source, permit, observer)?;
            }
        }
        Ok(())
    }

    fn follow_from_source<S: MetadataSource + ?Sized>(
        &mut self,
        source: &S,
        permit: ContinuationVisit,
        observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
    ) -> Result<(), FormatError> {
        let ContinuationVisit { range, depth } = permit;
        let region = source.read_metadata(range.start().get(), range.length().to_usize()?)?;
        observe_chunk(&region, range, range, observer)?;
        let chunk = ChunkFrame::decode_frame(&region, ())?;
        self.collect_from_source(source, chunk, None, depth, observer)
    }

    /// Parses continuation fields before applying the message filter.
    ///
    /// Admits the continuation to traversal independently of whether the filter keeps the record.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedMessage`] if `record` is of a type this crate does not
    /// recognize and its flags mark it as one to reject under the access mode of the context, and
    /// the errors [`ObjectHeaderContinuation::parse_prefix`] and [`Traversal::admit`] return.
    fn ingest(
        &mut self,
        record: MessageRecord<'_>,
        depth: u16,
    ) -> Result<Option<ContinuationVisit>, FormatError> {
        if let Some(id) = record.msg_type().unknown_id()
            && record.flags().must_be_understood(self.context.access_mode)
        {
            return Err(FormatError::UnsupportedMessage(id));
        }
        let continuation = if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
            Some(
                ObjectHeaderContinuation::decode_prefix(record.body(), self.context.widths)?
                    .into_value(),
            )
        } else {
            None
        };
        self.keep(record);
        continuation
            .map(|continuation| {
                self.traversal
                    .admit(self.context.base_address, continuation, depth)
            })
            .transpose()
    }

    fn keep(&mut self, record: MessageRecord<'_>) {
        let body = record.body();
        if record.msg_type() != MessageType::NIL && self.filter.keeps(record.msg_type(), body) {
            self.messages.push(HeaderMessage {
                msg_type: record.msg_type(),
                size: body.len(),
                flags: record.flags(),
                creation_order: None,
                data: body.to_vec(),
            });
        }
    }
}

fn observe_chunk(
    bytes: &[u8],
    records: FileRange,
    allocation: FileRange,
    observer: &mut Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
) -> Result<(), FormatError> {
    if let Some(observer) = observer.as_deref_mut() {
        observer(ObjectHeaderChunk::new(
            allocation,
            FileRegion::new(records, bytes)?,
            None,
        ));
    }
    Ok(())
}

/// Counts followed continuation references across all branches of one header.
///
/// Repeated targets and zero-length targets each cost one visit. The root chunk is excluded.
struct Traversal {
    visits: u16,
}

impl Traversal {
    fn new() -> Self {
        Self { visits: 0 }
    }

    /// Charges one visit and checks depth and target geometry before issuing a permit.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NestingDepthExceeded`] if the visit or depth allowance is exhausted.
    /// Propagates address-resolution and range-overflow errors.
    fn admit(
        &mut self,
        base_address: BaseAddress,
        continuation: ObjectHeaderContinuation,
        parent_depth: u16,
    ) -> Result<ContinuationVisit, FormatError> {
        if parent_depth >= MAX_V1_CONTINUATION_DEPTH || self.visits >= MAX_V1_CONTINUATION_VISITS {
            return Err(FormatError::NestingDepthExceeded);
        }
        self.visits += 1;
        Ok(ContinuationVisit {
            range: FileRange::new(
                base_address.resolve(continuation.address())?,
                continuation.length(),
            )?,
            depth: parent_depth + 1,
        })
    }
}

/// A charged continuation visit with a checked physical range and depth.
///
/// Constructed by [`Traversal::admit`] and consumed when following the target. The parser
/// checks that target bytes are present before decoding records.
struct ContinuationVisit {
    range: FileRange,
    depth: u16,
}

/// The parser resource limit on followed continuation references per header.
const MAX_V1_CONTINUATION_VISITS: u16 = 256;
