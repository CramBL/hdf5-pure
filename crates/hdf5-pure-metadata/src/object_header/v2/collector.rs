//! The messages a parse keeps from the chunks of a version 2 object header.

use alloc::vec::Vec;

use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::MessageRecord;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderChunkFrame;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;

use super::worklist::ContinuationWorklist;
use crate::object_header::context::ParseContext;

/// The messages of a version 2 object header that a parse keeps, chunk by chunk.
///
/// The caller reads chunk 0 and passes it to [`new`](Self::new), then reads each block
/// [`next_continuation`](Self::next_continuation) returns and passes it to
/// [`ingest`](Self::ingest), until `next_continuation` returns `None`. [`finish`](Self::finish)
/// returns the header, with the messages in the order the chunks store them and the chunks in the
/// order the parse finds them.
pub(super) struct HeaderCollector<'f> {
    context: ParseContext,
    filter: MessageFilter<'f>,
    prefix: ParsedObjectHeaderPrefix,
    messages: Vec<HeaderMessage>,
    worklist: ContinuationWorklist,
}

impl<'f> HeaderCollector<'f> {
    /// Returns a collector of the messages `filter` keeps, with chunk 0 ingested.
    ///
    /// # Errors
    ///
    /// Returns the errors [`ingest`](Self::ingest) returns.
    pub(super) fn new(
        context: ParseContext,
        filter: MessageFilter<'f>,
        root: &ObjectHeaderRootChunk<'_>,
    ) -> Result<Self, FormatError> {
        let mut collector = Self {
            context,
            filter,
            prefix: root.prefix(),
            messages: Vec::new(),
            worklist: ContinuationWorklist::new(),
        };
        collector.ingest(root.frame())?;
        Ok(collector)
    }

    /// Adds the messages of `chunk` that the filter keeps to the header, and records the blocks its
    /// continuation messages refer to as blocks left to read.
    ///
    /// # Errors
    ///
    /// Returns the errors [`ObjectHeaderChunkFrame::records`] yields, and the errors
    /// [`ChunkRecord::classify`] and [`ContinuationWorklist::discover`] return.
    pub(super) fn ingest(&mut self, chunk: ObjectHeaderChunkFrame<'_>) -> Result<(), FormatError> {
        for entry in chunk.records() {
            let Some(record) = entry?.record() else {
                continue;
            };
            match ChunkRecord::classify(self.context, record)? {
                ChunkRecord::Continuation(continuation) => self.worklist.discover(continuation)?,
                ChunkRecord::Message(message) => self.keep_if_the_filter_keeps(message),
                ChunkRecord::Nil => {}
            }
        }
        Ok(())
    }

    /// Returns the next continuation block to read, in the order the parse finds them, or `None`
    /// once the collector has returned every block the ingested chunks refer to.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the absolute address of the block exceeds `u64`.
    pub(super) fn next_continuation(&mut self) -> Result<Option<ContinuationBlock>, FormatError> {
        let Some(continuation) = self.worklist.next_unvisited() else {
            return Ok(None);
        };
        Ok(Some(ContinuationBlock {
            address: self
                .context
                .base_address
                .resolve(continuation.address())?
                .get(),
            length: continuation.length(),
            layout: self.prefix.prefix().layout,
        }))
    }

    /// Returns the object header, with the messages the filter kept.
    pub(super) fn finish(self) -> ObjectHeader {
        self.prefix.object_header(self.messages)
    }

    fn keep_if_the_filter_keeps(&mut self, record: MessageRecord<'_>) {
        let body = record.body();
        if self
            .filter
            .keeps(record.msg_type(), record.body_with_origin())
        {
            self.messages.push(HeaderMessage {
                msg_type: record.msg_type(),
                size: body.len(),
                flags: record.flags(),
                creation_order: record.creation_index(),
                data: body.to_vec(),
            });
        }
    }
}

/// A continuation block for the caller to read: its absolute address and its length in bytes.
pub(super) struct ContinuationBlock {
    pub(super) address: u64,
    pub(super) length: u64,
    layout: MessageRecordLayout,
}

impl ContinuationBlock {
    /// Returns the chunk of `block`, the bytes the caller read at [`address`](Self::address).
    ///
    /// # Errors
    ///
    /// Returns the errors [`ObjectHeaderChunkFrame::parse_continuation`] returns.
    pub(super) fn parse<'a>(
        &self,
        block: &'a [u8],
    ) -> Result<ObjectHeaderChunkFrame<'a>, FormatError> {
        ObjectHeaderChunkFrame::decode_frame(block, self.layout)
    }
}

/// A message record of a chunk, by what a parse does with it.
enum ChunkRecord<'a> {
    /// An Object Header Continuation message, which refers to a continuation block to read.
    Continuation(ObjectHeaderContinuation),
    /// A message of any other type, which a filter may keep.
    Message(MessageRecord<'a>),
    /// A Nil message, which a parse skips.
    Nil,
}

impl<'a> ChunkRecord<'a> {
    /// Classifies `record` by its type, and parses the body of a continuation message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedMessage`] if `record` is of a type this crate does not
    /// recognize and its flags mark it as one to reject under `context.access_mode`, and the errors
    /// [`ObjectHeaderContinuation::decode`] returns for a continuation message.
    fn classify(context: ParseContext, record: MessageRecord<'a>) -> Result<Self, FormatError> {
        if let Some(id) = record.msg_type().unknown_id()
            && record.flags().must_be_understood(context.access_mode)
        {
            return Err(FormatError::UnsupportedMessage(id));
        }
        Ok(match record.msg_type() {
            MessageType::NIL => Self::Nil,
            MessageType::OBJECT_HEADER_CONTINUATION => {
                // The address is not narrowed here, so that a parse through a
                // `ReadAt` reader can read a continuation block past 4 GiB on a
                // 32-bit host.
                Self::Continuation(
                    ObjectHeaderContinuation::decode(record.body_with_origin(), context.widths)?
                        .into_value(),
                )
            }
            _ => Self::Message(record),
        })
    }
}
