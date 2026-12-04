//! Version 2 object header prefixes, message records, and continuation blocks.
//!
//! [`HeaderMessage::new`] prepares a typed inline header message through [`MessageBody`].
//! [`HeaderMessage::raw`] borrows an encoded body, including a shared message reference. Write the
//! returned [`HeaderMessage`] into a slice or append it to a buffer.

mod allocation;
mod chunk;
mod collector;
mod continuation;
mod header_message;
mod prefix;
mod record;
mod splice;
mod traversal;
mod worklist;
mod writer;

pub use allocation::{
    ObjectHeaderAllocation, ObjectHeaderAllocationGeometry, ObjectHeaderChunkEncoding,
};
pub(super) use chunk::CHECKSUM_LEN;
pub use chunk::{ObjectHeaderChunkFrame, ObjectHeaderRootChunk};
pub use continuation::ObjectHeaderContinuation;
pub use header_message::{HeaderMessage, HeaderMessageRef, MessageBody, ShareableMessageType};
pub use prefix::{
    AttributePhaseChange, OBJECT_HEADER_PREFIX_MAX_LEN, ObjectHeaderPrefix, ObjectTimes,
    ParsedObjectHeaderPrefix,
};
pub use record::{
    MessageRecord, MessageRecordEntry, MessageRecordLayout, MessageRecords, ObjectHeaderGap,
};
pub use splice::RecordSplice;
pub use writer::{ObjectHeaderEncoding, ObjectHeaderWriter};
