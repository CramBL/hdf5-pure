//! Version 2 object header prefixes, message records, and continuation blocks.
//!
//! [`HeaderMessage::new`] prepares a typed inline header message through [`MessageBody`].
//! [`HeaderMessage::raw`] borrows an encoded body, including a shared message reference. Write the
//! returned [`HeaderMessage`] into a slice or append it to a buffer.

mod allocation;
mod chunk;
mod continuation;
mod header_message;
mod prefix;
mod record;
mod splice;
mod writer;

pub use allocation::{
    HeaderTailSectorPlan, ObjectHeaderAllocation, ObjectHeaderAllocationGeometry,
    ObjectHeaderChunkEncoding, ObjectHeaderContinuationChunk, ObjectHeaderContinuedChunkZero,
};
pub(super) use chunk::CHECKSUM_LEN;
pub use chunk::{ObjectHeaderChunkFrame, ObjectHeaderRootChunk};
pub use continuation::{MAX_OBJECT_HEADER_V2_CONTINUATIONS, ObjectHeaderContinuation};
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
