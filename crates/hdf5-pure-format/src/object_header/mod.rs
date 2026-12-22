//! Object header types, message retention, message bodies with their origin, byte encodings, and
//! reference-count updates for versions 1 and 2.

mod body;
mod filter;
mod header;
mod reference_count;
pub(crate) mod v1;
pub(crate) mod v2;

pub use body::{BodyOrigin, BorrowedBody, OwnedBody, TypedBody};
pub use filter::MessageFilter;
pub use header::{HeaderMessage, OHDR_SIGNATURE, ObjectClass, ObjectHeader, ObjectHeaderVersion};
pub use reference_count::ObjectReferenceCount;
pub use reference_count::ObjectReferenceCountField;
pub use reference_count::ObjectReferenceCountIssue;
pub use reference_count::ObjectReferenceCountMessage;
pub use reference_count::ObjectReferenceCountUpdate;
pub use reference_count::ObjectReferenceCountUpdateError;

pub use v1::OBJECT_HEADER_V1_MESSAGE_BODY_MAX;
pub use v1::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
pub use v1::OBJECT_HEADER_V1_PREFIX_LEN;
pub use v1::OBJECT_HEADER_V1_PROBE_LEN;
pub use v1::OBJECT_HEADER_V1_REFERENCE_COUNT_OFFSET;
pub use v1::ObjectHeaderV1ChunkEncoding;
pub use v1::ObjectHeaderV1ChunkFrame;
pub use v1::ObjectHeaderV1ContinuationChunk;
pub use v1::ObjectHeaderV1ContinuationMessage;
pub use v1::ObjectHeaderV1ContinuedChunkZero;
pub use v1::ObjectHeaderV1LengthProbe;
pub use v1::ObjectHeaderV1MessageRecord;
pub use v1::ObjectHeaderV1MessageRecords;
pub use v1::ObjectHeaderV1Prefix;
pub use v1::ObjectHeaderV1ReferenceCountPatch;
pub use v1::ObjectHeaderV1RootBlock;
pub use v1::ObjectHeaderV1RootChunk;

pub use v2::AttributePhaseChange;
pub use v2::HeaderTailSectorPlan;
pub use v2::MAX_OBJECT_HEADER_V2_CONTINUATIONS;
pub use v2::MessageBody;
pub use v2::MessageRecord;
pub use v2::MessageRecordEntry;
pub use v2::MessageRecordLayout;
pub use v2::MessageRecords;
pub use v2::OBJECT_HEADER_PREFIX_MAX_LEN;
pub use v2::ObjectHeaderAllocation;
pub use v2::ObjectHeaderAllocationGeometry;
pub use v2::ObjectHeaderChunkEncoding;
pub use v2::ObjectHeaderChunkFrame;
pub use v2::ObjectHeaderContinuation;
pub use v2::ObjectHeaderContinuationChunk;
pub use v2::ObjectHeaderContinuedChunkZero;
pub use v2::ObjectHeaderEncoding;
pub use v2::ObjectHeaderGap;
pub use v2::ObjectHeaderPrefix;
pub use v2::ObjectHeaderRootChunk;
pub use v2::ObjectHeaderWriter;
pub use v2::ObjectTimes;
pub use v2::ParsedObjectHeaderPrefix;
pub use v2::RecordSplice;
pub use v2::ShareableMessageType;
