use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::convert::Narrow;
use crate::error::FormatError;
use crate::object_header::ObjectHeaderChunkFrame;

/// A borrowed message region and its complete physical chunk range.
///
/// [`ObjectHeader::parse_from_source_with_chunk_observer`](crate::object_header::ObjectHeader::parse_from_source_with_chunk_observer)
/// calls its observer after reading the chunk's local framing. Message compatibility and later
/// chunks may remain unchecked at that point. The caller must establish allocation ownership and
/// source freshness separately.
#[derive(Clone, Copy, Debug)]
pub struct ObjectHeaderChunk<'a> {
    allocation: FileRange,
    records: FileRegion<'a>,
    v2_frame: Option<ObjectHeaderChunkFrame<'a>>,
}

impl<'a> ObjectHeaderChunk<'a> {
    /// Associates a borrowed message region with its checked chunk allocation.
    pub(in crate::object_header_inspection) fn new(
        allocation: FileRange,
        records: FileRegion<'a>,
        v2_frame: Option<ObjectHeaderChunkFrame<'a>>,
    ) -> Self {
        debug_assert!(allocation.contains(records.range()));
        Self {
            allocation,
            records,
            v2_frame,
        }
    }

    pub(in crate::object_header_inspection) fn from_v2_frame(
        frame: ObjectHeaderChunkFrame<'a>,
        allocation: FileRange,
    ) -> Result<Self, FormatError> {
        let records = frame.records_region();
        let start = allocation
            .start()
            .checked_add(frame.records_range().start.to_u64())?;
        Ok(Self::new(
            allocation,
            FileRegion::new(FileRange::new(start, records.len().to_u64())?, records)?,
            Some(frame),
        ))
    }

    /// Returns the complete physical range, including the chunk's framing bytes.
    ///
    /// Chunk 0 includes its header prefix and, for version 1, alignment padding. Version 2 chunks
    /// include their trailing checksum. This range contains [`records`](Self::records).
    pub const fn allocation(self) -> FileRange {
        self.allocation
    }

    /// Returns the borrowed message region with its physical range.
    ///
    /// Excludes header prefixes, continuation signatures, and checksums. The region may include
    /// NIL and continuation records and a trailing gap. Individual record boundaries may remain
    /// unchecked when the observer is called.
    pub const fn records(self) -> FileRegion<'a> {
        self.records
    }

    /// Returns the frame of a version 2 chunk, or `None` for a version 1 header.
    ///
    /// The parser checks the signature of the frame, and its checksum where the `checksum` feature
    /// is enabled, before it calls the observer. [`ObjectHeaderChunkFrame::records`] reads the
    /// records and any gap after them, with ranges from the start of the chunk.
    pub const fn v2_frame(self) -> Option<ObjectHeaderChunkFrame<'a>> {
        self.v2_frame
    }
}
