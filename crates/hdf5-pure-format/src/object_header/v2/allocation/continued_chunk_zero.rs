use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;

use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::object_header::v2::continuation::MIN_CONTINUATION_CHUNK_LEN;
use crate::object_header::v2::{
    CHECKSUM_LEN, ObjectHeaderChunkFrame, ObjectHeaderContinuation, ObjectHeaderPrefix,
    ObjectHeaderRootChunk,
};
use crate::width::{FormatWidths, UintWidth};

use super::chunk::ChunkPadding;
use super::encode::{ContinuationTarget, ObjectHeaderChunkEncoding};
use super::records::CheckedRecords;

#[derive(Debug)]
pub struct ObjectHeaderContinuedChunkZero<'a> {
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    size_width: UintWidth,
    len: usize,
    records: CheckedRecords<'a>,
    padding: ChunkPadding,
    continuation: ObjectHeaderContinuation,
}

impl<'a> ObjectHeaderContinuedChunkZero<'a> {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format sizing helper behind #[doc(hidden)] __private"
    )]
    pub fn minimum_chunk_len(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        retained_records_len: usize,
    ) -> Result<usize, FormatError> {
        let continuation_len = ObjectHeaderContinuation::record_len(prefix.layout, widths);
        let payload = retained_records_len
            .checked_add(continuation_len)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: retained_records_len.to_u64(),
                length: continuation_len.to_u64(),
            })?;
        let size_width = UintWidth::smallest_for_len(payload);
        let fixed = prefix.prefix_len(size_width) + CHECKSUM_LEN;
        fixed
            .checked_add(payload)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: fixed.to_u64(),
                length: payload.to_u64(),
            })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format sizing helper behind #[doc(hidden)] __private"
    )]
    pub fn minimum_chunk_len_with_size_width(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        size_width: UintWidth,
        retained_records_len: usize,
    ) -> Result<Option<usize>, FormatError> {
        let continuation_len = ObjectHeaderContinuation::record_len(prefix.layout, widths);
        let payload = retained_records_len
            .checked_add(continuation_len)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: retained_records_len.to_u64(),
                length: continuation_len.to_u64(),
            })?;
        if UintWidth::smallest_for_len(payload).get() > size_width.get() {
            return Ok(None);
        }
        let fixed = prefix.prefix_len(size_width) + CHECKSUM_LEN;
        fixed
            .checked_add(payload)
            .map(Some)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: fixed.to_u64(),
                length: payload.to_u64(),
            })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format range helper behind #[doc(hidden)] __private"
    )]
    pub fn switch_physical_range(
        chunk_start: PhysicalAddress,
        switch: Range<usize>,
    ) -> Result<FileRange, FormatError> {
        FileRange::new(
            chunk_start.checked_add(switch.start.to_u64())?,
            switch.len().to_u64(),
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_minimum_len(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        retained_messages: &'a [u8],
        continuation: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(prefix.layout, retained_messages)?;
        let len = Self::minimum_chunk_len(prefix, widths, records.len())?;
        let payload = records.len() + ObjectHeaderContinuation::record_len(prefix.layout, widths);
        let size_width = UintWidth::smallest_for_len(payload);
        Self::build(
            prefix,
            widths,
            size_width,
            len.to_u64(),
            records,
            continuation,
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_smallest_size_width(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        chunk_len: u64,
        retained_messages: &'a [u8],
        continuation: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(prefix.layout, retained_messages)?;
        Self::require_continuation(continuation, widths)?;
        let len = Self::checked_chunk_len(chunk_len)?;
        let occupied = records.len() + ObjectHeaderContinuation::record_len(prefix.layout, widths);
        let max_padding = prefix.layout.prefix_len() + OBJECT_HEADER_MESSAGE_MAX;
        for size_width in [
            UintWidth::One,
            UintWidth::Two,
            UintWidth::Four,
            UintWidth::Eight,
        ] {
            let fixed = prefix.prefix_len(size_width) + CHECKSUM_LEN;
            let Some(chunk0_size) = len.checked_sub(fixed) else {
                continue;
            };
            if UintWidth::smallest_for_len(chunk0_size).get() > size_width.get() {
                continue;
            }
            let Some(slack) = chunk0_size.checked_sub(occupied) else {
                continue;
            };
            if slack <= max_padding {
                return Self::build(prefix, widths, size_width, chunk_len, records, continuation);
            }
        }
        Err(FormatError::InvalidObjectHeaderChunkLength {
            index: 0,
            length: chunk_len,
        })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        size_width: UintWidth,
        chunk_len: u64,
        retained_messages: &'a [u8],
        continuation: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        let records = CheckedRecords::parse(prefix.layout, retained_messages)?;
        Self::build(prefix, widths, size_width, chunk_len, records, continuation)
    }

    pub fn prefix(&self) -> ObjectHeaderPrefix {
        self.prefix
    }

    pub fn widths(&self) -> FormatWidths {
        self.widths
    }

    pub fn size_width(&self) -> UintWidth {
        self.size_width
    }

    pub fn chunk0_size(&self) -> usize {
        self.len - self.prefix_len() - CHECKSUM_LEN
    }

    pub fn continuation(&self) -> ObjectHeaderContinuation {
        self.continuation
    }

    pub fn retained_records_range(&self) -> Range<usize> {
        let start = self.prefix_len();
        start..start + self.records.len()
    }

    pub fn continuation_body_range(&self) -> Range<usize> {
        let start = self.continuation_body_start();
        start..start + ObjectHeaderContinuation::body_len(self.widths)
    }

    pub fn continuation_switch_range(&self) -> Range<usize> {
        self.continuation_body_start()..self.len
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn encode_switch_into(
        &self,
        previous: ObjectHeaderRootChunk<'_>,
        output: &mut [u8],
    ) -> Result<Range<usize>, FormatError> {
        if self.len > previous.frame().chunk_len() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: self.len.to_u64(),
            });
        }
        let available = output.len();
        let encoded = output
            .get_mut(..self.len)
            .ok_or(FormatError::UnexpectedEof {
                expected: self.len,
                available,
            })?;
        self.encoding().write_into_exact(encoded);
        let start = first_diff_offset(encoded, previous.frame()).unwrap_or(self.len);
        Ok(start..self.len)
    }

    pub fn encoding(&self) -> ObjectHeaderChunkEncoding<'_> {
        ObjectHeaderChunkEncoding::root_checked(
            self.prefix,
            self.size_width,
            &self.records,
            self.len,
            self.padding,
            Some(ContinuationTarget {
                continuation: self.continuation,
                widths: self.widths,
            }),
        )
    }

    fn build(
        prefix: ObjectHeaderPrefix,
        widths: FormatWidths,
        size_width: UintWidth,
        chunk_len: u64,
        records: CheckedRecords<'a>,
        continuation: ObjectHeaderContinuation,
    ) -> Result<Self, FormatError> {
        Self::require_continuation(continuation, widths)?;
        let len = Self::checked_chunk_len(chunk_len)?;
        let fixed = prefix.prefix_len(size_width) + CHECKSUM_LEN;
        let chunk0_size =
            len.checked_sub(fixed)
                .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                    index: 0,
                    length: chunk_len,
                })?;
        if UintWidth::smallest_for_len(chunk0_size).get() > size_width.get() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk_len,
            });
        }
        let occupied = records.len() + ObjectHeaderContinuation::record_len(prefix.layout, widths);
        let slack = chunk0_size.checked_sub(occupied).ok_or(
            FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk_len,
            },
        )?;
        let padding = ChunkPadding::new(prefix.layout, slack)?;
        Ok(Self {
            prefix,
            widths,
            size_width,
            len,
            records,
            padding,
            continuation,
        })
    }

    fn require_continuation(
        continuation: ObjectHeaderContinuation,
        widths: FormatWidths,
    ) -> Result<(), FormatError> {
        continuation.require_widths(widths)?;
        if continuation.length() < MIN_CONTINUATION_CHUNK_LEN.to_u64() {
            return Err(FormatError::InvalidObjectHeaderChunkLength {
                index: 1,
                length: continuation.length(),
            });
        }
        Ok(())
    }

    fn checked_chunk_len(chunk_len: u64) -> Result<usize, FormatError> {
        if chunk_len > isize::MAX as u64 {
            return Err(FormatError::ValueTooLargeForPlatform {
                value: chunk_len,
                target: "object header chunk 0",
            });
        }
        chunk_len.to_usize()
    }

    fn prefix_len(&self) -> usize {
        self.prefix.prefix_len(self.size_width)
    }

    fn continuation_body_start(&self) -> usize {
        let before_continuation = match self.padding {
            ChunkPadding::Nil(_) => self.padding.encoded_len(self.prefix.layout),
            ChunkPadding::Gap(_) => 0,
        };
        self.prefix_len()
            + self.records.len()
            + before_continuation
            + self.prefix.layout.prefix_len()
    }
}

impl Encode for ObjectHeaderContinuedChunkZero<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.encoding().encode_into(output)
    }
}

impl Sealed for ObjectHeaderContinuedChunkZero<'_> {}

fn first_diff_offset(encoded: &[u8], previous: ObjectHeaderChunkFrame<'_>) -> Option<usize> {
    let covered = previous.covered();
    let checksum = previous.checksum().to_le_bytes();
    let covered_cmp = encoded.len().min(covered.len());
    if let Some(index) = encoded[..covered_cmp]
        .iter()
        .zip(&covered[..covered_cmp])
        .position(|(new, old)| new != old)
    {
        return Some(index);
    }
    encoded[covered_cmp..]
        .iter()
        .zip(&checksum)
        .position(|(new, old)| new != old)
        .map(|offset| covered_cmp + offset)
}
