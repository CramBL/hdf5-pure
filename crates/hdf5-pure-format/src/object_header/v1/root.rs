use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::PhysicalAddress;

use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::object_header::v1::chunk::ObjectHeaderV1RootChunk;
use crate::object_header::v1::encode::{self, ObjectHeaderV1ChunkEncoding};
use crate::object_header::v1::padding::V1ChunkPadding;
use crate::object_header::v1::prefix::OBJECT_HEADER_V1_PREFIX_LEN;
use crate::object_header::v1::records::CheckedV1Records;

#[derive(Debug)]
pub struct ObjectHeaderV1RootBlock<'a> {
    message_count: u16,
    reference_count: u32,
    header_size: u32,
    len: usize,
    records: CheckedV1Records<'a>,
    padding: V1ChunkPadding,
}

impl<'a> ObjectHeaderV1RootBlock<'a> {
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
    pub fn with_minimum_len(reference_count: u32, messages: &'a [u8]) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(messages)?;
        let len = OBJECT_HEADER_V1_PREFIX_LEN
            .checked_add(records.len())
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: OBJECT_HEADER_V1_PREFIX_LEN.to_u64(),
                length: records.len().to_u64(),
            })?;
        Self::build(reference_count, len.to_u64(), records)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn new(
        reference_count: u32,
        chunk_len: u64,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let records = CheckedV1Records::parse(messages)?;
        Self::build(reference_count, chunk_len, records)
    }

    pub fn reference_count(&self) -> u32 {
        self.reference_count
    }

    pub fn message_count(&self) -> u16 {
        self.message_count
    }

    pub fn header_size(&self) -> u32 {
        self.header_size
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn encode_switch_into(
        &self,
        previous: ObjectHeaderV1RootChunk<'_>,
        output: &mut [u8],
    ) -> Result<Range<usize>, FormatError> {
        self.encoding().encode_switch_into(previous, output)
    }

    pub fn encoding(&self) -> ObjectHeaderV1ChunkEncoding<'_> {
        ObjectHeaderV1ChunkEncoding::root_checked(
            self.message_count,
            self.reference_count,
            self.header_size,
            &self.records,
            self.len,
            self.padding,
            None,
        )
    }

    fn build(
        reference_count: u32,
        chunk_len: u64,
        records: CheckedV1Records<'a>,
    ) -> Result<Self, FormatError> {
        let (len, header_size) =
            encode::checked_root_chunk_len(chunk_len, "version 1 object header root block")?;
        let occupied = OBJECT_HEADER_V1_PREFIX_LEN
            .checked_add(records.len())
            .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                index: 0,
                length: chunk_len,
            })?;
        let slack =
            len.checked_sub(occupied)
                .ok_or(FormatError::InvalidObjectHeaderChunkLength {
                    index: 0,
                    length: chunk_len,
                })?;
        let padding = V1ChunkPadding::new(0, chunk_len, slack)?;
        let total_messages = records.count().checked_add(padding.record_count()).ok_or(
            FormatError::ValueTooLargeForRepresentation {
                value: u64::MAX,
                target: "the version 1 object header message count",
            },
        )?;
        let message_count = encode::checked_message_count(total_messages)?;
        Ok(Self {
            message_count,
            reference_count,
            header_size,
            len,
            records,
            padding,
        })
    }
}

impl Encode for ObjectHeaderV1RootBlock<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.encoding().encode_into(output)
    }
}

impl Sealed for ObjectHeaderV1RootBlock<'_> {}

#[cfg(test)]
#[path = "tests/root.rs"]
mod tests;
