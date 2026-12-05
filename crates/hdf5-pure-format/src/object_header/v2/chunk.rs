//! The chunks of a version 2 object header, chunk 0 and its continuation blocks, as their
//! message records.
//!
//! Chunk 0 is defined in ["Version 2 Data Object Header Prefix"][prefix] and a continuation block
//! in ["The Object Header Continuation Message"][continuation] of the format specification,
//! version 4.0.
//!
//! [prefix]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
//! [continuation]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation

use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::bytes::ByteCursor;
use crate::checksum::{self, JenkinsLookup3};
use crate::codec::{DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::OHDR_SIGNATURE;
use crate::object_header::ObjectHeaderChunk;
use crate::object_header::context::ParseContext;
use crate::object_header::v2::MessageRecord;
use crate::object_header::v2::MessageRecordEntry;
use crate::object_header::v2::MessageRecordLayout;
use crate::object_header::v2::MessageRecords;
use crate::object_header::v2::ObjectHeaderContinuation;
use crate::object_header::v2::ParsedObjectHeaderPrefix;
use crate::object_header::v2::continuation::OCHK_SIGNATURE;

/// Chunk 0 of a version 2 object header: the prefix, the message records, and the checksum.
///
/// The [`frame`](Self::frame) of the chunk starts at the `OHDR` signature, and its records start
/// where the prefix ends.
///
/// Chunk 0 is defined in "Version 2 Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderRootChunk<'a> {
    prefix: ParsedObjectHeaderPrefix,
    frame: ObjectHeaderChunkFrame<'a>,
}

impl<'a> ObjectHeaderRootChunk<'a> {
    /// Parses chunk 0 at the start of `data`, from the `OHDR` signature to the end of the checksum,
    /// and returns it with its length.
    ///
    /// Ignores any bytes after the checksum, and verifies the checksum where the `checksum` feature
    /// is enabled. The iterator of [`frame`](Self::frame) reads the message records.
    ///
    /// # Errors
    ///
    /// Returns the errors [`ParsedObjectHeaderPrefix::parse_prefix`] returns,
    /// [`FormatError::OffsetOverflow`] if the length of chunk 0 exceeds `u64`,
    /// [`FormatError::ValueTooLargeForPlatform`] if it exceeds `usize` on this host,
    /// [`FormatError::UnexpectedEof`] if `data` ends before the end of the checksum, and
    /// [`FormatError::ChecksumMismatch`] if the `checksum` feature is enabled and the checksum does
    /// not match the bytes before it.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_format::MessageType;
    /// use hdf5_pure_format::__private::{
    ///     MessageRecordEntry, ObjectHeaderPrefix, ObjectHeaderRootChunk,
    /// };
    ///
    /// // A Nil message record with a 1-byte body, then a 3-byte gap.
    /// let records = [0, 1, 0, 0, 0, 0xAA, 0xBB, 0xCC];
    /// let header = ObjectHeaderPrefix::PLAIN.encode_header(&records);
    /// let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&header)?;
    /// assert_eq!(consumed, header.len());
    ///
    /// let mut entries = root.frame().records();
    /// let Some(Ok(MessageRecordEntry::Record(nil))) = entries.next() else {
    ///     panic!("expected the Nil record");
    /// };
    /// assert_eq!(nil.msg_type(), MessageType::NIL);
    /// let Some(Ok(MessageRecordEntry::Gap(gap))) = entries.next() else {
    ///     panic!("expected the gap");
    /// };
    /// assert_eq!(gap.bytes(), [0xAA, 0xBB, 0xCC]);
    /// assert_eq!(entries.next(), None);
    /// # Ok::<(), hdf5_pure_format::FormatError>(())
    /// ```
    pub fn parse_prefix(data: &'a [u8]) -> Result<(Self, usize), FormatError> {
        Ok(Self::decode_prefix(data, ())?.into_parts())
    }

    /// Frames chunk 0 from `chunk`, the bytes from the signature to the end of the checksum, with
    /// `prefix`, which the caller read from the start of `chunk`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the declared chunk length exceeds `u64`,
    /// [`FormatError::ValueTooLargeForPlatform`] if it exceeds `usize` on this host,
    /// [`FormatError::UnexpectedEof`] if `chunk` is shorter than the declared chunk length,
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the declared chunk length,
    /// [`FormatError::InvalidObjectHeaderSignature`] if `chunk` does not begin with `OHDR`, and
    /// [`FormatError::ChecksumMismatch`] if the `checksum` feature is enabled and the checksum does
    /// not match the bytes before it.
    pub fn with_prefix(
        prefix: ParsedObjectHeaderPrefix,
        chunk: &'a [u8],
    ) -> Result<Self, FormatError> {
        let expected = prefix.chunk0_len()?;
        if chunk.len() < expected {
            return Err(FormatError::UnexpectedEof {
                expected,
                available: chunk.len(),
            });
        }
        if chunk.len() > expected {
            return Err(FormatError::TrailingMetadataBytes {
                consumed: expected,
                frame_len: chunk.len(),
            });
        }
        if chunk.first_chunk() != Some(&OHDR_SIGNATURE) {
            return Err(FormatError::InvalidObjectHeaderSignature);
        }
        let frame =
            ObjectHeaderChunkFrame::acquire(chunk, prefix.consumed(), prefix.prefix().layout)?;
        checksum::verify_trailing(chunk)?;
        Ok(Self { prefix, frame })
    }

    /// Returns the prefix that opens the chunk.
    pub fn prefix(&self) -> ParsedObjectHeaderPrefix {
        self.prefix
    }

    /// Returns the frame of the chunk, whose records start where the prefix ends.
    pub fn frame(&self) -> ObjectHeaderChunkFrame<'a> {
        self.frame
    }
}

impl<'a> DecodePrefix<'a> for ObjectHeaderRootChunk<'a> {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(input: &'a [u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        let prefix = ParsedObjectHeaderPrefix::read(&mut ByteCursor::new(input))?;
        let chunk = ByteCursor::new(input).take(prefix.chunk0_len()?)?;
        Ok(Parsed::from_prefix(
            Self::with_prefix(prefix, chunk)?,
            chunk,
        ))
    }
}

impl Sealed for ObjectHeaderRootChunk<'_> {}

/// One chunk of a version 2 object header, chunk 0 or a continuation block, from its first byte to
/// the end of its checksum.
///
/// The frame accounts for every byte of the chunk: the prefix or the `OCHK` signature, the message
/// records and any gap after them, and the stored checksum. A parse reads the checksum whether or
/// not the `checksum` feature is enabled, and verifies it only where the feature is enabled. The
/// frame does not check its records: [`records`](Self::records) reads them and reports a malformed
/// one.
///
/// A continuation block is defined in "The Object Header Continuation Message" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderChunkFrame<'a> {
    /// The bytes of the chunk before the checksum, which the checksum covers.
    covered: &'a [u8],
    records_start: usize,
    checksum: u32,
    layout: MessageRecordLayout,
}

impl<'a> ObjectHeaderChunkFrame<'a> {
    /// Parses the continuation block `block`, from its `OCHK` signature to the end of its checksum,
    /// whose records are in `layout`.
    ///
    /// Checks the signature before the checksum, and verifies the checksum where the `checksum`
    /// feature is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `block` is shorter than the signature and the
    /// checksum, [`FormatError::InvalidObjectHeaderSignature`] if it does not begin with `OCHK`,
    /// and [`FormatError::ChecksumMismatch`] if the `checksum` feature is enabled and the checksum
    /// does not match the bytes before it.
    pub fn parse_continuation(
        block: &'a [u8],
        layout: MessageRecordLayout,
    ) -> Result<Self, FormatError> {
        Self::decode_frame(block, layout)
    }

    /// Computes the trailing checksum for `current` with `replacement` in place of `patch`, and
    /// returns the checksum's physical range and little-endian bytes.
    ///
    /// Verifies the stored checksum of `current` when the `checksum` feature is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `current` is shorter than four bytes,
    /// [`FormatError::InsufficientRegion`] if `patch` lies outside the bytes before the checksum,
    /// [`FormatError::ChecksumMismatch`] if the `checksum` feature is enabled and the stored
    /// checksum does not match, or [`FormatError::Internal`] if `replacement` has a length
    /// different from `patch`. Propagates range errors from [`FileRange::new`] and
    /// [`FileRegion::new`].
    pub(in crate::object_header) fn repair_checksum(
        current: FileRegion<'_>,
        patch: FileRange,
        replacement: &[u8],
    ) -> Result<(FileRange, [u8; CHECKSUM_LEN]), FormatError> {
        let chunk = current.range();
        let Some((body, _)) = current.bytes().split_last_chunk::<CHECKSUM_LEN>() else {
            return Err(FormatError::UnexpectedEof {
                expected: CHECKSUM_LEN,
                available: current.bytes().len(),
            });
        };
        let body_range = FileRange::new(chunk.start(), body.len().to_u64())?;
        let body = FileRegion::new(body_range, body)?;
        body.subregion(patch)?;
        checksum::verify_trailing(current.bytes())?;
        let before = FileRange::new(chunk.start(), patch.start().get() - chunk.start().get())?;
        let after = FileRange::new(patch.end(), body_range.end().get() - patch.end().get())?;
        let mut checksum = JenkinsLookup3::new(body_range.length());
        checksum.update(body.subregion(before)?.bytes())?;
        checksum.update(replacement)?;
        checksum.update(body.subregion(after)?.bytes())?;
        let at = FileRange::new(body_range.end(), CHECKSUM_LEN.to_u64())?;
        Ok((at, checksum.finish()?.to_le_bytes()))
    }

    /// Splits `chunk` into the bytes before the checksum and the stored checksum, with the first
    /// record at `records_start`.
    ///
    /// The caller checks the signature and verifies the checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `chunk` is shorter than `records_start` and the
    /// checksum.
    fn acquire(
        chunk: &'a [u8],
        records_start: usize,
        layout: MessageRecordLayout,
    ) -> Result<Self, FormatError> {
        let eof = || FormatError::UnexpectedEof {
            expected: records_start.saturating_add(CHECKSUM_LEN),
            available: chunk.len(),
        };
        let (covered, checksum) = chunk.split_last_chunk::<CHECKSUM_LEN>().ok_or_else(eof)?;
        if covered.len() < records_start {
            return Err(eof());
        }
        Ok(Self {
            covered,
            records_start,
            checksum: u32::from_le_bytes(*checksum),
            layout,
        })
    }

    /// Returns an iterator over the message records and any gap after them, with ranges from the
    /// start of the chunk.
    pub fn records(&self) -> MessageRecords<'a> {
        MessageRecords::new(self.layout, self.covered, self.records_start)
    }

    /// Returns the range of the message records and any gap, from the end of the prefix or the
    /// signature to the start of the checksum.
    pub fn records_range(&self) -> Range<usize> {
        self.records_start..self.covered.len()
    }

    /// Returns the bytes of the message records and any gap, from the end of the prefix or the
    /// signature to the start of the checksum.
    pub fn records_region(&self) -> &'a [u8] {
        self.covered.get(self.records_start..).unwrap_or_default()
    }

    /// Returns the stored checksum.
    pub fn checksum(&self) -> u32 {
        self.checksum
    }

    /// Returns the layout of the message records, from the flags of the header.
    pub fn layout(&self) -> MessageRecordLayout {
        self.layout
    }

    /// Associates the message bytes with the complete physical chunk `allocation`.
    ///
    /// `allocation` includes the prefix or signature and the trailing checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the message start is outside the chunk.
    /// Returns range errors from [`FileRange::new`] and [`FileRegion::new`].
    pub(super) fn observation(
        self,
        allocation: FileRange,
    ) -> Result<ObjectHeaderChunk<'a>, FormatError> {
        let records = self
            .covered
            .get(self.records_start..)
            .ok_or(FormatError::UnexpectedEof {
                expected: self.records_start,
                available: self.covered.len(),
            })?;
        let start = allocation
            .start()
            .checked_add(self.records_start.to_u64())?;
        Ok(ObjectHeaderChunk::new(
            allocation,
            FileRegion::new(FileRange::new(start, records.len().to_u64())?, records)?,
            Some(self),
        ))
    }

    /// Classifies the chunk's message records under `context`.
    ///
    /// Yields errors from [`records`](Self::records) and [`ChunkRecord::classify`].
    pub(super) fn classified_records(
        self,
        context: ParseContext,
    ) -> impl Iterator<Item = Result<ChunkRecord<'a>, FormatError>> {
        self.records().filter_map(move |entry| match entry {
            Ok(MessageRecordEntry::Gap(_)) => None,
            Ok(MessageRecordEntry::Record(record)) => Some(ChunkRecord::classify(context, record)),
            Err(error) => Some(Err(error)),
        })
    }
}

impl<'a> DecodeFrame<'a> for ObjectHeaderChunkFrame<'a> {
    type Context = MessageRecordLayout;
    type Error = FormatError;

    fn decode_frame(block: &'a [u8], layout: MessageRecordLayout) -> Result<Self, FormatError> {
        let frame = Self::acquire(block, OCHK_SIGNATURE.len(), layout)?;
        if frame.covered.first_chunk() != Some(&OCHK_SIGNATURE) {
            return Err(FormatError::InvalidObjectHeaderSignature);
        }
        checksum::verify_trailing(block)?;
        Ok(frame)
    }
}

impl Sealed for ObjectHeaderChunkFrame<'_> {}

/// A message record of a chunk, by what a parse does with it.
pub(super) enum ChunkRecord<'a> {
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

/// The length in bytes of the checksum that ends a chunk.
pub(in crate::object_header) const CHECKSUM_LEN: usize = 4;
