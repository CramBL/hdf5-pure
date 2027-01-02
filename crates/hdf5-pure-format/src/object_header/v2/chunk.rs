//! The chunks of a version 2 object header, chunk 0 and its continuation blocks, as their
//! message records.
//!
//! Chunk 0 is defined in ["Version 2 Data Object Header Prefix"][prefix] and a continuation block
//! in ["The Object Header Continuation Message"][continuation] of the format specification,
//! version 4.0.
//!
//! [prefix]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
//! [continuation]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation

use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::bytes::ByteCursor;
use crate::checksum::{self, JenkinsLookup3};
use crate::codec::{DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::object_header::OHDR_SIGNATURE;
use crate::object_header::v2::MessageRecordLayout;
use crate::object_header::v2::MessageRecords;
use crate::object_header::v2::ObjectTimes;
use crate::object_header::v2::ParsedObjectHeaderPrefix;
use crate::object_header::v2::continuation::OCHK_SIGNATURE;
use crate::object_header::v2::prefix::{self, FIXED_LEN, OBJECT_TIMES_LEN};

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
    /// Verifies the checksum and ignores any bytes after it. The iterator of
    /// [`frame`](Self::frame) reads the message records.
    ///
    /// # Errors
    ///
    /// Returns the errors [`ParsedObjectHeaderPrefix::parse_prefix`] returns,
    /// [`FormatError::OffsetOverflow`] if the length of chunk 0 exceeds `u64`,
    /// [`FormatError::ValueTooLargeForPlatform`] if it exceeds `usize` on this host,
    /// [`FormatError::UnexpectedEof`] if `data` ends before the end of the checksum, and
    /// [`FormatError::ChecksumMismatch`] if the checksum does not match the bytes before it.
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
    /// let header = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.encode_header(&records);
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
    /// [`FormatError::ChecksumMismatch`] if the checksum does not match the bytes before it.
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

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format method behind #[doc(hidden)] __private"
    )]
    pub fn encode_with_times(&self, times: ObjectTimes) -> Result<Vec<u8>, FormatError> {
        if self.prefix.prefix().times.is_none() {
            return Err(FormatError::Internal(
                "object header prefix does not store timestamps".into(),
            ));
        }
        let covered = self.frame.covered();
        let mut out = Vec::with_capacity(covered.len() + CHECKSUM_LEN);
        out.extend_from_slice(covered);
        let Some(slot) = out.get_mut(FIXED_LEN..FIXED_LEN + OBJECT_TIMES_LEN) else {
            return Err(FormatError::Internal(
                "object header chunk 0 is shorter than its timestamp fields".into(),
            ));
        };
        slot.copy_from_slice(&prefix::encode_object_times(times));
        out.extend_from_slice(&checksum::jenkins_lookup3(&out).to_le_bytes());
        Ok(out)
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
/// records and any gap after them, and the stored checksum. A parse reads and verifies the
/// checksum. The frame does not check its records: [`records`](Self::records) reads them and
/// reports a malformed one.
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
    /// Checks the signature before verifying the checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `block` is shorter than the signature and the
    /// checksum, [`FormatError::InvalidObjectHeaderSignature`] if it does not begin with `OCHK`,
    /// and [`FormatError::ChecksumMismatch`] if the checksum does not match the bytes before it.
    pub fn parse_continuation(
        block: &'a [u8],
        layout: MessageRecordLayout,
    ) -> Result<Self, FormatError> {
        Self::decode_frame(block, layout)
    }

    /// Computes the trailing checksum for `current` with `replacement` in place of `patch`, and
    /// returns the checksum's physical range and little-endian bytes.
    ///
    /// Verifies the stored checksum of `current`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `current` is shorter than four bytes,
    /// [`FormatError::InsufficientRegion`] if `patch` lies outside the bytes before the checksum,
    /// [`FormatError::ChecksumMismatch`] if the stored checksum does not match, or
    /// [`FormatError::Internal`] if `replacement` has a length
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

    pub(super) fn covered(&self) -> &'a [u8] {
        self.covered
    }

    pub(super) fn chunk_len(&self) -> usize {
        self.covered.len() + CHECKSUM_LEN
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

/// The length in bytes of the checksum that ends a chunk.
pub(in crate::object_header) const CHECKSUM_LEN: usize = 4;
