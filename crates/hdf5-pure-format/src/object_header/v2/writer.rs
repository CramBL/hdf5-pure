//! Version 2 object-header serialization.

use alloc::vec;
use alloc::vec::Vec;

use crate::address::RelativeAddress;
use crate::bytes::UnexpectedEof;
use crate::checksum;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::group_info::GroupInfo;
use crate::link;
use crate::link::info::LinkInfoMessage;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v2::header_message::RecordPrefix;
use crate::object_header::v2::{
    CHECKSUM_LEN, HeaderMessage, HeaderMessageRef, MessageBody, ObjectHeaderAllocationGeometry,
    ObjectHeaderChunkEncoding, ObjectHeaderContinuedChunkZero, ObjectHeaderPrefix,
};
use crate::width::{FormatWidths, OffsetWidth, UintWidth};

/// A writer for checksummed version 2 object headers.
///
/// Appends message records to a single buffer. Writes the supplied prefix properties and
/// record flags. Includes each record's creation index when the layout tracks creation order.
/// These fields are defined in "Version 2 Data Object Header Prefix" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[derive(Debug)]
pub struct ObjectHeaderWriter {
    prefix: ObjectHeaderPrefix,
    buffer: Vec<u8>,
    messages_start: usize,
    records: RecordSet,
}

impl ObjectHeaderWriter {
    /// Creates an object header writer with no messages.
    ///
    /// Uses [`ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS`].
    pub fn new() -> Self {
        Self::with_prefix(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS)
    }

    /// Creates an empty writer that retains `prefix` for serialization.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_format::__private::{
    ///     AttributePhaseChange, ObjectHeaderPrefix, ObjectHeaderWriter, ParsedObjectHeaderPrefix,
    /// };
    ///
    /// let prefix = ObjectHeaderPrefix {
    ///     attribute_phase_change: Some(AttributePhaseChange {
    ///         max_compact: 32,
    ///         min_dense: 24,
    ///     }),
    ///     ..ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
    /// };
    /// let bytes = ObjectHeaderWriter::with_prefix(prefix).serialize()?;
    /// assert_eq!(ParsedObjectHeaderPrefix::parse_prefix(&bytes)?.prefix(), prefix);
    /// # Ok::<(), hdf5_pure_format::FormatError>(())
    /// ```
    pub fn with_prefix(prefix: ObjectHeaderPrefix) -> Self {
        Self {
            prefix,
            buffer: Vec::new(),
            messages_start: prefix.prefix_len_for_messages(0),
            records: RecordSet::All,
        }
    }

    /// Starts a header with a batch of typed or raw header messages.
    ///
    /// Skips [`None`] entries and writes the remaining records in slice order. Reserves space
    /// for the complete batch before writing any record.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a record and the header disagree on whether to write
    /// a creation index, [`FormatError::OffsetOverflow`] if the header extent exceeds
    /// [`usize::MAX`], or [`FormatError::AllocationFailed`] if reserving space fails.
    /// Propagates body encoding errors.
    ///
    /// # Examples
    ///
    /// Writes typed Group Info and Object Reference Count records.
    ///
    /// ```
    /// use hdf5_pure_format::__private::write::HeaderMessage;
    /// use hdf5_pure_format::__private::{
    ///     DecodePrefix, GroupInfo, MessageFlags, ObjectHeaderPrefix, ObjectHeaderRootChunk,
    ///     ObjectHeaderWriter, ObjectReferenceCountMessage,
    /// };
    /// use hdf5_pure_format::{FormatError, MessageType};
    ///
    /// let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    /// let group_info = HeaderMessage::new(prefix.layout, MessageFlags::NONE, 0, GroupInfo::DEFAULT)?;
    /// let count = HeaderMessage::new(
    ///     prefix.layout,
    ///     MessageFlags::FORBID_SHARING,
    ///     0,
    ///     ObjectReferenceCountMessage::new(2),
    /// )?;
    /// let records = [Some(group_info.as_record()), None, Some(count.as_record())];
    /// let bytes = ObjectHeaderWriter::with_records(prefix, &records)?.serialize()?;
    /// let root = ObjectHeaderRootChunk::decode_prefix(&bytes, ())?.into_value();
    /// let records: Vec<_> = root
    ///     .frame()
    ///     .records()
    ///     .map(|entry| entry.map(|entry| entry.record()))
    ///     .collect::<Result<Vec<_>, _>>()?
    ///     .into_iter()
    ///     .flatten()
    ///     .collect();
    /// assert_eq!(records.len(), 2);
    /// assert_eq!(records[0].msg_type(), MessageType::GROUP_INFO);
    /// assert_eq!(records[0].body(), [0, 0]);
    /// assert_eq!(records[1].msg_type(), MessageType::OBJECT_REFERENCE_COUNT);
    /// assert_eq!(records[1].body(), [0, 2, 0, 0, 0]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn with_records(
        prefix: ObjectHeaderPrefix,
        records: &[Option<HeaderMessageRef<'_>>],
    ) -> Result<Self, FormatError> {
        Self::with_records_and_extra_capacity(prefix, records, 0)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format constructor behind #[doc(hidden)] __private"
    )]
    pub fn with_records_and_extra_capacity(
        prefix: ObjectHeaderPrefix,
        records: &[Option<HeaderMessageRef<'_>>],
        extra_records_len: usize,
    ) -> Result<Self, FormatError> {
        let records_len = records.iter().flatten().try_fold(0, |len, record| {
            record.require_layout(prefix.layout)?;
            add_extent(len, record.encoded_size())
        })?;
        let reserved_len = add_extent(records_len, extra_records_len)?;
        let mut writer = Self::with_prefix(prefix);
        writer.reserve_prefix_for(reserved_len)?;
        let start = writer.messages_start;
        writer.buffer.resize(start + records_len, 0);
        let mut remaining = &mut writer.buffer[start..];
        for record in records.iter().flatten() {
            let (destination, rest) = remaining.split_at_mut(record.encoded_size());
            record.write_into(destination)?;
            remaining = rest;
        }
        Ok(writer)
    }

    /// Starts a group header with Link Info, Group Info, and inline Link records in that order.
    ///
    /// A defined heap address in `link_info` selects dense storage and requires an empty
    /// `links` iterator. Inline hard links use the offset width retained by `link_info`.
    /// Uses the length of `links` to reserve space for the link record prefixes.
    /// Subsequent appends reject Link, Link Info, Group Info, and Symbol Table records.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if an inline Link body exceeds
    /// [`crate::error::OBJECT_HEADER_MESSAGE_MAX`], [`FormatError::InlineLinksWithDenseStorage`]
    /// for an inline link with dense storage, or [`FormatError::LinkOffsetWidthMismatch`] for
    /// a hard link with a different offset width. Checks the body length, storage mode, and
    /// offset width in that order for each link.
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the estimated extent exceeds [`usize::MAX`],
    /// or [`FormatError::AllocationFailed`] if reserving output space fails. Propagates errors
    /// from `links`.
    ///
    /// # Examples
    ///
    /// Writes a compact group header with one hard link.
    ///
    /// ```
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::write;
    /// use hdf5_pure_format::__private::{
    ///     DecodePrefix, GroupInfo, LinkInfoMessage, ObjectHeaderPrefix, ObjectHeaderRootChunk,
    ///     ObjectHeaderWriter,
    /// };
    /// use hdf5_pure_format::{CharacterSet, MessageType, OffsetWidth};
    ///
    /// let info = LinkInfoMessage::compact(OffsetWidth::Two, None, false);
    /// let link = write::Link::hard(
    ///     OffsetWidth::Two,
    ///     "alias",
    ///     RelativeAddress::new(0x1234),
    ///     None,
    ///     CharacterSet::Ascii,
    /// )?;
    /// let writer = ObjectHeaderWriter::for_group(
    ///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    ///     &info,
    ///     &GroupInfo::DEFAULT,
    ///     core::iter::once(Ok(link)),
    /// )?;
    /// let bytes = writer.serialize()?;
    /// let root = ObjectHeaderRootChunk::decode_prefix(&bytes, ())?.into_value();
    /// let records: Vec<_> = root
    ///     .frame()
    ///     .records()
    ///     .map(|entry| entry.map(|entry| entry.record()))
    ///     .collect::<Result<Vec<_>, _>>()?
    ///     .into_iter()
    ///     .flatten()
    ///     .collect();
    /// assert_eq!(records[2].msg_type(), MessageType::LINK);
    /// assert_eq!(records[2].body(), b"\x01\x00\x05alias\x34\x12");
    /// # Ok::<(), hdf5_pure_format::FormatError>(())
    /// ```
    pub fn for_group<'a>(
        prefix: ObjectHeaderPrefix,
        link_info: &LinkInfoMessage,
        group_info: &GroupInfo,
        links: impl ExactSizeIterator<Item = Result<link::write::Link<'a>, FormatError>>,
    ) -> Result<Self, FormatError> {
        let mut writer = Self::start_group(prefix, link_info, group_info, links.len())?;
        let offset_width = link_info.offset_width();
        let heap_address = link_info.fractal_heap_address();
        for link in links {
            writer.append_link(offset_width, heap_address, &link?)?;
        }
        writer.records = RecordSet::Supplemental;
        Ok(writer)
    }

    /// Appends an encoded body with empty flags and a creation index of zero when tracked.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::append_raw_record`].
    pub fn append_raw_message(
        &mut self,
        message_type: MessageType,
        body: &[u8],
    ) -> Result<(), FormatError> {
        self.append_raw_message_with_flags(message_type, body, MessageFlags::NONE)
    }

    /// Appends an encoded body with `flags` and a creation index of zero when tracked.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::append_raw_record`].
    pub fn append_raw_message_with_flags(
        &mut self,
        message_type: MessageType,
        body: &[u8],
        flags: MessageFlags,
    ) -> Result<(), FormatError> {
        self.append_raw_record(message_type, body, flags, 0)
    }

    /// Appends an encoded body with the supplied message type and flags.
    ///
    /// Writes `creation_index` when the layout tracks creation order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::QueuedGroupLinkMessage`] for a type rejected by [`Self::for_group`],
    /// or [`FormatError::AllocationFailed`] if reserving output space fails. Propagates errors
    /// from [raw message preparation].
    /// Leaves previous records unchanged on error.
    ///
    /// [raw message preparation]: crate::object_header::v2::HeaderMessage::raw
    pub fn append_raw_record(
        &mut self,
        message_type: MessageType,
        body: &[u8],
        flags: MessageFlags,
        creation_index: u16,
    ) -> Result<(), FormatError> {
        self.check_message_type(message_type)?;
        let record = HeaderMessage::raw(
            self.prefix.layout,
            flags,
            creation_index,
            message_type,
            body,
        )?;
        self.append_record(&record)
    }

    /// Encodes a typed inline body into the header with its associated message type.
    ///
    /// Writes `creation_index` when the layout tracks creation order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::QueuedGroupLinkMessage`] for a type rejected by [`Self::for_group`],
    /// or [`FormatError::AllocationFailed`] if reserving output space fails. Propagates errors
    /// from [typed message preparation] and the body encoder. Leaves previous records unchanged
    /// on error.
    ///
    /// [typed message preparation]: crate::object_header::v2::HeaderMessage::new
    pub fn append_message<B: MessageBody>(
        &mut self,
        body: B,
        flags: MessageFlags,
        creation_index: u16,
    ) -> Result<(), FormatError> {
        self.check_message_type(B::MESSAGE_TYPE)?;
        let record = HeaderMessage::new(self.prefix.layout, flags, creation_index, body)?;
        self.append_record(&record)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn append_nil_record(&mut self, record_len: usize) -> Result<(), FormatError> {
        if record_len == 0 {
            return Ok(());
        }
        let prefix_len = self.prefix.layout.prefix_len();
        let body_len = record_len.checked_sub(prefix_len).ok_or_else(|| {
            FormatError::Internal("NIL padding record length is shorter than its prefix".into())
        })?;
        let body_size =
            u16::try_from(body_len).map_err(|_error| FormatError::ObjectHeaderMessageTooLarge {
                message_type: MessageType::NIL.to_u16(),
                size: body_len,
            })?;
        self.reserve_prefix_for(record_len)?;
        self.buffer
            .try_reserve(record_len)
            .map_err(|source| FormatError::AllocationFailed {
                values: record_len,
                source,
            })?;
        let start = self.buffer.len();
        self.buffer.resize(start + record_len, 0);
        RecordPrefix::from_fields(
            self.prefix.layout,
            const { RecordPrefix::type_byte(MessageType::NIL) },
            MessageFlags::NONE,
            0,
            body_size,
        )
        .write_into(&mut self.buffer[start..start + prefix_len]);
        Ok(())
    }

    pub fn records_len(&self) -> usize {
        self.buffer.len().saturating_sub(self.messages_start)
    }

    pub fn records_mut(&mut self) -> &mut [u8] {
        if self.buffer.is_empty() {
            &mut []
        } else {
            &mut self.buffer[self.messages_start..]
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn continuation_capable_len(&self, widths: FormatWidths) -> Result<usize, FormatError> {
        let messages_len = self.records_len();
        let width = UintWidth::smallest_for_len(messages_len);
        let compact_len = self.prefix.prefix_len(width) + messages_len + CHECKSUM_LEN;
        let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(self.prefix, widths, 0)?;
        Ok(compact_len.max(min_len))
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format encoder behind #[doc(hidden)] __private"
    )]
    pub fn serialize_continuation_capable(
        self,
        widths: FormatWidths,
    ) -> Result<Vec<u8>, FormatError> {
        let min_len = ObjectHeaderContinuedChunkZero::minimum_chunk_len(self.prefix, widths, 0)?;
        let encoding = self.finish();
        if encoding.encoded_len() >= min_len {
            return encoding.into_bytes();
        }
        let geometry =
            ObjectHeaderAllocationGeometry::new(encoding.prefix, widths, encoding.records())?;
        let padded = geometry.root_chunk_encoding(min_len.to_u64())?;
        let mut bytes = vec![0u8; padded.encoded_len()];
        padded.encode_into(&mut bytes)?;
        Ok(bytes)
    }

    /// Finalizes the single-chunk header into a bounded encoder.
    ///
    /// Selects the smallest Size of Chunk #0 width that represents the byte length of the appended
    /// message records. Call [`Encode::encode_into`] to write the complete header into a
    /// caller-supplied slice, or [`ObjectHeaderEncoding::into_bytes`] to finish it into an owned
    /// buffer.
    pub fn finish(self) -> ObjectHeaderEncoding {
        debug_assert!(self.buffer.is_empty() || self.buffer.len() >= self.messages_start);
        let messages_len = self.buffer.len().saturating_sub(self.messages_start);
        let width = UintWidth::smallest_for_len(messages_len);
        let encoded_len = self.prefix.prefix_len(width) + messages_len + CHECKSUM_LEN;
        ObjectHeaderEncoding {
            prefix: self.prefix,
            width,
            buffer: self.buffer,
            messages_start: self.messages_start,
            encoded_len,
        }
    }

    /// Finishes the single-chunk header with its prefix and checksum.
    ///
    /// Uses the smallest chunk-size field that holds the length of the message records.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving final output space fails.
    pub fn serialize(self) -> Result<Vec<u8>, FormatError> {
        self.finish().into_bytes()
    }

    /// Reserves space for Link Info, Group Info, and `link_count` Link record prefixes.
    ///
    /// Appends Link Info followed by Group Info.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the reserved extent exceeds [`usize::MAX`],
    /// or [`FormatError::AllocationFailed`] if reserving output space fails.
    /// Propagates errors preparing and appending the initial records.
    fn start_group(
        prefix: ObjectHeaderPrefix,
        link_info: &LinkInfoMessage,
        group_info: &GroupInfo,
        link_count: usize,
    ) -> Result<Self, FormatError> {
        let layout = prefix.layout;
        let link_info_record = HeaderMessage::new(layout, MessageFlags::NONE, 0, link_info)?;
        let group_info_record = HeaderMessage::new(layout, MessageFlags::NONE, 0, group_info)?;
        let link_prefixes = link_count.saturating_mul(layout.prefix_len());
        let mut writer = Self::with_prefix(prefix);
        writer.reserve_prefix_for(add_extent(
            link_info_record.encoded_size() + group_info_record.encoded_size(),
            link_prefixes,
        )?)?;
        writer.append_record(&link_info_record)?;
        writer.append_record(&group_info_record)?;
        Ok(writer)
    }

    fn append_link(
        &mut self,
        group_width: OffsetWidth,
        heap_address: Option<RelativeAddress>,
        link: &link::write::Link<'_>,
    ) -> Result<(), FormatError> {
        let record = HeaderMessage::new(self.prefix.layout, MessageFlags::NONE, 0, link)?;
        if let Some(heap_address) = heap_address {
            return Err(FormatError::InlineLinksWithDenseStorage {
                heap_address: heap_address.get(),
            });
        }
        if let Some(link_width) = link
            .hard_offset_width()
            .filter(|&width| width != group_width)
        {
            return Err(FormatError::LinkOffsetWidthMismatch {
                group_width: group_width.get(),
                link_width: link_width.get(),
            });
        }
        self.append_record(&record)
    }

    fn append_record<B: Encode<Error: Into<FormatError>>>(
        &mut self,
        record: &HeaderMessage<B>,
    ) -> Result<(), FormatError> {
        self.reserve_prefix_for(record.encoded_size())?;
        record.append_to(&mut self.buffer)
    }

    /// Reserves the prefix, `records_len` bytes, and the checksum for an empty header buffer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the extent exceeds [`usize::MAX`], or
    /// [`FormatError::AllocationFailed`] if reserving output space fails.
    fn reserve_prefix_for(&mut self, records_len: usize) -> Result<(), FormatError> {
        if self.buffer.is_empty() {
            let prefix = self.prefix.prefix_len_for_messages(records_len);
            let capacity = add_extent(prefix + size_of::<u32>(), records_len)?;
            self.buffer.try_reserve_exact(capacity).map_err(|source| {
                FormatError::AllocationFailed {
                    values: capacity,
                    source,
                }
            })?;
            self.buffer.resize(prefix, 0);
            self.messages_start = prefix;
        }
        Ok(())
    }

    fn check_message_type(&self, message_type: MessageType) -> Result<(), FormatError> {
        if matches!(self.records, RecordSet::Supplemental)
            && matches!(
                message_type,
                MessageType::LINK
                    | MessageType::LINK_INFO
                    | MessageType::GROUP_INFO
                    | MessageType::SYMBOL_TABLE
            )
        {
            return Err(FormatError::QueuedGroupLinkMessage(message_type.to_u16()));
        }
        Ok(())
    }
}

impl Default for ObjectHeaderWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// A finalized single-chunk version 2 object header prepared for bounded encoding.
///
/// Created by [`ObjectHeaderWriter::finish`]. Its [`Encode`] implementation writes the `OHDR`
/// prefix, the appended message records, and the trailing Jenkins lookup3 checksum. Call
/// [`Self::into_bytes`] to finish the header into an owned buffer, reusing the writer's backing
/// storage when possible.
///
/// The header layout is defined in "Version 2 Data Object Header Prefix" of the
/// [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::__private::{
///     Encode, ObjectHeaderPrefix, ObjectHeaderWriter, ParsedObjectHeaderPrefix,
/// };
/// use hdf5_pure_format::MessageType;
///
/// let mut writer = ObjectHeaderWriter::new();
/// writer.append_raw_message(MessageType::DATATYPE, &[5, 6])?;
/// let encoding = writer.finish();
/// let mut bytes = vec![0; encoding.encoded_len()];
/// assert_eq!(encoding.encode_into(&mut bytes)?, bytes.len());
/// assert_eq!(
///     ParsedObjectHeaderPrefix::parse_prefix(&bytes)?.prefix(),
///     ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS
/// );
/// # Ok::<(), hdf5_pure_format::FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
#[derive(Debug)]
pub struct ObjectHeaderEncoding {
    prefix: ObjectHeaderPrefix,
    width: UintWidth,
    buffer: Vec<u8>,
    messages_start: usize,
    encoded_len: usize,
}

impl ObjectHeaderEncoding {
    /// Finishes the header into an owned buffer, reusing the writer's backing storage when
    /// possible.
    ///
    /// Writes the prefix and trailing Jenkins lookup3 checksum around the appended message
    /// records, shifting the records if the final prefix length differs from the reserved prefix
    /// length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving space for the final header fails.
    pub fn into_bytes(self) -> Result<Vec<u8>, FormatError> {
        if self.buffer.is_empty() {
            return self.to_bytes();
        }
        let mut buf = self.buffer;
        let end = buf.len();
        debug_assert!(end >= self.messages_start);
        let messages_len = end - self.messages_start;
        let prefix_len = self.prefix.prefix_len(self.width);
        let header_len = prefix_len + messages_len;
        let additional = self.encoded_len.saturating_sub(end);
        buf.try_reserve_exact(additional)
            .map_err(|source| FormatError::AllocationFailed {
                values: additional,
                source,
            })?;
        if prefix_len != self.messages_start {
            buf.resize(end.max(header_len), 0);
            buf.copy_within(self.messages_start..end, prefix_len);
        }
        buf.resize(self.encoded_len, 0);
        let (body, stored) = buf.split_at_mut(header_len);
        self.prefix
            .write_prefix_into(&mut body[..prefix_len], self.width, messages_len);
        stored.copy_from_slice(&checksum::jenkins_lookup3(body).to_le_bytes());
        buf.shrink_to_fit();
        Ok(buf)
    }

    fn records(&self) -> &[u8] {
        self.buffer.get(self.messages_start..).unwrap_or(&[])
    }
}

impl Encode for ObjectHeaderEncoding {
    type Error = UnexpectedEof;

    /// Returns the exact encoded length of the header in bytes, including its checksum.
    fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    /// Writes the complete header and its checksum at the start of `output`, returning the byte
    /// count.
    ///
    /// Preserves any bytes in `output` after the header.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        ObjectHeaderChunkEncoding::root_slice(
            self.prefix,
            self.width,
            self.records(),
            self.encoded_len,
        )
        .encode_into(output)
    }
}

impl Sealed for ObjectHeaderEncoding {}

#[derive(Debug)]
enum RecordSet {
    All,
    Supplemental,
}

fn add_extent(offset: usize, length: usize) -> Result<usize, FormatError> {
    offset
        .checked_add(length)
        .ok_or_else(|| FormatError::OffsetOverflow {
            offset: offset.to_u64(),
            length: length.to_u64(),
        })
}

#[cfg(test)]
#[path = "tests/writer.rs"]
mod tests;
