//! Composition of version 2 object header records from typed or raw bodies.
//!
//! The record prefix is defined in "Version 2 Data Object Header Prefix" of the
//! [format specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two

use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use crate::attribute_info::AttributeInfoMessage;
use crate::attribute_message;
use crate::btree_k_values::BTreeKValues;
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};
use crate::data_layout;
use crate::dataspace;
use crate::datatype;
use crate::error::FormatError;
use crate::file_space_info;
use crate::fill_value;
use crate::filter_pipeline;
use crate::group_info::GroupInfo;
use crate::link;
use crate::link::info::LinkInfoMessage;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::reference_count::ObjectReferenceCountMessage;
use crate::object_header::v2::MessageRecordLayout;
use crate::shared_message;

/// An inline body whose type determines the object header message type.
///
/// This trait is sealed. A caller can pass a supported body by value or by reference to
/// [`HeaderMessage::new`].
pub trait MessageBody: Encode<Error: Into<FormatError>> {
    /// The message type to write in the record prefix.
    const MESSAGE_TYPE: MessageType;
}

impl<T: MessageBody> MessageBody for &T {
    const MESSAGE_TYPE: MessageType = T::MESSAGE_TYPE;
}

impl MessageBody for LinkInfoMessage {
    const MESSAGE_TYPE: MessageType = MessageType::LINK_INFO;
}

impl MessageBody for link::write::Link<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::LINK;
}

impl MessageBody for GroupInfo {
    const MESSAGE_TYPE: MessageType = MessageType::GROUP_INFO;
}

impl MessageBody for fill_value::write::FillValue<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::FILL_VALUE;
}

impl MessageBody for filter_pipeline::write::FilterPipeline<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::FILTER_PIPELINE;
}

impl MessageBody for AttributeInfoMessage {
    const MESSAGE_TYPE: MessageType = MessageType::ATTRIBUTE_INFO;
}

impl MessageBody for attribute_message::write::AttributeBody<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::ATTRIBUTE;
}

impl MessageBody for dataspace::write::Dataspace<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::DATASPACE;
}

impl MessageBody for datatype::write::Datatype<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::DATATYPE;
}

impl MessageBody for data_layout::write::DataLayout<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::DATA_LAYOUT;
}

impl MessageBody for BTreeKValues {
    const MESSAGE_TYPE: MessageType = MessageType::B_TREE_K_VALUES;
}

impl MessageBody for file_space_info::write::FileSpaceInfo<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::FILE_SPACE_INFO;
}

impl MessageBody for ObjectReferenceCountMessage {
    const MESSAGE_TYPE: MessageType = MessageType::OBJECT_REFERENCE_COUNT;
}

/// A message type whose record may hold a shared message reference in place of the message.
// libhdf5 marks these message classes `H5O_SHARE_IS_SHARABLE` (`H5Osdspace.c`, `H5Odtype.c`,
// `H5Ofill.c`, `H5Opline.c` and `H5Oattr.c`), and `H5O__chunk_deserialize` in `H5Ocache.c` rejects
// the shared flag on any other class, HDF5 2.2.0.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShareableMessageType {
    Dataspace,
    Datatype,
    FillValueOld,
    FillValue,
    FilterPipeline,
    Attribute,
}

impl ShareableMessageType {
    pub(in crate::object_header) const fn message_type(self) -> MessageType {
        match self {
            Self::Dataspace => MessageType::DATASPACE,
            Self::Datatype => MessageType::DATATYPE,
            Self::FillValueOld => MessageType::FILL_VALUE_OLD,
            Self::FillValue => MessageType::FILL_VALUE,
            Self::FilterPipeline => MessageType::FILTER_PIPELINE,
            Self::Attribute => MessageType::ATTRIBUTE,
        }
    }

    const fn type_byte(self) -> u8 {
        match self {
            Self::Dataspace => const { RecordPrefix::type_byte(MessageType::DATASPACE) },
            Self::Datatype => const { RecordPrefix::type_byte(MessageType::DATATYPE) },
            Self::FillValueOld => const { RecordPrefix::type_byte(MessageType::FILL_VALUE_OLD) },
            Self::FillValue => const { RecordPrefix::type_byte(MessageType::FILL_VALUE) },
            Self::FilterPipeline => const { RecordPrefix::type_byte(MessageType::FILTER_PIPELINE) },
            Self::Attribute => const { RecordPrefix::type_byte(MessageType::ATTRIBUTE) },
        }
    }
}

/// A version 2 object header message with a checked prefix and body length.
///
/// Constructed by [`HeaderMessage::new`], [`HeaderMessage::raw`], or [`HeaderMessage::shared`].
/// Retains the selected prefix layout for sizing and writing.
#[derive(Debug)]
pub struct HeaderMessage<B> {
    prefix: RecordPrefix,
    body: B,
}

impl<B: MessageBody> HeaderMessage<B> {
    /// Prepares an inline header message whose type comes from its body.
    ///
    /// Retains `flags` and includes `creation_index` when `layout` tracks creation order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTooLarge`] if the body exceeds [`u16::MAX`]
    /// bytes, or [`FormatError::SharedFlagForInlineMessage`] if [`MessageFlags::SHARED`] is set.
    /// Checks the body length before the shared flag.
    ///
    /// # Examples
    ///
    /// Writes a Group Info header message into a slice with room for one extra byte.
    ///
    /// ```
    /// use hdf5_pure_format::__private::write::HeaderMessage;
    /// use hdf5_pure_format::__private::{GroupInfo, MessageFlags, MessageRecordLayout};
    /// use hdf5_pure_format::FormatError;
    ///
    /// let record = HeaderMessage::new(
    ///     MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    ///     MessageFlags::CONSTANT,
    ///     0,
    ///     GroupInfo::DEFAULT,
    /// )?;
    /// let mut output = [0xa5; 7];
    /// assert_eq!(record.write_into(&mut output)?, 6);
    /// assert_eq!(output, [0x0a, 2, 0, 0x01, 0, 0, 0xa5]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn new(
        layout: MessageRecordLayout,
        flags: MessageFlags,
        creation_index: u16,
        body: B,
    ) -> Result<Self, FormatError> {
        let message_type = const { RecordPrefix::type_byte(B::MESSAGE_TYPE) };
        let prefix = RecordPrefix::new(
            layout,
            message_type,
            flags,
            creation_index,
            body.encoded_len(),
        )?;
        prefix.require_inline()?;
        Ok(Self { prefix, body })
    }
}

impl<'a> HeaderMessage<&'a [u8]> {
    /// Prepares a header message that borrows its already encoded body bytes.
    ///
    /// Retains `message_type`, `flags`, and `body`, including unknown types and shared message
    /// references. Includes `creation_index` when `layout` tracks creation order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ObjectHeaderMessageTypeTooLarge`] if the message type exceeds
    /// [`u8::MAX`], or [`FormatError::ObjectHeaderMessageTooLarge`] if the body exceeds
    /// [`u16::MAX`] bytes. Checks the type before the body length.
    ///
    /// # Examples
    ///
    /// Appends an existing header message with an unknown message type.
    ///
    /// ```
    /// use hdf5_pure_format::__private::write::HeaderMessage;
    /// use hdf5_pure_format::__private::{MessageFlags, MessageRecordLayout};
    /// use hdf5_pure_format::{FormatError, MessageType};
    ///
    /// let body = [0xaa, 0xbb];
    /// let record = HeaderMessage::raw(
    ///     MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    ///     MessageFlags::MARK_IF_UNKNOWN | MessageFlags::WAS_UNKNOWN,
    ///     0,
    ///     MessageType::from_u16(0xff),
    ///     &body,
    /// )?;
    /// let mut output = vec![0xa5];
    /// record.append_to(&mut output)?;
    /// assert_eq!(output, [0xa5, 0xff, 2, 0, 0x30, 0xaa, 0xbb]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn raw(
        layout: MessageRecordLayout,
        flags: MessageFlags,
        creation_index: u16,
        message_type: MessageType,
        body: &'a [u8],
    ) -> Result<Self, FormatError> {
        let prefix = RecordPrefix::new(
            layout,
            RecordPrefix::checked_type_byte(message_type)?,
            flags,
            creation_index,
            body.len(),
        )?;
        Ok(Self { prefix, body })
    }
}

impl HeaderMessage<shared_message::write::SharedReference> {
    /// Prepares a header message that holds `reference` in place of a message of type
    /// `message_type`.
    ///
    /// Adds [`MessageFlags::SHARED`] to `flags`, and includes `creation_index` when `layout` tracks
    /// creation order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SharedMessageForbidsSharing`] if `flags` contains
    /// [`MessageFlags::FORBID_SHARING`]. `H5O__chunk_deserialize` makes the same check
    /// (`H5Ocache.c`, HDF5 2.2.0).
    ///
    /// # Examples
    ///
    /// Places a reference to a committed datatype in a header message with the constant flag.
    ///
    /// ```
    /// use hdf5_pure_core::{FormatError, OffsetWidth, RelativeAddress};
    /// use hdf5_pure_format::__private::write::{self, HeaderMessage};
    /// use hdf5_pure_format::__private::{
    ///     Encode, MessageFlags, MessageRecordLayout, ShareableMessageType,
    /// };
    ///
    /// let reference =
    ///     write::SharedReference::object_header(OffsetWidth::Two, RelativeAddress::new(0x1234))?;
    /// let record = HeaderMessage::shared(
    ///     MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    ///     MessageFlags::CONSTANT,
    ///     0,
    ///     ShareableMessageType::Datatype,
    ///     reference,
    /// )?;
    /// assert_eq!(record.to_bytes()?, [0x03, 4, 0, 0x03, 2, 2, 0x34, 0x12]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn shared(
        layout: MessageRecordLayout,
        flags: MessageFlags,
        creation_index: u16,
        message_type: ShareableMessageType,
        reference: shared_message::write::SharedReference,
    ) -> Result<Self, FormatError> {
        let type_byte = message_type.type_byte();
        if flags.contains(MessageFlags::FORBID_SHARING) {
            return Err(FormatError::SharedMessageForbidsSharing {
                message_type: u16::from(type_byte),
                flags: flags.get(),
            });
        }
        let prefix = RecordPrefix::new(
            layout,
            type_byte,
            flags | MessageFlags::SHARED,
            creation_index,
            reference.encoded_len(),
        )?;
        Ok(Self {
            prefix,
            body: reference,
        })
    }
}

impl<B> HeaderMessage<B> {
    /// Returns the exact byte count of the selected message prefix and body.
    pub fn encoded_size(&self) -> usize {
        self.prefix.encoded_size()
    }
}

impl<B: Encode<Error: Into<FormatError>>> HeaderMessage<B> {
    /// Borrows the header message for a batch containing different body types.
    pub fn as_record(&self) -> HeaderMessageRef<'_> {
        HeaderMessageRef {
            prefix: &self.prefix,
            encoding: self,
        }
    }

    /// Writes the header message at the start of `output` and returns the number of bytes written.
    ///
    /// Leaves bytes after the message unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than [`Self::encoded_size`].
    /// The error reports the encoded length as `expected` and `output.len()` as `available`.
    /// Propagates encoding errors from the body. Leaves the destination unchanged on error.
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        self.encode_into(output)
    }

    /// Appends the message prefix and body to `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving space fails. Propagates encoding
    /// errors from the body. Leaves the previous bytes and length unchanged on error.
    pub fn append_to(&self, output: &mut Vec<u8>) -> Result<(), FormatError> {
        let start = self.prefix.reserve_append(output)?;
        let result = self.write_record(&mut output[start..]);
        finish_append(output, start, result)
    }

    /// Writes the body before the prefix.
    ///
    /// # Errors
    ///
    /// Propagates encoding errors from the body, leaving `output` unchanged on error.
    ///
    /// # Panics
    ///
    /// Panics if `output` is shorter than the record prefix.
    fn write_record(&self, output: &mut [u8]) -> Result<(), FormatError> {
        let (prefix, body) = output.split_at_mut(self.prefix.layout.prefix_len());
        self.body.encode_into(body).map_err(Into::into)?;
        self.prefix.write_into(prefix);
        Ok(())
    }
}

impl HeaderMessage<link::write::Link<'_>> {
    /// Returns the hard-link address range relative to the start of the header message.
    ///
    /// The address offset includes the retained prefix length. Returns [`None`] for a
    /// symbolic or user-defined target.
    pub fn hard_link_address_range(&self) -> Option<Range<usize>> {
        let prefix = self.prefix.layout.prefix_len();
        self.body
            .hard_link_address_range()
            .map(|field| prefix + field.start..prefix + field.end)
    }
}

impl HeaderMessage<attribute_message::write::AttributeBody<'_>> {
    /// Returns the range of the attribute's datatype bytes relative to the start of the header
    /// message.
    pub fn datatype_range(&self) -> Range<usize> {
        let prefix = self.prefix.layout.prefix_len();
        let datatype = self.body.fields().datatype();
        prefix + datatype.start..prefix + datatype.end
    }

    /// Returns the range of the attribute's element bytes relative to the start of the header
    /// message.
    pub fn value_range(&self) -> Range<usize> {
        let prefix = self.prefix.layout.prefix_len();
        let values = self.body.fields().values();
        prefix + values.start..prefix + values.end
    }
}

impl<B: Encode<Error: Into<FormatError>>> Encode for HeaderMessage<B> {
    type Error = FormatError;

    fn encoded_len(&self) -> usize {
        self.encoded_size()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let len = self.encoded_len();
        self.write_record(destination(output, len)?)?;
        Ok(len)
    }
}

impl<B> Sealed for HeaderMessage<B> {}

/// A borrowed version 2 object header message with its checked prefix and body length.
///
/// Obtain one through [`HeaderMessage::as_record`] and pass it to
/// [`ObjectHeaderWriter::with_records`][batch].
///
/// [batch]: crate::object_header::ObjectHeaderWriter::with_records
pub struct HeaderMessageRef<'a> {
    prefix: &'a RecordPrefix,
    encoding: &'a dyn Encode<Error = FormatError>,
}

impl HeaderMessageRef<'_> {
    /// Checks whether the message and header agree on including a creation index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if only one layout includes a creation index.
    pub(crate) fn require_layout(&self, layout: MessageRecordLayout) -> Result<(), FormatError> {
        if self.prefix.layout.tracks_creation_order() != layout.tracks_creation_order() {
            return Err(FormatError::Internal(
                "prepared record and header disagree on creation index presence".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn encoded_size(&self) -> usize {
        self.prefix.encoded_size()
    }

    /// Writes the prefix and body at the start of `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if the complete message exceeds `output.len()`
    /// and propagates body encoding errors. Leaves `output` unchanged on error.
    pub(crate) fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        self.encoding.encode_into(output)
    }
}

impl fmt::Debug for HeaderMessageRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeaderMessageRef")
            .field("prefix", &self.prefix)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub(super) struct RecordPrefix {
    message_type: u8,
    body_len: u16,
    flags: MessageFlags,
    creation_index: u16,
    layout: MessageRecordLayout,
}

impl RecordPrefix {
    /// Returns the one-byte type code stored in a version 2 record prefix.
    ///
    /// # Panics
    ///
    /// Panics if the message type exceeds [`u8::MAX`].
    pub(super) const fn type_byte(message_type: MessageType) -> u8 {
        let [low, high] = message_type.to_u16().to_le_bytes();
        assert!(high == 0);
        low
    }

    fn checked_type_byte(message_type: MessageType) -> Result<u8, FormatError> {
        let type_code = message_type.to_u16();
        u8::try_from(type_code)
            .map_err(|_error| FormatError::ObjectHeaderMessageTypeTooLarge(type_code))
    }

    pub(super) const fn from_fields(
        layout: MessageRecordLayout,
        message_type: u8,
        flags: MessageFlags,
        creation_index: u16,
        body_len: u16,
    ) -> Self {
        Self {
            message_type,
            body_len,
            flags,
            creation_index,
            layout,
        }
    }

    fn new(
        layout: MessageRecordLayout,
        message_type: u8,
        flags: MessageFlags,
        creation_index: u16,
        body_len: usize,
    ) -> Result<Self, FormatError> {
        let body_len =
            u16::try_from(body_len).map_err(|_error| FormatError::ObjectHeaderMessageTooLarge {
                message_type: u16::from(message_type),
                size: body_len,
            })?;
        Ok(Self::from_fields(
            layout,
            message_type,
            flags,
            creation_index,
            body_len,
        ))
    }

    fn require_inline(&self) -> Result<(), FormatError> {
        if self.flags.is_shared() {
            return Err(FormatError::SharedFlagForInlineMessage {
                message_type: u16::from(self.message_type),
                flags: self.flags.get(),
            });
        }
        Ok(())
    }

    fn encoded_size(&self) -> usize {
        const { assert!(usize::BITS >= 32) };
        self.layout.prefix_len() + usize::from(self.body_len)
    }

    /// Appends zeroed space for the complete record and returns its starting offset in `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving space fails, leaving the buffer's
    /// bytes and length unchanged.
    fn reserve_append(&self, output: &mut Vec<u8>) -> Result<usize, FormatError> {
        let len = self.encoded_size();
        output
            .try_reserve(len)
            .map_err(|source| FormatError::AllocationFailed {
                values: len,
                source,
            })?;
        let start = output.len();
        output.resize(start + len, 0);
        Ok(start)
    }

    pub(super) fn write_into(&self, output: &mut [u8]) {
        let [size_low, size_high] = self.body_len.to_le_bytes();
        let fields = [self.message_type, size_low, size_high, self.flags.get()];
        let (prefix, creation_index) = output.split_at_mut(fields.len());
        prefix.copy_from_slice(&fields);
        if self.layout.tracks_creation_order() {
            creation_index.copy_from_slice(&self.creation_index.to_le_bytes());
        }
    }
}

impl Encode for [u8] {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.len()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        destination(output, self.len())?.copy_from_slice(self);
        Ok(self.len())
    }
}

impl Sealed for [u8] {}

fn destination(output: &mut [u8], len: usize) -> Result<&mut [u8], UnexpectedEof> {
    let available = output.len();
    output
        .get_mut(..len)
        .ok_or_else(|| UnexpectedEof::new(len, available))
}

fn finish_append(
    output: &mut Vec<u8>,
    start: usize,
    result: Result<(), FormatError>,
) -> Result<(), FormatError> {
    if result.is_err() {
        output.truncate(start);
    }
    result
}

#[cfg(test)]
#[path = "tests/header_message.rs"]
mod tests;
