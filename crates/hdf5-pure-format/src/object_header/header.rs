use alloc::vec::Vec;

use super::ObjectHeaderPrefix;
use super::body::BorrowedBody;
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;

/// The four-byte signature that opens a version 2 object header.
pub const OHDR_SIGNATURE: [u8; 4] = *b"OHDR";

/// A single parsed header message.
///
/// Retains the message body, record flags, and optional creation index.
#[derive(Debug, Clone)]
pub struct HeaderMessage {
    /// The message type.
    pub msg_type: MessageType,
    /// Size of the message data in bytes.
    pub size: usize,
    /// The record's flags. `data` holds a reference to the message when
    /// [`MessageFlags::SHARED`] is set.
    pub flags: MessageFlags,
    /// Creation order (v2 only, when tracking is enabled).
    pub creation_order: Option<u16>,
    /// The record's body, including any bytes after the encoded message, such as the alignment
    /// padding of a version 1 object header.
    pub data: Vec<u8>,
}

/// A parsed HDF5 object header.
///
/// Contains the non-NIL messages selected by the filter. For version 2, [`prefix`](Self::prefix)
/// holds the record layout and optional timestamps and attribute thresholds, including when
/// message filtering removes every record.
#[derive(Debug, Clone)]
pub struct ObjectHeader {
    /// The object header version, read from the prefix.
    pub version: ObjectHeaderVersion,
    /// The version 2 record layout and optional prefix fields, or `None` for version 1.
    pub prefix: Option<ObjectHeaderPrefix>,
    /// The messages retained from the initial chunk and its continuations.
    pub messages: Vec<HeaderMessage>,
    /// Object reference count (v1 only).
    pub reference_count: Option<u32>,
    /// Contains the v2 object header flags. Version 1 uses zero.
    pub flags: u8,
    /// Access time, when present in a version 2 prefix.
    pub access_time: Option<u32>,
    /// Modification time, when present in a version 2 prefix.
    pub modification_time: Option<u32>,
    /// Change time, when present in a version 2 prefix.
    pub change_time: Option<u32>,
    /// Birth time, when present in a version 2 prefix.
    pub birth_time: Option<u32>,
}

impl ObjectHeader {
    /// Returns each retained message with its body as an object header record of
    /// [`Self::version`].
    ///
    /// A body can extend past its message, see [`BodyOrigin::ObjectHeaderRecord`].
    ///
    /// [`BodyOrigin::ObjectHeaderRecord`]: super::BodyOrigin::ObjectHeaderRecord
    pub fn message_bodies(&self) -> impl Iterator<Item = (&HeaderMessage, BorrowedBody<'_>)> {
        self.messages.iter().map(|message| {
            (
                message,
                BorrowedBody::object_header_record(&message.data, self.version),
            )
        })
    }

    /// Returns `true` if the header retains a message of type `msg_type`.
    pub fn has_message(&self, msg_type: MessageType) -> bool {
        self.messages
            .iter()
            .any(|message| message.msg_type == msg_type)
    }

    /// Returns `true` if the header describes a version 1 or version 2 group.
    ///
    /// Returns `true` when [`Self::is_v1_group`] or [`Self::is_v2_group`] is `true`.
    pub fn is_group(&self) -> bool {
        self.is_v1_group() || self.is_v2_group()
    }

    /// Returns `true` if the header retains [`MessageType::SYMBOL_TABLE`].
    pub fn is_v1_group(&self) -> bool {
        self.has_message(MessageType::SYMBOL_TABLE)
    }

    /// Returns `true` if the header retains [`MessageType::LINK_INFO`] or [`MessageType::LINK`].
    pub fn is_v2_group(&self) -> bool {
        self.messages
            .iter()
            .any(|message| matches!(message.msg_type, MessageType::LINK_INFO | MessageType::LINK))
    }

    /// Returns `true` if the header describes a committed datatype.
    ///
    /// Returns `true` when the header retains [`MessageType::DATATYPE`], does not retain
    /// [`MessageType::DATA_LAYOUT`], and [`Self::is_group`] is `false`. `H5O__obj_class_real` in
    /// `H5Oint.c`, HDF5 2.2.0, tests for a group, then a dataset, then a datatype.
    pub fn is_named_datatype(&self) -> bool {
        self.has_message(MessageType::DATATYPE)
            && !self.has_message(MessageType::DATA_LAYOUT)
            && !self.is_group()
    }
}

/// The class of an object, determined from the messages of its object header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectClass {
    Dataset,
    Group,
    NamedDatatype,
    /// An object that does not match any of the other classes.
    Unknown,
}

impl From<&ObjectHeader> for ObjectClass {
    /// Classifies `header` as a group, dataset, named datatype, or unknown object.
    ///
    /// Checks [`ObjectHeader::is_group`], then [`MessageType::DATA_LAYOUT`], then
    /// [`ObjectHeader::is_named_datatype`]. `H5O__obj_class_real` in `H5Oint.c`, HDF5 2.2.0,
    /// applies the same precedence.
    fn from(header: &ObjectHeader) -> Self {
        if header.is_group() {
            Self::Group
        } else if header.has_message(MessageType::DATA_LAYOUT) {
            Self::Dataset
        } else if header.is_named_datatype() {
            Self::NamedDatatype
        } else {
            Self::Unknown
        }
    }
}

/// The version of an object header.
///
/// Both versions are defined in "Data Object Header Prefix" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_prefix
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectHeaderVersion {
    /// Version 1, whose message bodies are padded to a multiple of 8 bytes.
    One,
    /// Version 2, which starts with the `OHDR` signature and stores its message records without
    /// padding.
    Two,
}
