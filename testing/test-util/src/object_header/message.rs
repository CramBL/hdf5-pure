//! Object-header message records, type codes, and message flags.

use crate::bytes;
use crate::widths::Widths;

/// A header message record for a version 1 or version 2 object header.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Message {
    /// The header message type code.
    pub msg_type: MessageType,
    /// The header message flags byte.
    pub flags: MessageFlags,
    /// The creation-order index stored when a version 2 header tracks message creation order.
    ///
    /// Version 1 object-header encoders do not write this field.
    pub creation_order: u16,
    /// The encoded message body bytes.
    pub data: Vec<u8>,
}

impl Message {
    /// Returns a message with type `msg_type`, body `data`, and [`MessageFlags::NONE`].
    pub fn new(msg_type: MessageType, data: &[u8]) -> Self {
        Self {
            msg_type,
            flags: MessageFlags::NONE,
            creation_order: 0,
            data: data.to_vec(),
        }
    }

    /// Returns a zero-filled NIL message of `size` bytes.
    pub fn nil(size: usize) -> Self {
        Self::new(MessageType::NIL, &vec![0; size])
    }

    /// Returns an Object Header Continuation message that stores address `at` and length `length`.
    ///
    /// # Panics
    ///
    /// Panics if `widths.offset` or `widths.length` is outside `1..=8`, or if `at` or `length`
    /// does not fit its field width.
    pub fn continuation(at: u64, length: u64, widths: Widths) -> Self {
        let mut pointer = Vec::new();
        bytes::push_uint(&mut pointer, at, widths.offset);
        bytes::push_uint(&mut pointer, length, widths.length);
        Self::new(MessageType::OBJECT_HEADER_CONTINUATION, &pointer)
    }

    /// Returns an Object Header Continuation message that stores the undefined address and a
    /// length of `length` bytes.
    ///
    /// # Panics
    ///
    /// Panics if `widths.offset` or `widths.length` is outside `1..=8`, or if `length` does not
    /// fit `widths.length` bytes.
    pub fn undefined_continuation(length: u64, widths: Widths) -> Self {
        let mut pointer = Vec::new();
        bytes::push_undefined_address(&mut pointer, widths.offset);
        bytes::push_uint(&mut pointer, length, widths.length);
        Self::new(MessageType::OBJECT_HEADER_CONTINUATION, &pointer)
    }

    /// Returns a version 0 Object Reference Count message with no flags set.
    ///
    /// Stores `count` as four little-endian bytes after the version byte. The message is defined
    /// in "The Object Reference Count Message" of the [format specification, version 4.0][spec].
    ///
    /// # Examples
    ///
    /// ```
    /// use test_util::object_header::{Message, MessageType};
    ///
    /// let message = Message::reference_count(0x1234_5678);
    /// assert_eq!(message.msg_type, MessageType::OBJECT_REFERENCE_COUNT);
    /// assert_eq!(message.data, [0, 0x78, 0x56, 0x34, 0x12]);
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_refcount
    pub fn reference_count(count: u32) -> Self {
        let mut body = [REFERENCE_COUNT_VERSION; REFERENCE_COUNT_LEN];
        body[REFERENCE_COUNT_PREFIX_LEN..].copy_from_slice(&count.to_le_bytes());
        Self::new(MessageType::OBJECT_REFERENCE_COUNT, &body)
    }

    /// Returns a version 1 Object Modification Time message (`0x0012`) storing `seconds`.
    pub fn modification_time(seconds: u32) -> Self {
        let [b0, b1, b2, b3] = seconds.to_le_bytes();
        Self::new(
            MessageType::OBJECT_MODIFICATION_TIME,
            &[MODIFICATION_TIME_VERSION, 0, 0, 0, b0, b1, b2, b3],
        )
    }

    /// Returns an Object Modification Time (Old) message (`0x000E`) storing 14 UTC digits.
    pub fn modification_time_old(digits: &[u8; MODIFICATION_TIME_OLD_DIGITS_LEN]) -> Self {
        let mut body = [0; MODIFICATION_TIME_OLD_LEN];
        body[..MODIFICATION_TIME_OLD_DIGITS_LEN].copy_from_slice(digits);
        Self::new(MessageType::OBJECT_MODIFICATION_TIME_OLD, &body)
    }

    /// Sets the message flags byte.
    #[must_use]
    pub fn with_flags(mut self, flags: MessageFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Sets the message creation-order index.
    #[must_use]
    pub fn with_creation_order(mut self, creation_order: u16) -> Self {
        self.creation_order = creation_order;
        self
    }
}

/// The type code of a header message record.
///
/// Version 1 records store two bytes and version 2 records store one byte, panicking on values
/// above [`u8::MAX`]. Construct `MessageType` directly to test an unassigned type code such as
/// `MessageType(0x00FF)`.
///
/// Message types are defined in "Data Object Header Messages" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg_catalog
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MessageType(pub u16);

impl MessageType {
    /// NIL message (`0x0000`).
    pub const NIL: Self = Self(0x0000);
    /// Dataspace message (`0x0001`).
    pub const DATASPACE: Self = Self(0x0001);
    /// Link Info message (`0x0002`).
    pub const LINK_INFO: Self = Self(0x0002);
    /// Datatype message (`0x0003`).
    pub const DATATYPE: Self = Self(0x0003);
    /// Fill Value (Old) message (`0x0004`).
    pub const FILL_VALUE_OLD: Self = Self(0x0004);
    /// Fill Value message (`0x0005`).
    pub const FILL_VALUE: Self = Self(0x0005);
    /// Link message (`0x0006`).
    pub const LINK: Self = Self(0x0006);
    /// External Data Files message (`0x0007`).
    pub const EXTERNAL_DATA_FILES: Self = Self(0x0007);
    /// Data Layout message (`0x0008`).
    pub const DATA_LAYOUT: Self = Self(0x0008);
    /// Bogus message (`0x0009`).
    pub const BOGUS: Self = Self(0x0009);
    /// Group Info message (`0x000A`).
    pub const GROUP_INFO: Self = Self(0x000A);
    /// Filter Pipeline message (`0x000B`).
    pub const FILTER_PIPELINE: Self = Self(0x000B);
    /// Attribute message (`0x000C`).
    pub const ATTRIBUTE: Self = Self(0x000C);
    /// Object Comment message (`0x000D`).
    pub const OBJECT_COMMENT: Self = Self(0x000D);
    /// Object Modification Time (Old) message (`0x000E`).
    pub const OBJECT_MODIFICATION_TIME_OLD: Self = Self(0x000E);
    /// Shared Message Table message (`0x000F`).
    pub const SHARED_MESSAGE_TABLE: Self = Self(0x000F);
    /// Object Header Continuation message (`0x0010`).
    pub const OBJECT_HEADER_CONTINUATION: Self = Self(0x0010);
    /// Symbol Table message (`0x0011`).
    pub const SYMBOL_TABLE: Self = Self(0x0011);
    /// Object Modification Time message (`0x0012`).
    pub const OBJECT_MODIFICATION_TIME: Self = Self(0x0012);
    /// B-tree 'K' Values message (`0x0013`).
    pub const BTREE_K_VALUES: Self = Self(0x0013);
    /// Driver Info message (`0x0014`).
    pub const DRIVER_INFO: Self = Self(0x0014);
    /// Attribute Info message (`0x0015`).
    pub const ATTRIBUTE_INFO: Self = Self(0x0015);
    /// Object Reference Count message (`0x0016`).
    pub const OBJECT_REFERENCE_COUNT: Self = Self(0x0016);
    /// File Space Info message (`0x0017`).
    pub const FILE_SPACE_INFO: Self = Self(0x0017);
    /// Metadata Cache Image message (`0x0018`).
    pub const METADATA_CACHE_IMAGE: Self = Self(0x0018);

    /// An unassigned message type (`0x00FF`) above [`Self::METADATA_CACHE_IMAGE`].
    pub const UNKNOWN: Self = Self(0x00FF);
}

/// The flags byte of a header message record, one bit per flag.
///
/// Bit assignments are defined in "Version 1 Data Object Header Prefix" of the [format
/// specification, version 4.0][spec]. Version 2 headers use the same flags byte.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MessageFlags(pub u8);

impl MessageFlags {
    /// Empty flags byte with all bits clear.
    pub const NONE: Self = Self(0x00);
    /// Message data is constant (bit 0).
    pub const CONSTANT: Self = Self(0x01);
    /// Message is shared and stored outside this header (bit 1).
    pub const SHARED: Self = Self(0x02);
    /// Message must not be shared (bit 2).
    pub const FORBID_SHARING: Self = Self(0x04);
    /// A writer must fail to open the object if the message type is unknown (bit 3).
    pub const FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE: Self = Self(0x08);
    /// A writer must set bit 5 on modification if the message type is unknown (bit 4).
    pub const MARK_IF_UNKNOWN: Self = Self(0x10);
    /// Object was modified by software that did not recognize this message (bit 5).
    pub const WAS_UNKNOWN: Self = Self(0x20);
    /// Message is shareable (bit 6).
    pub const SHAREABLE: Self = Self(0x40);
    /// A reader or writer must fail to open the object if the message type is unknown (bit 7).
    pub const FAIL_IF_UNKNOWN_ALWAYS: Self = Self(0x80);
}

impl core::ops::BitOr for MessageFlags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

// "The Object Reference Count Message" of the format specification, version 4.0, defines a
// version byte of 0 followed by an unsigned 32-bit reference count.
const REFERENCE_COUNT_VERSION: u8 = 0;
const REFERENCE_COUNT_PREFIX_LEN: usize = 1;
const REFERENCE_COUNT_LEN: usize = 5;

// Section `subsubsec_fmt4_dataobject_hdr_msg_mod`, version 4.0, defines version 1 with three
// reserved bytes and a 32-bit little-endian Unix timestamp.
const MODIFICATION_TIME_VERSION: u8 = 1;

// Section `subsubsec_fmt4_dataobject_hdr_msg_omodified`, version 4.0, defines 14 ASCII UTC
// calendar digits followed by two reserved bytes.
const MODIFICATION_TIME_OLD_DIGITS_LEN: usize = 14;
const MODIFICATION_TIME_OLD_LEN: usize = 16;
