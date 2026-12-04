//! The shared object header message structures: the Shared Message Table message, the master
//! table of indexes, and the records of an index.
//!
//! A file created with `H5Pset_shared_mesg_nindexes` and `H5Pset_shared_mesg_index` stores one
//! copy of each message it shares, in the fractal heap of the index that covers the message type.
//! An object that uses the message holds an 8-byte heap ID in place of its body, which
//! [`SharedMessageRef`](crate::shared_message::SharedMessageRef) decodes
//! into a [`SharedLocation::SohmHeap`]. Three structures lead from the superblock to the heap:
//!
//! - the Shared Message Table message (type 0x000F) in the superblock extension, with the address
//!   of the master table and its number of indexes ([`SharedMessageTableMessage`])
//! - the master table, signature `SMTB`, with one [`SohmIndexHeader`] per index, which holds the
//!   message types of the index, the address of its fractal heap, and the address of its records
//!   ([`SohmTable`])
//! - the index, a list (signature `SMLI`) or a version 2 B-tree of type 7, with one [`SohmRecord`]
//!   per shared message
//!
//! A reader finds a message through the first two, since the heap ID in a reference locates the
//! message in the heap. A writer searches the records of the index for an equal message to share.
//!
//! [`SharedLocation::SohmHeap`]: crate::shared_message::SharedLocation::SohmHeap

use alloc::vec::Vec;

use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::bytes;
use crate::checksum;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::metadata_source::MetadataSource;
use crate::shared_message::FHEAP_ID_LEN;
use crate::width::OffsetWidth;

/// The signature of the master table, `H5SM_TABLE_MAGIC`.
const TABLE_SIGNATURE: &[u8; 4] = b"SMTB";

/// The signature of a list index, `H5SM_LIST_MAGIC`.
const LIST_SIGNATURE: &[u8; 4] = b"SMLI";

/// The one version of the Shared Message Table message, of an index header, and of a list index,
/// `HDF5_SHAREDHEADER_VERSION` and `H5SM_LIST_VERSION`.
const SOHM_VERSION: u8 = 0;

/// The most indexes a file declares, `H5O_SHMESG_MAX_NINDEXES`.
///
/// A parser sizes the read of the master table from the number of indexes, and rejects a number
/// above this.
const MAX_INDEXES: u8 = 8;

/// The size in bytes of the parts of a master table outside its index headers: the signature and
/// the checksum.
const TABLE_FIXED_LEN: usize = 4 + 4;

/// The size in bytes of the fields of an index header outside its two addresses: the version (1),
/// the index type (1), the message type flags (2), the minimum message size (4), the list cutoff
/// (2), the B-tree cutoff (2), and the number of messages (2).
const INDEX_HEADER_FIXED_LEN: usize = 14;

/// The size in bytes of the parts of a list index outside its records: the signature and the
/// checksum after the records in use.
const LIST_FIXED_LEN: usize = 4 + 4;

/// The size in bytes of the fields every record begins with: the location (1) and the hash (4).
const RECORD_PREFIX_LEN: usize = 5;

/// The size in bytes of the fields of a record of a message in the heap after the location and
/// the hash: the reference count (4) and the heap ID (8).
const HEAP_LOCATION_LEN: usize = 4 + FHEAP_ID_LEN;

/// The location byte of a record of a message in the heap, `H5SM_IN_HEAP`.
const LOCATION_HEAP: u8 = 0;

/// The location byte of a record of a message in an object header, `H5SM_IN_OH`.
const LOCATION_OBJECT_HEADER: u8 = 1;

/// The Shared Message Table message (type 0x000F), which the superblock extension of a file that
/// shares messages holds.
///
/// The message is defined in "The Shared Message Table Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_shared
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedMessageTableMessage {
    /// The address of the master table.
    pub table_address: StoredAddress,
    /// The number of indexes in the master table. The master table does not store the count, so
    /// its parser takes it from the message.
    pub index_count: u8,
}

impl SharedMessageTableMessage {
    /// Returns the encoded size of a Shared Message Table message body in bytes.
    ///
    /// The body consists of the version byte, the master table address of `offset_width` bytes,
    /// and the index-count byte.
    pub const fn encoded_len(offset_width: OffsetWidth) -> usize {
        1 + offset_width.get() as usize + 1
    }

    /// Parses the body of a Shared Message Table message.
    ///
    /// `offset_size` is the superblock's "Size of Offsets" byte.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSohmTableVersion`] if the version is not 0,
    /// [`FormatError::UnexpectedEof`] if the body ends before the number of indexes,
    /// [`FormatError::InvalidOffsetSize`] if `offset_size` is not 2, 4, or 8, and
    /// [`FormatError::InvalidSohmIndexCount`] if the number of indexes is 0 or above 8.
    pub fn parse(data: &[u8], offset_size: u8) -> Result<Self, FormatError> {
        Self::parse_with_offset_width(data, OffsetWidth::try_from(offset_size)?)
    }

    /// Parses the body of a Shared Message Table message using a validated address width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSohmTableVersion`] if the version is not 0,
    /// [`FormatError::UnexpectedEof`] if the body ends before the number of indexes, and
    /// [`FormatError::InvalidSohmIndexCount`] if the number of indexes is 0 or above 8.
    pub fn parse_with_offset_width(
        data: &[u8],
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        Ok(Self::decode_prefix(data, offset_width)?.into_value())
    }
}

impl DecodePrefix<'_> for SharedMessageTableMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a Shared Message Table message body at the start of `input`.
    ///
    /// Reads the version byte, master table address, and index count, returning the message with a
    /// consumed count of [`Self::encoded_len`] and ignoring trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than a complete message body,
    /// [`FormatError::InvalidSohmTableVersion`] if the version is not 0, or
    /// [`FormatError::InvalidSohmIndexCount`] if the index count is 0 or above 8.
    fn decode_prefix(input: &[u8], offset_width: OffsetWidth) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = bytes::ByteCursor::new(input);
        let version = cursor.u8()?;
        if version != SOHM_VERSION {
            return Err(FormatError::InvalidSohmTableVersion(version));
        }
        let table_address = cursor.address(offset_width)?;
        let index_count = cursor.u8()?;
        if index_count == 0 || index_count > MAX_INDEXES {
            return Err(FormatError::InvalidSohmIndexCount(index_count));
        }
        Ok(Parsed::from_cursor(
            Self {
                table_address,
                index_count,
            },
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for SharedMessageTableMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a Shared Message Table message body that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`] if
    /// bytes follow the message body in `frame`.
    fn decode_frame(frame: &[u8], offset_width: OffsetWidth) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, offset_width)?)
    }
}

impl Sealed for SharedMessageTableMessage {}

/// The way an index stores its records.
///
/// An index with more records than its [`list_max`](SohmIndexHeader::list_max) is a B-tree, and
/// an index with fewer than its [`btree_min`](SohmIndexHeader::btree_min) a list. `H5SM_init` in
/// `H5SM.c` (HDF5 2.2.0) starts an index as a list where its `list_max` is above 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SohmIndexKind {
    /// An unsorted list, signature `SMLI`.
    List,
    /// A version 2 B-tree of type 7.
    BTree,
}

/// The header of one index of the master table.
///
/// The index header is defined in "Shared Object Header Message Table" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_sohm
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SohmIndexHeader {
    /// The message types of the index, with the bit of each message type ID set, as in the
    /// `H5O_SHMESG_*_FLAG` macros of `H5Opublic.h` (HDF5 2.2.0): bit 1 for the dataspace, 3 for
    /// the datatype, 5 for the fill value, 11 for the filter pipeline, and 12 for the attribute.
    /// The specification assigns bits 0 to 4 to the five types, and a file the C library writes
    /// has the bits of the macros.
    pub message_type_flags: u16,
    /// The size in bytes below which a message is not shared.
    pub min_message_size: u32,
    /// The number of records above which the index is a B-tree.
    pub list_max: u16,
    /// The number of records below which the index is a list.
    pub btree_min: u16,
    /// The number of records in the index.
    pub message_count: u16,
    /// Whether [`index_address`](Self::index_address) is a list or a B-tree.
    pub kind: SohmIndexKind,
    /// The address of the list or the B-tree, or `None` while the index is empty.
    pub index_address: Option<StoredAddress>,
    /// The address of the fractal heap with the messages of the index, or `None` while the index
    /// is empty.
    pub heap_address: Option<StoredAddress>,
}

impl SohmIndexHeader {
    /// Returns `true` if the index covers `message_type`.
    ///
    /// The flags hold a bit for each message type ID below 16, so the index covers no type of 16
    /// or above.
    pub fn covers(&self, message_type: MessageType) -> bool {
        match u32::from(message_type.to_u16()) {
            bit if bit < 16 => self.message_type_flags & (1u16 << bit) != 0,
            _ => false,
        }
    }
}

/// The master table of the shared message indexes of a file, signature `SMTB`.
///
/// [`parse`](Self::parse) reads the fields in the order of `H5SM__cache_table_deserialize` in
/// `H5SMcache.c` (HDF5 2.2.0). The table is defined in "Shared Object Header Message Table" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_sohm
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SohmTable {
    /// The indexes, in the order the table stores them.
    pub indexes: Vec<SohmIndexHeader>,
}

impl SohmTable {
    /// Parses the master table at the start of `image`.
    ///
    /// `index_count` is the [`index_count`](SharedMessageTableMessage::index_count) of the Shared
    /// Message Table message. `offset_size` is the superblock's "Size of Offsets" byte. With the
    /// `checksum` feature, `parse` also verifies the table's checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSohmIndexCount`] if `index_count` is 0 or above 8,
    /// [`FormatError::UnexpectedEof`] if `image` is shorter than the table,
    /// [`FormatError::InvalidSohmTableSignature`] if the table does not begin with `SMTB`,
    /// [`FormatError::InvalidSohmTableVersion`] if the version of an index is not 0,
    /// [`FormatError::InvalidSohmIndexKind`] if its index type is not 0 or 1,
    /// [`FormatError::InvalidOffsetSize`] if `offset_size` is not 2, 4, or 8, and, with the
    /// `checksum` feature, [`FormatError::ChecksumMismatch`] if the stored checksum differs from
    /// the computed one.
    pub fn parse(image: &[u8], index_count: u8, offset_size: u8) -> Result<Self, FormatError> {
        Self::parse_with_offset_width(image, index_count, OffsetWidth::try_from(offset_size)?)
    }

    /// Parses the master table using a validated address width.
    ///
    /// # Errors
    ///
    /// Returns the structural and checksum errors of [`Self::parse`].
    pub fn parse_with_offset_width(
        image: &[u8],
        index_count: u8,
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        let context = SohmTableContext::new(index_count, offset_width)?;
        Ok(Self::decode_prefix(image, context)?.into_value())
    }

    /// Parses the master table at the address `message` holds, in `file_data`.
    ///
    /// `file_data` holds the file from its base address on.
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the address exceeds `usize::MAX`.
    pub fn read(
        file_data: &[u8],
        message: &SharedMessageTableMessage,
        offset_size: u8,
    ) -> Result<Self, FormatError> {
        Self::read_with_offset_width(file_data, message, OffsetWidth::try_from(offset_size)?)
    }

    /// Parses the master table at `message` using a validated address width.
    ///
    /// # Errors
    ///
    /// Returns the errors [`Self::parse_with_offset_width`] returns, and
    /// [`FormatError::ValueTooLargeForPlatform`] if the address exceeds `usize::MAX`.
    pub fn read_with_offset_width(
        file_data: &[u8],
        message: &SharedMessageTableMessage,
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        let context = SohmTableContext::new(message.index_count, offset_width)?;
        let at = message.table_address.get().to_usize()?;
        let len = context.encoded_len();
        let end = at.checked_add(len).ok_or(FormatError::UnexpectedEof {
            expected: usize::MAX,
            available: file_data.len(),
        })?;
        let frame = file_data.get(at..end).ok_or(FormatError::UnexpectedEof {
            expected: end,
            available: file_data.len(),
        })?;
        Self::decode_frame(frame, context)
    }

    /// Parses the master table at the address `message` holds, in `source`.
    ///
    /// # Errors
    ///
    /// Returns the errors [`parse`](Self::parse) returns, and the error `source` returns if a read
    /// fails.
    pub fn read_from_source(
        source: &(impl MetadataSource + ?Sized),
        message: &SharedMessageTableMessage,
        offset_size: u8,
    ) -> Result<Self, FormatError> {
        Self::read_from_source_with_offset_width(
            source,
            message,
            OffsetWidth::try_from(offset_size)?,
        )
    }

    /// Parses the master table from `source` using a validated address width.
    ///
    /// # Errors
    ///
    /// Returns the errors [`Self::parse_with_offset_width`] returns, and the error `source`
    /// returns if a read fails.
    pub fn read_from_source_with_offset_width(
        source: &(impl MetadataSource + ?Sized),
        message: &SharedMessageTableMessage,
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        let context = SohmTableContext::new(message.index_count, offset_width)?;
        let image = source.read_metadata(message.table_address.get(), context.encoded_len())?;
        Self::decode_frame(&image, context)
    }

    /// Returns the index that covers `message_type`, or `None` if no index covers it.
    ///
    /// A message type is in one index at most, and the function returns the first index that
    /// covers it, as `H5SM__get_index` in `H5SM.c` (HDF5 2.2.0) does.
    pub fn index_for(&self, message_type: MessageType) -> Option<&SohmIndexHeader> {
        self.indexes.iter().find(|index| index.covers(message_type))
    }
}

impl DecodePrefix<'_> for SohmTable {
    type Context = SohmTableContext;
    type Error = FormatError;

    /// Decodes a master table at the start of `input`.
    ///
    /// Reads the `SMTB` signature, `context.index_count()` index headers, and the trailing
    /// checksum, returning the table with a consumed count of [`SohmTableContext::encoded_len`]
    /// and ignoring trailing bytes. With the `checksum` feature, verifies the checksum before
    /// decoding the index headers.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the table,
    /// [`FormatError::InvalidSohmTableSignature`] if the bytes do not start with `SMTB`,
    /// [`FormatError::ChecksumMismatch`] with the `checksum` feature if the stored checksum
    /// differs from the computed one, [`FormatError::InvalidSohmTableVersion`] if the version of
    /// an index is not 0, or [`FormatError::InvalidSohmIndexKind`] if an index type is not 0 or 1.
    fn decode_prefix(input: &[u8], context: SohmTableContext) -> Result<Parsed<Self>, FormatError> {
        let expected = context.encoded_len();
        let frame = input.get(..expected).ok_or(FormatError::UnexpectedEof {
            expected,
            available: input.len(),
        })?;
        let mut cursor = bytes::ByteCursor::new(frame);
        let signature = cursor.array::<{ TABLE_SIGNATURE.len() }>()?;
        if &signature != TABLE_SIGNATURE {
            return Err(FormatError::InvalidSohmTableSignature);
        }
        checksum::verify_trailing(frame)?;

        let offset_width = context.offset_width();
        let index_count = usize::from(context.index_count());
        let mut indexes = Vec::with_capacity(index_count);
        for _ in 0..index_count {
            let version = cursor.u8()?;
            if version != SOHM_VERSION {
                return Err(FormatError::InvalidSohmTableVersion(version));
            }
            let kind = match cursor.u8()? {
                0 => SohmIndexKind::List,
                1 => SohmIndexKind::BTree,
                other => return Err(FormatError::InvalidSohmIndexKind(other)),
            };
            let message_type_flags = cursor.u16()?;
            let min_message_size = cursor.u32()?;
            let list_max = cursor.u16()?;
            let btree_min = cursor.u16()?;
            let message_count = cursor.u16()?;
            let index_address = match cursor.decoded_address(offset_width)? {
                DecodedStoredAddress::Defined(address) => Some(address),
                DecodedStoredAddress::Undefined => None,
            };
            let heap_address = match cursor.decoded_address(offset_width)? {
                DecodedStoredAddress::Defined(address) => Some(address),
                DecodedStoredAddress::Undefined => None,
            };
            indexes.push(SohmIndexHeader {
                message_type_flags,
                min_message_size,
                list_max,
                btree_min,
                message_count,
                kind,
                index_address,
                heap_address,
            });
        }
        Ok(Parsed::from_prefix(Self { indexes }, frame))
    }
}

impl DecodeFrame<'_> for SohmTable {
    type Context = SohmTableContext;
    type Error = FormatError;

    /// Decodes a master table that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`] if
    /// bytes follow the table in `frame`.
    fn decode_frame(frame: &[u8], context: SohmTableContext) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, context)?)
    }
}

impl Sealed for SohmTable {}

/// The validated index count and address width required to decode a [`SohmTable`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SohmTableContext {
    index_count: u8,
    offset_width: OffsetWidth,
}

impl SohmTableContext {
    /// Creates a decoding context from `index_count` and `offset_width`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSohmIndexCount`] if `index_count` is 0 or above 8.
    pub fn new(index_count: u8, offset_width: OffsetWidth) -> Result<Self, FormatError> {
        if index_count == 0 || index_count > MAX_INDEXES {
            return Err(FormatError::InvalidSohmIndexCount(index_count));
        }
        Ok(Self {
            index_count,
            offset_width,
        })
    }

    /// Returns the number of indexes in the master table.
    pub const fn index_count(self) -> u8 {
        self.index_count
    }

    /// Returns the address width used to decode each index header.
    pub const fn offset_width(self) -> OffsetWidth {
        self.offset_width
    }

    /// Returns the encoded size of the master table in bytes, signature and checksum included.
    pub const fn encoded_len(self) -> usize {
        table_len(self.index_count, self.offset_width)
    }
}

/// Returns the size in bytes of a master table of `index_count` indexes.
const fn table_len(index_count: u8, offset_width: OffsetWidth) -> usize {
    TABLE_FIXED_LEN + index_count as usize * index_header_len(offset_width)
}

/// Returns the size in bytes of one index header.
const fn index_header_len(offset_width: OffsetWidth) -> usize {
    INDEX_HEADER_FIXED_LEN + 2 * offset_width.get() as usize
}

/// The location of a shared message, as a record of its index gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SohmLocation {
    /// The message is in the fractal heap of the index.
    Heap {
        /// The number of times the file uses the message. libhdf5 removes the message and its
        /// record when the count reaches 0.
        reference_count: u32,
        /// The heap ID of the message, as a shared message reference holds it.
        heap_id: [u8; FHEAP_ID_LEN],
    },
    /// The message is in the object header of the one object that uses it. libhdf5 moves
    /// the message to the heap when a second object uses it.
    ObjectHeader {
        /// The message type ID.
        message_type: u8,
        /// The creation index of the message in the object header, which tells it apart from
        /// another message of its type in the header.
        creation_index: u16,
        /// The address of the object header.
        address: StoredAddress,
    },
}

/// One record of a shared message index, a list or a B-tree.
///
/// The record is defined in "Shared Object Header Message Table" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_sohm
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SohmRecord {
    /// The hash of the encoded message, which the index sorts and searches by.
    pub hash: u32,
    /// The location of the message.
    pub location: SohmLocation,
}

impl SohmRecord {
    /// Returns the common record size for shared-message lists and B-trees in bytes.
    ///
    /// The size includes the location byte, hash, and the larger of the two location bodies.
    /// `H5SM_SOHM_ENTRY_SIZE` in `H5SMpkg.h` (HDF5 1.14.6) uses the same calculation. The size
    /// is 17 bytes at all supported address widths.
    pub const fn encoded_len(offset_width: OffsetWidth) -> usize {
        let object_header_location = 1 + 1 + 2 + offset_width.get() as usize;
        let location_len = if HEAP_LOCATION_LEN > object_header_location {
            HEAP_LOCATION_LEN
        } else {
            object_header_location
        };
        RECORD_PREFIX_LEN + location_len
    }

    /// Parses the record at the start of `data`.
    ///
    /// `offset_size` is the superblock's "Size of Offsets" byte. See
    /// [`Self::parse_with_offset_width`] for the record framing.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidOffsetSize`] if `offset_size` is not 2, 4, or 8. Propagates
    /// the record errors of [`Self::parse_with_offset_width`].
    pub fn parse(data: &[u8], offset_size: u8) -> Result<Self, FormatError> {
        Self::parse_with_offset_width(data, OffsetWidth::try_from(offset_size)?)
    }

    /// Parses a shared-message index record using a validated address width.
    ///
    /// Acquires [`Self::encoded_len`] bytes before reading the location byte. Ignores any padding
    /// after an object-header address and any bytes after the record.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `data` is shorter than a complete record, or
    /// [`FormatError::InvalidSohmRecordLocation`] if a complete record has a location byte other
    /// than 0 or 1.
    pub fn parse_with_offset_width(
        data: &[u8],
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        Ok(Self::decode_prefix(data, offset_width)?.into_value())
    }
}

impl DecodePrefix<'_> for SohmRecord {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a shared-message index record at the start of `input`.
    ///
    /// Reads a complete fixed-size slot of [`Self::encoded_len`] bytes before inspecting the
    /// location byte, returning the record with that consumed count and ignoring any padding after
    /// an object-header address and any bytes after the slot.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than a complete record, or
    /// [`FormatError::InvalidSohmRecordLocation`] if the location byte is not 0 or 1.
    fn decode_prefix(input: &[u8], offset_width: OffsetWidth) -> Result<Parsed<Self>, FormatError> {
        let slot_len = Self::encoded_len(offset_width);
        let slot = input.get(..slot_len).ok_or(FormatError::UnexpectedEof {
            expected: slot_len,
            available: input.len(),
        })?;
        let mut cursor = bytes::ByteCursor::new(slot);
        let location_tag = cursor.u8()?;
        let hash = cursor.u32()?;
        let location = match location_tag {
            LOCATION_HEAP => {
                let reference_count = cursor.u32()?;
                let heap_id = cursor.array::<FHEAP_ID_LEN>()?;
                SohmLocation::Heap {
                    reference_count,
                    heap_id,
                }
            }
            LOCATION_OBJECT_HEADER => {
                let _reserved = cursor.u8()?;
                let message_type = cursor.u8()?;
                let creation_index = cursor.u16()?;
                let address = cursor.address(offset_width)?;
                SohmLocation::ObjectHeader {
                    message_type,
                    creation_index,
                    address,
                }
            }
            other => return Err(FormatError::InvalidSohmRecordLocation(other)),
        };
        Ok(Parsed::from_prefix(Self { hash, location }, slot))
    }
}

impl DecodeFrame<'_> for SohmRecord {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a shared-message index record that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`] if
    /// bytes follow the fixed-size record slot in `frame`.
    fn decode_frame(frame: &[u8], offset_width: OffsetWidth) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, offset_width)?)
    }
}

impl Sealed for SohmRecord {}

/// A shared-message list index, signature `SMLI`.
///
/// A file allocates a list for [`list_max`](SohmIndexHeader::list_max) records, and the checksum
/// follows the records in use. The list is defined in "Shared Object Header Message Table" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_sohm
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SohmList {
    /// The records in use, in the order the list stores them.
    pub records: Vec<SohmRecord>,
}

impl DecodePrefix<'_> for SohmList {
    type Context = SohmListContext;
    type Error = FormatError;

    /// Decodes a shared-message list index at the start of `input`.
    ///
    /// Reads the `SMLI` signature, `context.message_count()` fixed-size records, and the trailing
    /// checksum, returning the list with a consumed count of [`SohmListContext::encoded_len`] and
    /// ignoring any unused capacity or trailing bytes. With the `checksum` feature, verifies the
    /// checksum before decoding the records.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the list,
    /// [`FormatError::InvalidSohmListSignature`] if the bytes do not start with `SMLI`,
    /// [`FormatError::ChecksumMismatch`] with the `checksum` feature if the stored checksum
    /// differs from the computed one, or [`FormatError::InvalidSohmRecordLocation`] if a record
    /// has a location byte other than 0 or 1.
    fn decode_prefix(input: &[u8], context: SohmListContext) -> Result<Parsed<Self>, FormatError> {
        let expected = context.encoded_len();
        let frame = input.get(..expected).ok_or(FormatError::UnexpectedEof {
            expected,
            available: input.len(),
        })?;
        let mut cursor = bytes::ByteCursor::new(frame);
        let signature = cursor.array::<{ LIST_SIGNATURE.len() }>()?;
        if &signature != LIST_SIGNATURE {
            return Err(FormatError::InvalidSohmListSignature);
        }
        checksum::verify_trailing(frame)?;

        let offset_width = context.offset_width();
        let stride = SohmRecord::encoded_len(offset_width);
        let message_count = usize::from(context.message_count());
        let mut records = Vec::with_capacity(message_count);
        for _ in 0..message_count {
            let record_bytes = cursor.take(stride)?;
            records.push(SohmRecord::decode_frame(record_bytes, offset_width)?);
        }
        Ok(Parsed::from_prefix(Self { records }, frame))
    }
}

impl DecodeFrame<'_> for SohmList {
    type Context = SohmListContext;
    type Error = FormatError;

    /// Decodes a shared-message list index that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`] if
    /// bytes follow the list's trailing checksum in `frame`.
    fn decode_frame(frame: &[u8], context: SohmListContext) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, context)?)
    }
}

impl Sealed for SohmList {}

/// The record count and address width required to decode a [`SohmList`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SohmListContext {
    message_count: u16,
    offset_width: OffsetWidth,
}

impl SohmListContext {
    /// Creates a decoding context from `message_count` and `offset_width`.
    pub const fn new(message_count: u16, offset_width: OffsetWidth) -> Self {
        Self {
            message_count,
            offset_width,
        }
    }

    /// Returns the number of records in use in the list.
    pub const fn message_count(self) -> u16 {
        self.message_count
    }

    /// Returns the address width used to decode each record.
    pub const fn offset_width(self) -> OffsetWidth {
        self.offset_width
    }

    /// Returns the encoded size of the list in bytes, signature and checksum included.
    pub const fn encoded_len(self) -> usize {
        sohm_list_len(self.message_count, self.offset_width)
    }
}

/// Parses the list index at the start of `image`: the signature, `message_count` records, and the
/// checksum after them.
///
/// A file allocates a list for [`list_max`](SohmIndexHeader::list_max) records, and the checksum
/// follows the records in use, so the function finds the end of the list from `message_count`.
/// `offset_size` is the superblock's "Size of Offsets" byte. With the `checksum` feature, the
/// function also verifies the list's checksum. The list is defined in "Shared Object Header
/// Message Table" of the [format specification, version 4.0][spec].
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if `image` is shorter than the list,
/// [`FormatError::InvalidSohmListSignature`] if the list does not begin with `SMLI`, the errors
/// [`SohmRecord::parse`] returns for a record, and, with the `checksum` feature,
/// [`FormatError::ChecksumMismatch`] if the stored checksum differs from the computed one.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_sohm
#[cfg(test)]
pub(crate) fn parse_sohm_list(
    image: &[u8],
    message_count: u16,
    offset_size: u8,
) -> Result<Vec<SohmRecord>, FormatError> {
    parse_sohm_list_with_offset_width(image, message_count, OffsetWidth::try_from(offset_size)?)
}

/// Parses a shared-message list index using a validated address width.
///
/// Acquires the signature, `message_count` fixed-size records, and the checksum. When checksum
/// verification is enabled, checks the checksum before decoding any record.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if `image` is shorter than the list, or
/// [`FormatError::InvalidSohmListSignature`] if the list does not begin with `SMLI`. With the
/// `checksum` feature, returns [`FormatError::ChecksumMismatch`] if the stored checksum differs
/// from the computed one. Propagates the record errors of [`SohmRecord::parse_with_offset_width`].
pub fn parse_sohm_list_with_offset_width(
    image: &[u8],
    message_count: u16,
    offset_width: OffsetWidth,
) -> Result<Vec<SohmRecord>, FormatError> {
    let context = SohmListContext::new(message_count, offset_width);
    Ok(SohmList::decode_prefix(image, context)?
        .into_value()
        .records)
}

/// Returns the size in bytes of a list index of `message_count` records using a validated address
/// width, its signature and checksum included.
pub const fn sohm_list_len(message_count: u16, offset_width: OffsetWidth) -> usize {
    LIST_FIXED_LEN + message_count as usize * SohmRecord::encoded_len(offset_width)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    #[cfg(feature = "checksum")]
    use test_util::checksum::CHECKSUM;
    use test_util::image::Image;
    use test_util::sohm;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::StoredAddressExt;

    /// Returns a master table with one header per index of `indexes`, checksum included.
    fn table_image(indexes: &[SohmIndexHeader]) -> Vec<u8> {
        let indexes: Vec<_> = indexes
            .iter()
            .map(|index| sohm::Index {
                kind: match index.kind {
                    SohmIndexKind::List => sohm::Kind::LIST,
                    SohmIndexKind::BTree => sohm::Kind::BTREE,
                },
                message_type_flags: index.message_type_flags,
                min_message_size: index.min_message_size,
                list_max: index.list_max,
                btree_min: index.btree_min,
                message_count: index.message_count,
                index_address: index.index_address.map(StoredAddress::get),
                heap_address: index.heap_address.map(StoredAddress::get),
            })
            .collect();
        sohm::table(&indexes, Widths::EIGHT)
    }

    /// Recomputes the checksum of an image a test has changed, so the parse reaches the field the
    /// test changed.
    fn reseal(image: &mut [u8]) {
        test_util::checksum::restamp(image, 0, image.len());
    }

    fn sample_index() -> SohmIndexHeader {
        SohmIndexHeader {
            // Dataspace (bit 1), datatype (bit 3), attribute (bit 12).
            message_type_flags: (1 << 1) | (1 << 3) | (1 << 12),
            min_message_size: 250,
            list_max: 50,
            btree_min: 40,
            message_count: 2,
            kind: SohmIndexKind::List,
            index_address: Some(StoredAddress::new(0x1234)),
            heap_address: Some(StoredAddress::new(0x5678)),
        }
    }

    /// The count follows the address, and a parse of the count after the version returns the low
    /// byte of the address.
    #[test]
    fn the_table_message_reads_the_count_after_the_address() {
        let mut data = vec![0u8];
        data.extend_from_slice(&0x400u64.to_le_bytes());
        data.push(3);

        let message = SharedMessageTableMessage::parse(&data, 8).unwrap();
        assert_eq!(message.table_address, StoredAddress::new(0x400));
        assert_eq!(message.index_count, 3);
    }

    #[test]
    fn a_table_message_with_no_indexes_is_an_invalid_index_count() {
        let mut data = vec![0u8];
        data.extend_from_slice(&0x400u64.to_le_bytes());
        data.push(0);

        assert_eq!(
            SharedMessageTableMessage::parse(&data, 8).unwrap_err(),
            FormatError::InvalidSohmIndexCount(0)
        );
    }

    #[test]
    fn a_table_message_past_the_index_maximum_is_an_invalid_index_count() {
        let mut data = vec![0u8];
        data.extend_from_slice(&0x400u64.to_le_bytes());
        data.push(MAX_INDEXES + 1);

        assert_eq!(
            SharedMessageTableMessage::parse(&data, 8).unwrap_err(),
            FormatError::InvalidSohmIndexCount(MAX_INDEXES + 1)
        );
    }

    #[test]
    fn a_table_message_of_another_version_is_an_invalid_version() {
        let mut data = vec![1u8];
        data.extend_from_slice(&0x400u64.to_le_bytes());
        data.push(1);

        assert_eq!(
            SharedMessageTableMessage::parse(&data, 8).unwrap_err(),
            FormatError::InvalidSohmTableVersion(1)
        );
    }

    #[test]
    fn an_index_header_round_trips_through_its_image() {
        let index = sample_index();
        let table = SohmTable::parse(&table_image(core::slice::from_ref(&index)), 1, 8).unwrap();
        assert_eq!(table.indexes, vec![index]);
    }

    /// A reader that swaps the two bytes reads version 1 for a B-tree index and returns a version
    /// error.
    #[test]
    fn the_version_byte_precedes_the_index_type_byte() {
        let mut index = sample_index();
        index.kind = SohmIndexKind::BTree;
        let image = table_image(&[index]);

        assert_eq!(image[4], SOHM_VERSION);
        assert_eq!(image[5], 1);
        assert_eq!(
            SohmTable::parse(&image, 1, 8).unwrap().indexes[0].kind,
            SohmIndexKind::BTree
        );
    }

    #[test]
    fn an_undefined_index_or_heap_address_reads_as_none() {
        let mut index = sample_index();
        index.index_address = None;
        index.heap_address = None;
        let table = SohmTable::parse(&table_image(&[index]), 1, 8).unwrap();
        assert_eq!(table.indexes[0].index_address, None);
        assert_eq!(table.indexes[0].heap_address, None);
    }

    #[test]
    fn a_table_with_a_bad_signature_is_an_invalid_signature() {
        let mut image = table_image(&[sample_index()]);
        image[0] = b'X';
        assert_eq!(
            SohmTable::parse(&image, 1, 8).unwrap_err(),
            FormatError::InvalidSohmTableSignature
        );
    }

    #[cfg(feature = "checksum")]
    #[test]
    fn a_table_whose_checksum_disagrees_is_a_checksum_mismatch() {
        let mut image = table_image(&[sample_index()]);
        // Flip a bit in the list maximum, which no other field repeats.
        image[12] ^= 0x01;
        let (body, stored) = image.split_last_chunk::<CHECKSUM>().unwrap();
        assert_eq!(
            SohmTable::parse(&image, 1, 8).unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: u32::from_le_bytes(*stored),
                computed: test_util::checksum::lookup3(body),
            }
        );
    }

    #[test]
    fn an_index_kind_the_format_does_not_define_is_an_invalid_index_kind() {
        let mut image = table_image(&[sample_index()]);
        image[5] = 2;
        reseal(&mut image);
        assert_eq!(
            SohmTable::parse(&image, 1, 8).unwrap_err(),
            FormatError::InvalidSohmIndexKind(2)
        );
    }

    #[test]
    fn a_table_shorter_than_its_index_count_is_an_unexpected_eof() {
        let image = table_image(&[sample_index()]);
        assert_eq!(
            SohmTable::parse(&image, 2, 8).unwrap_err(),
            FormatError::UnexpectedEof {
                expected: 68,
                available: 38
            }
        );
    }

    #[test]
    fn an_index_covers_exactly_the_types_whose_flag_bits_are_set() {
        let index = sample_index();
        assert!(index.covers(MessageType::DATASPACE));
        assert!(index.covers(MessageType::DATATYPE));
        assert!(index.covers(MessageType::ATTRIBUTE));
        assert!(!index.covers(MessageType::FILL_VALUE));
        assert!(!index.covers(MessageType::FILTER_PIPELINE));
        // Past the flag word entirely, so not representable and not covered.
        assert!(!index.covers(MessageType::ATTRIBUTE_INFO));
    }

    #[test]
    fn the_table_picks_the_index_covering_a_type() {
        let mut datatypes = sample_index();
        datatypes.message_type_flags = 1 << 3;
        let mut attributes = sample_index();
        attributes.message_type_flags = 1 << 12;
        attributes.heap_address = Some(StoredAddress::new(0x9999));
        let table = SohmTable {
            indexes: vec![datatypes, attributes],
        };

        assert_eq!(
            table
                .index_for(MessageType::ATTRIBUTE)
                .unwrap()
                .heap_address,
            Some(StoredAddress::new(0x9999))
        );
        assert_eq!(
            table.index_for(MessageType::DATATYPE).unwrap().heap_address,
            Some(StoredAddress::new(0x5678))
        );
        assert!(table.index_for(MessageType::FILL_VALUE).is_none());
    }

    /// A list walk that sized each record by its own shape would read every record after the first
    /// object-header record at the wrong offset, in a file with 2- or 4-byte addresses.
    #[test]
    fn both_record_shapes_share_one_stride() {
        let size = usize::from(sohm::RECORD_SIZE);
        assert_eq!(SohmRecord::encoded_len(OffsetWidth::Eight), size);
        assert_eq!(SohmRecord::encoded_len(OffsetWidth::Four), size);
        assert_eq!(SohmRecord::encoded_len(OffsetWidth::Two), size);
    }

    #[rstest]
    #[case::two(Widths { offset: 2, length: 8 })]
    #[case::four(Widths { offset: 4, length: 8 })]
    #[case::eight(Widths::EIGHT)]
    fn record_parser_requires_the_complete_stride_before_reading_the_location(
        #[case] widths: Widths,
    ) {
        let heap_record = sohm::heap_record(7, 3, [1; FHEAP_ID_LEN], widths);
        let message_type = u8::try_from(MessageType::ATTRIBUTE.to_u16()).unwrap();
        let object_header_record = sohm::object_header_record(8, message_type, 2, 64, widths);
        let mut invalid_location = heap_record.clone();
        invalid_location[0] = 9;
        let offset_size = u8::try_from(widths.offset).unwrap();
        let expected = usize::from(sohm::RECORD_SIZE);
        for record in [heap_record, object_header_record, invalid_location] {
            assert_eq!(record.len(), expected);
            for available in 0..record.len() {
                assert_eq!(
                    SohmRecord::parse(&record[..available], offset_size),
                    Err(FormatError::UnexpectedEof {
                        expected,
                        available
                    })
                );
            }
        }
    }

    #[test]
    fn a_heap_record_parses_to_its_reference_count_and_heap_id() {
        let id = [1, 2, 3, 4, 5, 6, 7, 8];
        let record =
            SohmRecord::parse(&sohm::heap_record(0xDEAD_BEEF, 3, id, Widths::EIGHT), 8).unwrap();
        assert_eq!(record.hash, 0xDEADBEEF);
        assert_eq!(
            record.location,
            SohmLocation::Heap {
                reference_count: 3,
                heap_id: id,
            }
        );
    }

    /// A reader that reads the reserved byte as the type ID reports type 0 (Nil) for every
    /// object-header record.
    #[test]
    fn an_object_header_record_skips_its_reserved_byte() {
        let mut data = vec![LOCATION_OBJECT_HEADER];
        data.extend_from_slice(&7u32.to_le_bytes());
        data.push(0); // reserved
        data.push(0x0C); // attribute
        data.extend_from_slice(&4u16.to_le_bytes());
        data.extend_from_slice(&0x2000u64.to_le_bytes());

        let record = SohmRecord::parse(&data, 8).unwrap();
        assert_eq!(record.hash, 7);
        assert_eq!(
            record.location,
            SohmLocation::ObjectHeader {
                message_type: 0x0C,
                creation_index: 4,
                address: StoredAddress::new(0x2000),
            }
        );
    }

    #[test]
    fn a_record_location_the_format_does_not_define_is_an_invalid_record_location() {
        let mut data = vec![9u8];
        data.extend_from_slice(&[0u8; 16]);
        assert_eq!(
            SohmRecord::parse(&data, 8).unwrap_err(),
            FormatError::InvalidSohmRecordLocation(9)
        );
    }

    #[test]
    fn a_list_index_reads_every_record_it_declares() {
        let first = sohm::heap_record(0xDEAD_BEEF, 1, [1, 0, 0, 0, 0, 0, 0, 0], Widths::EIGHT);
        let second = sohm::heap_record(0xDEAD_BEEF, 2, [2, 0, 0, 0, 0, 0, 0, 0], Widths::EIGHT);
        let image = sohm::list(&[first, second]);

        let records = parse_sohm_list(&image, 2, 8).unwrap();
        assert_eq!(sohm_list_len(2, OffsetWidth::Eight), image.len());
        assert_eq!(records.len(), 2);
        assert_eq!(
            records[1].location,
            SohmLocation::Heap {
                reference_count: 2,
                heap_id: [2, 0, 0, 0, 0, 0, 0, 0],
            }
        );
    }

    /// The block of a list has room for `list_max` records, and the checksum follows the records
    /// in use, so a checksum over the whole block fails for every list that is not full.
    #[test]
    fn a_list_checksum_covers_only_the_records_in_use() {
        let record = sohm::heap_record(0xDEAD_BEEF, 1, [1, 0, 0, 0, 0, 0, 0, 0], Widths::EIGHT);
        let mut image = sohm::list(&[record]);
        // The unused end of the block, zeroed.
        image.extend_from_slice(&vec![0u8; 4 * SohmRecord::encoded_len(OffsetWidth::Eight)]);

        assert_eq!(parse_sohm_list(&image, 1, 8).unwrap().len(), 1);
    }

    #[test]
    fn a_list_with_a_bad_signature_is_an_invalid_signature() {
        let mut image = sohm::list(&[sohm::heap_record(0xDEAD_BEEF, 1, [0; 8], Widths::EIGHT)]);
        image[0] = b'X';
        assert_eq!(
            parse_sohm_list(&image, 1, 8).unwrap_err(),
            FormatError::InvalidSohmListSignature
        );
    }

    #[cfg(feature = "checksum")]
    #[test]
    fn a_list_whose_checksum_disagrees_is_a_checksum_mismatch() {
        let mut image = sohm::list(&[sohm::heap_record(0xDEAD_BEEF, 1, [0; 8], Widths::EIGHT)]);
        image[6] ^= 0x01;
        let (body, stored) = image.split_last_chunk::<CHECKSUM>().unwrap();
        assert_eq!(
            parse_sohm_list(&image, 1, 8).unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: u32::from_le_bytes(*stored),
                computed: test_util::checksum::lookup3(body),
            }
        );
    }

    #[test]
    fn a_list_shorter_than_its_record_count_is_an_unexpected_eof() {
        let image = sohm::list(&[sohm::heap_record(0xDEAD_BEEF, 1, [0; 8], Widths::EIGHT)]);
        assert_eq!(
            parse_sohm_list(&image, 4, 8).unwrap_err(),
            FormatError::UnexpectedEof {
                expected: 76,
                available: 25
            }
        );
    }

    #[test]
    fn a_table_is_read_from_the_address_its_message_stores() {
        let table = sohm::table(
            &[sohm::Index {
                kind: sohm::Kind::LIST,
                message_type_flags: 1 << 3,
                min_message_size: 250,
                list_max: 50,
                btree_min: 40,
                message_count: 1,
                index_address: Some(0x100),
                heap_address: None,
            }],
            Widths::EIGHT,
        );
        let mut image = Image::new();
        image.place(0x40, &table);
        let file = image.build();
        let table_message = SharedMessageTableMessage {
            table_address: StoredAddress::new(0x40),
            index_count: 1,
        };
        let expected_table = SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << 3,
                min_message_size: 250,
                list_max: 50,
                btree_min: 40,
                message_count: 1,
                kind: SohmIndexKind::List,
                index_address: Some(StoredAddress::new(0x100)),
                heap_address: None,
            }],
        };

        assert_eq!(
            SohmTable::read(&file, &table_message, 8),
            Ok(expected_table.clone())
        );
        assert_eq!(
            SohmTable::read_from_source(file.as_slice(), &table_message, 8),
            Ok(expected_table)
        );
    }
}
