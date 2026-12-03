//! The version 0 Attribute Info message (type 0x0015).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::AttributeInfoField;

use crate::address::{DecodedStoredAddress, StoredAddress};
use crate::bytes;
use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// An object header's version 0 metadata for attribute storage and creation order.
///
/// "The Attribute Info Message" of the [format specification, version 4.0][spec] defines the
/// message. The parser reads the maximum creation index if the tracking bit is set and the
/// creation-order B-tree address if the indexing bit is set.
///
/// All stored addresses fit the width supplied at construction or parsing. The writer uses that
/// width to encode the body.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttributeInfoMessage {
    offset_width: OffsetWidth,
    flags: u8,
    max_creation_index: u16,
    fractal_heap_address: StoredAddress,
    btree_name_index_address: StoredAddress,
    btree_creation_order_address: StoredAddress,
}

impl AttributeInfoMessage {
    /// Constructs a message with addresses checked at `offset_width`.
    ///
    /// Pass a maximum creation index to enable tracking. Use [`AttributeCreationOrderIndex`]
    /// to specify whether the creation-order index field is present and whether its address is
    /// defined. Pass [`DecodedStoredAddress::Undefined`] for an unallocated heap or name B-tree.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if a defined address exceeds the selected width,
    /// or [`FormatError::DefinedAddressIsUndefined`] if it equals the width's undefined marker.
    ///
    /// # Examples
    ///
    /// Creates a message for dense attributes with a creation-order index.
    ///
    /// ```
    /// use hdf5_pure_core::__private::StoredAddressExt;
    /// use hdf5_pure_core::{DecodedStoredAddress, OffsetWidth, StoredAddress};
    /// use hdf5_pure_format::__private::{AttributeCreationOrderIndex, AttributeInfoMessage};
    ///
    /// let index = StoredAddress::new(0x3000);
    /// let info = AttributeInfoMessage::new(
    ///     OffsetWidth::Two,
    ///     Some(4),
    ///     DecodedStoredAddress::Defined(StoredAddress::new(0x1000)),
    ///     DecodedStoredAddress::Defined(StoredAddress::new(0x2000)),
    ///     AttributeCreationOrderIndex::Defined(index),
    /// )?;
    /// assert_eq!(info.creation_order_index().defined_address(), Some(index));
    /// # Ok::<(), hdf5_pure_format::FormatError>(())
    /// ```
    pub fn new(
        offset_width: OffsetWidth,
        max_creation_index: Option<u16>,
        fractal_heap_address: DecodedStoredAddress,
        btree_name_index_address: DecodedStoredAddress,
        creation_order_index: AttributeCreationOrderIndex,
    ) -> Result<Self, FormatError> {
        Ok(Self::from_stored(
            offset_width,
            max_creation_index,
            fractal_heap_address.to_stored(offset_width)?,
            btree_name_index_address.to_stored(offset_width)?,
            creation_order_index.to_stored(offset_width)?,
        ))
    }

    /// Constructs a message for attributes stored in the object header.
    ///
    /// Uses undefined heap and name-index addresses. When `indexed` is `true`, includes
    /// a creation-order index with an undefined address. Pass a maximum creation index to
    /// include the tracking field.
    pub fn compact(
        offset_width: OffsetWidth,
        max_creation_index: Option<u16>,
        indexed: bool,
    ) -> Self {
        let undefined = StoredAddress::undefined(offset_width);
        Self::from_stored(
            offset_width,
            max_creation_index,
            undefined,
            undefined,
            indexed.then_some(undefined),
        )
    }

    /// Parses a version 0 Attribute Info body at the file's address width.
    ///
    /// Ignores bytes after the last field, including version 1 object header padding.
    /// "Version 1 Data Object Header Prefix" of the [format specification, version 4.0][spec]
    /// defines that padding.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidAttributeInfoVersion`] for versions other than 0,
    /// [`FormatError::InvalidAttributeInfoFlags`] if a reserved flag bit is set, or
    /// [`FormatError::IncompleteAttributeInfo`] if `data` is shorter than the required fields.
    /// The truncation error reports the required length and the first incomplete field.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
    pub fn parse_with_offset_width(
        data: &[u8],
        offset_width: OffsetWidth,
    ) -> Result<AttributeInfoMessage, FormatError> {
        Self::decode_prefix(data, offset_width).map(Parsed::into_value)
    }

    /// Sets the next creation index, or disables tracking if `maximum` is `None`.
    pub fn set_max_creation_index(&mut self, maximum: Option<u16>) {
        self.flags =
            (self.flags & !TRACK_CREATION_ORDER) | maximum.map_or(0, |_| TRACK_CREATION_ORDER);
        self.max_creation_index = maximum.unwrap_or_default();
    }

    /// Checks the address at the retained width before updating the creation-order index.
    ///
    /// Pass [`AttributeCreationOrderIndex::Absent`] to omit the index address field.
    ///
    /// # Errors
    ///
    /// Returns the address errors documented by [`Self::new`].
    pub fn set_creation_order_index(
        &mut self,
        index: AttributeCreationOrderIndex,
    ) -> Result<(), FormatError> {
        let address = index.to_stored(self.offset_width)?;
        self.flags =
            (self.flags & !INDEX_CREATION_ORDER) | address.map_or(0, |_| INDEX_CREATION_ORDER);
        self.btree_creation_order_address =
            address.unwrap_or_else(|| StoredAddress::undefined(self.offset_width));
        Ok(())
    }

    /// Returns the next creation index to assign if the object tracks creation order.
    pub fn max_creation_index(&self) -> Option<u16> {
        self.tracks_creation_order()
            .then_some(self.max_creation_index)
    }

    /// Returns the address of the dense attribute heap, or `None` if undefined.
    pub fn fractal_heap_address(&self) -> Option<StoredAddress> {
        (!self.fractal_heap_address.is_undefined(self.offset_width))
            .then_some(self.fractal_heap_address)
    }

    /// Returns the address of the name B-tree, or `None` if undefined.
    pub fn btree_name_index_address(&self) -> Option<StoredAddress> {
        (!self
            .btree_name_index_address
            .is_undefined(self.offset_width))
        .then_some(self.btree_name_index_address)
    }

    /// Returns whether the index field is present, including when its address is undefined.
    pub fn indexes_creation_order(&self) -> bool {
        self.flags & INDEX_CREATION_ORDER != 0
    }

    /// Returns the index field's presence and address.
    pub fn creation_order_index(&self) -> AttributeCreationOrderIndex {
        if !self.indexes_creation_order() {
            AttributeCreationOrderIndex::Absent
        } else if self
            .btree_creation_order_address
            .is_undefined(self.offset_width)
        {
            AttributeCreationOrderIndex::Undefined
        } else {
            AttributeCreationOrderIndex::Defined(self.btree_creation_order_address)
        }
    }

    /// Returns the length of the body in bytes without object header padding.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Writes the body at the start of `output` and returns its length in bytes.
    ///
    /// Writes exactly [`Self::encoded_size`] bytes and preserves the rest of the slice.
    ///
    /// # Errors
    ///
    /// Returns [`AttributeInfoOutputTooSmall`] before writing any bytes if the slice is shorter
    /// than the body.
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, AttributeInfoOutputTooSmall> {
        self.encode_into(output)
    }

    /// Returns the version 0 body without object header padding.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }

    /// Yields the prefix, optional maximum creation index, and stored addresses in two-byte pairs.
    ///
    /// Yields the low bytes first, in one, two, or four pairs per address at the file width.
    fn encoded_pairs(&self) -> impl Iterator<Item = [u8; 2]> {
        let pairs_per_address = usize::from(self.offset_width.get()) / 2;
        let addresses = [
            self.fractal_heap_address,
            self.btree_name_index_address,
            self.btree_creation_order_address,
        ];
        let addresses = addresses
            .into_iter()
            .take(self.address_count())
            .flat_map(move |address| {
                let [a, b, c, d, e, f, g, h] = address.get().to_le_bytes();
                [[a, b], [c, d], [e, f], [g, h]]
                    .into_iter()
                    .take(pairs_per_address)
            });
        core::iter::once([VERSION, self.flags])
            .chain(self.max_creation_index().map(u16::to_le_bytes))
            .chain(addresses)
    }

    fn address_count(&self) -> usize {
        REQUIRED_ADDRESS_COUNT + usize::from(self.indexes_creation_order())
    }

    /// Builds the message from addresses acquired or checked at `offset_width`.
    fn from_stored(
        offset_width: OffsetWidth,
        max_creation_index: Option<u16>,
        fractal_heap_address: StoredAddress,
        btree_name_index_address: StoredAddress,
        btree_creation_order_address: Option<StoredAddress>,
    ) -> Self {
        Self {
            offset_width,
            flags: max_creation_index.map_or(0, |_| TRACK_CREATION_ORDER)
                | btree_creation_order_address.map_or(0, |_| INDEX_CREATION_ORDER),
            max_creation_index: max_creation_index.unwrap_or_default(),
            fractal_heap_address,
            btree_name_index_address,
            btree_creation_order_address: btree_creation_order_address
                .unwrap_or_else(|| StoredAddress::undefined(offset_width)),
        }
    }

    fn tracks_creation_order(&self) -> bool {
        self.flags & TRACK_CREATION_ORDER != 0
    }
}

impl DecodePrefix<'_> for AttributeInfoMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a version 0 Attribute Info body at the start of `input`.
    ///
    /// Returns the decoded message with its unpadded byte length at `offset_width` and ignores
    /// trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::IncompleteAttributeInfo`] if `input` is shorter than the prefix or
    /// the fields selected by its flags, [`FormatError::InvalidAttributeInfoVersion`] for a
    /// version other than 0, or [`FormatError::InvalidAttributeInfoFlags`] if a reserved flag bit
    /// is set. The truncation error reports the required length and the first incomplete field.
    fn decode_prefix(input: &[u8], offset_width: OffsetWidth) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = ByteCursor::new(input);
        let [version, flags] = cursor.array::<PREFIX_SIZE>().map_err(incomplete_prefix)?;
        if version != VERSION {
            return Err(FormatError::InvalidAttributeInfoVersion(version));
        }
        if flags & !(TRACK_CREATION_ORDER | INDEX_CREATION_ORDER) != 0 {
            return Err(FormatError::InvalidAttributeInfoFlags(flags));
        }

        let tracked = flags & TRACK_CREATION_ORDER != 0;
        let indexed = flags & INDEX_CREATION_ORDER != 0;
        let address_start = address_start(flags);
        let address_size = usize::from(offset_width.get());
        let body_size = body_size(flags, offset_width);
        let incomplete = |error: bytes::UnexpectedEof| {
            incomplete_body(
                bytes::UnexpectedEof::new(body_size, error.available),
                address_start,
                address_size,
            )
        };
        let max_creation_index = tracked
            .then(|| cursor.u16())
            .transpose()
            .map_err(incomplete)?;
        let fractal_heap = cursor.address(offset_width).map_err(incomplete)?;
        let name_index = cursor.address(offset_width).map_err(incomplete)?;
        let creation_order_index = indexed
            .then(|| cursor.address(offset_width))
            .transpose()
            .map_err(incomplete)?;
        Ok(Parsed::from_cursor(
            Self::from_stored(
                offset_width,
                max_creation_index,
                fractal_heap,
                name_index,
                creation_order_index,
            ),
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for AttributeInfoMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a version 0 Attribute Info body that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the selected fields in `frame`.
    fn decode_frame(frame: &[u8], offset_width: OffsetWidth) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, offset_width)?)
    }
}

impl Encode for AttributeInfoMessage {
    type Error = AttributeInfoOutputTooSmall;

    fn encoded_len(&self) -> usize {
        body_size(self.flags, self.offset_width)
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let len = self.encoded_len();
        let available = output.len();
        let record = output.get_mut(..len).ok_or(AttributeInfoOutputTooSmall {
            required: len,
            available,
        })?;
        let (pairs, _) = record.as_chunks_mut::<2>();
        for (output, pair) in pairs.iter_mut().zip(self.encoded_pairs()) {
            *output = pair;
        }
        Ok(len)
    }
}

impl Sealed for AttributeInfoMessage {}

fn address_start(flags: u8) -> usize {
    PREFIX_SIZE + usize::from(flags & TRACK_CREATION_ORDER != 0) * MAXIMUM_INDEX_SIZE
}

fn body_size(flags: u8, offset_width: OffsetWidth) -> usize {
    let address_count = REQUIRED_ADDRESS_COUNT + usize::from(flags & INDEX_CREATION_ORDER != 0);
    address_start(flags) + address_count * usize::from(offset_width.get())
}

/// Reports the missing version or flags byte in a truncated prefix.
#[cold]
fn incomplete_prefix(error: bytes::UnexpectedEof) -> FormatError {
    let field = if error.available == 0 {
        AttributeInfoField::Version
    } else {
        AttributeInfoField::Flags
    };
    incomplete_field(error, field, error.available, PREFIX_FIELD_SIZE)
}

/// Locates the first incomplete payload field after a complete prefix.
#[cold]
fn incomplete_body(
    error: bytes::UnexpectedEof,
    address_start: usize,
    address_size: usize,
) -> FormatError {
    if error.available < address_start {
        return incomplete_field(
            error,
            AttributeInfoField::MaximumCreationIndex,
            PREFIX_SIZE,
            MAXIMUM_INDEX_SIZE,
        );
    }

    let address_index = (error.available - address_start) / address_size;
    let field = match address_index {
        0 => AttributeInfoField::FractalHeapAddress,
        1 => AttributeInfoField::NameIndexAddress,
        _ => AttributeInfoField::CreationOrderIndexAddress,
    };
    incomplete_field(
        error,
        field,
        address_start + address_index * address_size,
        address_size,
    )
}

fn incomplete_field(
    error: bytes::UnexpectedEof,
    field: AttributeInfoField,
    field_offset: usize,
    field_size: usize,
) -> FormatError {
    FormatError::IncompleteAttributeInfo {
        expected: error.expected,
        available: error.available,
        field,
        field_offset,
        field_size,
        field_available: error.available - field_offset,
    }
}

/// The presence and address of an attribute creation-order index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttributeCreationOrderIndex {
    /// The object has no creation-order index field.
    Absent,
    /// The object stores a defined address for the index B-tree.
    Defined(StoredAddress),
    /// The object stores the undefined address for the index B-tree.
    Undefined,
}

impl AttributeCreationOrderIndex {
    /// Returns the B-tree address when the index field is present and the address is defined.
    pub fn defined_address(self) -> Option<StoredAddress> {
        match self {
            Self::Defined(address) => Some(address),
            Self::Absent | Self::Undefined => None,
        }
    }

    /// Converts a present index address to its stored value at `offset_width`.
    ///
    /// Returns `None` for an absent field or the width's undefined marker for a present field
    /// with an undefined address.
    ///
    /// # Errors
    ///
    /// Returns the address errors documented by [`AttributeInfoMessage::new`].
    fn to_stored(self, offset_width: OffsetWidth) -> Result<Option<StoredAddress>, FormatError> {
        match self {
            Self::Absent => Ok(None),
            Self::Defined(address) => DecodedStoredAddress::Defined(address)
                .to_stored(offset_width)
                .map(Some),
            Self::Undefined => Ok(Some(StoredAddress::undefined(offset_width))),
        }
    }
}

/// An error writing an Attribute Info body to a slice shorter than the body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttributeInfoOutputTooSmall {
    /// The length of the body in bytes.
    pub required: usize,
    /// The length of the supplied output slice in bytes.
    pub available: usize,
}

impl fmt::Display for AttributeInfoOutputTooSmall {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Attribute Info encoding needs {} bytes, destination has {}",
            self.required, self.available
        )
    }
}

impl core::error::Error for AttributeInfoOutputTooSmall {}

impl From<AttributeInfoOutputTooSmall> for FormatError {
    /// Reports a short destination as [`FormatError::UnexpectedEof`], preserving both lengths.
    fn from(error: AttributeInfoOutputTooSmall) -> Self {
        Self::UnexpectedEof {
            expected: error.required,
            available: error.available,
        }
    }
}

/// The size of either prefix field in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const PREFIX_FIELD_SIZE: usize = core::mem::size_of::<u8>();
/// The combined size of the Version and Flags fields in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const PREFIX_SIZE: usize = 2 * PREFIX_FIELD_SIZE;
/// The number of mandatory addresses in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const REQUIRED_ADDRESS_COUNT: usize = 2;
/// The size of the Maximum Creation Index field in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const MAXIMUM_INDEX_SIZE: usize = core::mem::size_of::<u16>();

/// The version defined in "The Attribute Info Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const VERSION: u8 = 0;
/// The flag for the Maximum Creation Index field defined in "The Attribute Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const TRACK_CREATION_ORDER: u8 = 0x01;
/// The flag for the Attribute Creation Order v2 B-tree Address field defined in
/// "The Attribute Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
const INDEX_CREATION_ORDER: u8 = 0x02;

#[cfg(test)]
mod tests {
    use super::{AttributeCreationOrderIndex, AttributeInfoMessage};
    use crate::address::{StoredAddress, StoredAddressExt};
    use crate::width::OffsetWidth;

    #[test]
    fn inactive_creation_order_fields_have_canonical_values() {
        let mut info = AttributeInfoMessage::compact(OffsetWidth::Two, Some(17), true);
        info.set_creation_order_index(AttributeCreationOrderIndex::Defined(StoredAddress::new(19)))
            .unwrap();

        info.set_max_creation_index(None);
        info.set_creation_order_index(AttributeCreationOrderIndex::Absent)
            .unwrap();

        assert_eq!(info.max_creation_index, 0);
        assert_eq!(
            info.btree_creation_order_address,
            StoredAddress::undefined(OffsetWidth::Two)
        );
        assert_eq!(
            info,
            AttributeInfoMessage::compact(OffsetWidth::Two, None, false)
        );
    }
}
