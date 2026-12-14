//! Checked encoder for shared message references.

use super::reference::{
    FHEAP_ID_LEN, REF_TYPE_COMMITTED, REF_TYPE_SOHM, VERSION_1, VERSION_1_RESERVED_LEN, VERSION_2,
    VERSION_3,
};
use crate::address::DecodedRelativeAddress;
use crate::address::RelativeAddress;
use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::width::{FormatWidths, OffsetWidth};

/// A shared message reference whose fields are checked against the file's widths.
///
/// Each constructor selects the reference version:
///
/// - [`symbol_table_entry`](Self::symbol_table_entry): version 1, with 6 reserved bytes, a link
///   name offset, and the object header address
/// - [`object_header`](Self::object_header): version 2, with the object header address
/// - [`heap`](Self::heap): version 3, with an 8-byte ID in the shared-message heap
///
/// [`HeaderMessage::shared`][record] places a reference in an object header
/// record with the shared flag. The reference is defined in "Data Object Header Messages" of the
/// [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::RelativeAddressExt;
/// use hdf5_pure_core::{FormatError, OffsetWidth, RelativeAddress};
/// use hdf5_pure_format::__private::{Encode, write};
///
/// let reference =
///     write::SharedReference::object_header(OffsetWidth::Two, RelativeAddress::new(0x1234))?;
/// assert_eq!(reference.to_bytes()?, [2, 2, 0x34, 0x12]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [record]: crate::object_header::v2::HeaderMessage::shared
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedReference(ReferenceLocation);

impl SharedReference {
    /// Builds a version 1 reference to the object header at `address`, with `name_offset` as
    /// the link name offset of its symbol table entry.
    ///
    /// The name offset has the file's length width, as libhdf5 writes it in a symbol table entry
    /// (`H5G_ent_encode` in `H5Gent.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if `name_offset` exceeds the range of
    /// `widths.lengths`, [`FormatError::AddressTooLarge`] if `address` exceeds the range of
    /// `widths.offsets`, or [`FormatError::DefinedAddressIsUndefined`] if it equals that width's
    /// undefined marker.
    pub fn symbol_table_entry(
        widths: FormatWidths,
        name_offset: u64,
        address: RelativeAddress,
    ) -> Result<Self, FormatError> {
        bytes::require_length(name_offset, widths.lengths)?;
        Ok(Self(ReferenceLocation::SymbolTableEntry {
            widths,
            name_offset,
            address: DecodedRelativeAddress::Defined(address).to_relative(widths.offsets)?,
        }))
    }

    /// Builds a version 2 reference to the object header at `address`.
    ///
    /// libhdf5 writes version 2 for every reference to an object header (`H5O__shared_encode` in
    /// `H5Oshared.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `address` exceeds the range of `offset_width`, or
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals that width's undefined marker.
    pub fn object_header(
        offset_width: OffsetWidth,
        address: RelativeAddress,
    ) -> Result<Self, FormatError> {
        Ok(Self(ReferenceLocation::ObjectHeader {
            offset_width,
            address: DecodedRelativeAddress::Defined(address).to_relative(offset_width)?,
        }))
    }

    /// Builds a version 3 reference to the object `heap_id` in the shared-message heap.
    pub fn heap(heap_id: [u8; FHEAP_ID_LEN]) -> Self {
        Self(ReferenceLocation::Heap(heap_id))
    }
}

impl Encode for SharedReference {
    type Error = bytes::UnexpectedEof;

    fn encoded_len(&self) -> usize {
        HEADER_LEN
            + match self.0 {
                ReferenceLocation::SymbolTableEntry { widths, .. } => {
                    VERSION_1_RESERVED_LEN
                        + usize::from(widths.lengths.get())
                        + usize::from(widths.offsets.get())
                }
                ReferenceLocation::ObjectHeader { offset_width, .. } => {
                    usize::from(offset_width.get())
                }
                ReferenceLocation::Heap(_) => FHEAP_ID_LEN,
            }
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let len = self.encoded_len();
        let available = output.len();
        let reference = output
            .get_mut(..len)
            .ok_or_else(|| bytes::UnexpectedEof::new(len, available))?;
        let (header, location) = reference.split_at_mut(HEADER_LEN);
        match self.0 {
            ReferenceLocation::SymbolTableEntry {
                widths,
                name_offset,
                address,
            } => {
                header.copy_from_slice(&[VERSION_1, VERSION_1_REF_TYPE]);
                let (reserved, fields) = location.split_at_mut(VERSION_1_RESERVED_LEN);
                reserved.fill(0);
                let (name_offset_field, address_field) =
                    fields.split_at_mut(usize::from(widths.lengths.get()));
                write_low_bytes(name_offset_field, name_offset);
                write_low_bytes(address_field, address.get());
            }
            ReferenceLocation::ObjectHeader { address, .. } => {
                header.copy_from_slice(&[VERSION_2, REF_TYPE_COMMITTED]);
                write_low_bytes(location, address.get());
            }
            ReferenceLocation::Heap(heap_id) => {
                header.copy_from_slice(&[VERSION_3, REF_TYPE_SOHM]);
                location.copy_from_slice(&heap_id);
            }
        }
        Ok(len)
    }
}

impl Sealed for SharedReference {}

/// The version of a [`SharedReference`] and the fields after its version and type bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReferenceLocation {
    SymbolTableEntry {
        widths: FormatWidths,
        name_offset: u64,
        address: RelativeAddress,
    },
    ObjectHeader {
        offset_width: OffsetWidth,
        address: RelativeAddress,
    },
    Heap([u8; FHEAP_ID_LEN]),
}

/// Truncates `value` to the length of `field` and writes it in little-endian order.
fn write_low_bytes(field: &mut [u8], value: u64) {
    let len = field.len();
    field.copy_from_slice(&value.to_le_bytes()[..len]);
}

// "Data Object Header Messages" in version 4.0 defines a version byte and a type byte at the
// start of every reference, and type 0 for a version 1 reference to another object header.
const HEADER_LEN: usize = 2;
const VERSION_1_REF_TYPE: u8 = 0;
