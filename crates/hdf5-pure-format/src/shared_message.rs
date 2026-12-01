//! The shared message reference, the body a message record holds in place of a shared message.
//!
//! The reference is defined in "Data Object Header Messages" of the [format specification, version
//! 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg

use alloc::vec;
use alloc::vec::Vec;

use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::bytes;
use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::BorrowedBody;
use crate::object_header::OwnedBody;
use crate::width::FormatWidths;
use crate::width::OffsetWidth;

/// Fractal heap ID length for SOHM entries (fixed at 8 bytes).
pub const FHEAP_ID_LEN: usize = 8;

/// Shared-message location type: the message lives in the SOHM heap
/// (`H5O_SHARE_TYPE_SOHM`). Every other code identifies an object header, which is how
/// the C library reads them: `H5O__shared_decode` branches on this one value and
/// decodes an address for all the rest.
const REF_TYPE_SOHM: u8 = 1;

/// Shared-message location type: the message lives in another object header
/// (`H5O_SHARE_TYPE_COMMITTED`), a committed datatype. This is the only type the
/// C library's encoder writes besides [`REF_TYPE_SOHM`], and the type a version 1
/// reference is defined to have.
const REF_TYPE_COMMITTED: u8 = 2;

/// Where a shared message actually lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedLocation {
    /// In another object header, at this address. A committed (`H5Tcommit`)
    /// datatype is stored this way, as is every version 1 reference.
    ObjectHeader(StoredAddress),
    /// In the file's shared object header message heap, under this fractal-heap
    /// id. Written only when a file enables SOHM indexes (`H5Pset_shared_mesg_*`).
    SohmHeap([u8; FHEAP_ID_LEN]),
}

/// A shared message reference, the body a message record with the shared flag holds in place of
/// the message.
///
/// A version byte and a type byte open the reference, and the bytes after them depend on both:
///
/// - version 1: 6 reserved bytes, a local heap address, and the object header address
/// - version 2 or 3 with type 1: an 8-byte ID in the shared-message heap
/// - version 2 or 3 with another type: the object header address
///
/// An object header address has the file's offset width, and a local heap address its length
/// width. The reference is defined in "Data Object Header Messages" of the [format specification,
/// version 4.0][spec], which shows the version 1 address directly after the reserved bytes.
/// libhdf5 skips a local heap address between them (`H5O__shared_decode` in `H5Oshared.c`,
/// HDF5 2.2.0).
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedMessageRef {
    /// Version of the shared message encoding (1, 2, or 3).
    pub version: u8,
    /// The raw location-type byte, as stored. Version 1 has no meaningful one and
    /// reports `REF_TYPE_COMMITTED`, matching how the C library decodes it.
    pub ref_type: u8,
    /// Where the referenced message lives.
    pub location: SharedLocation,
}

impl SharedMessageRef {
    /// Returns the address of the object header that holds the message, or `None` for a message
    /// in the shared-message heap.
    pub fn object_header_address(&self) -> Option<StoredAddress> {
        match self.location {
            SharedLocation::ObjectHeader(address) => Some(address),
            SharedLocation::SohmHeap(_) => None,
        }
    }
}

impl DecodePrefix<'_> for SharedMessageRef {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes the reference at the start of `input` under the file's `widths`, and returns it with
    /// the number of bytes it occupies.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSharedMessageVersion`] if the version is not 1, 2, or 3, and
    /// [`FormatError::UnexpectedEof`] if `input` ends inside the reference.
    ///
    /// # Examples
    ///
    /// A version 1 reference in a file with 2-byte addresses and 4-byte lengths occupies 14 bytes,
    /// and the byte after it is not read:
    ///
    /// ```
    /// use hdf5_pure_format::FormatError;
    /// use hdf5_pure_format::__private::{
    ///     DecodePrefix, FormatWidths, SharedLocation, SharedMessageRef,
    /// };
    ///
    /// let input = [1, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x10, 0, 0, 0x34, 0x12, 0xa5];
    /// let (reference, consumed) =
    ///     SharedMessageRef::decode_prefix(&input, FormatWidths::from_sizes(2, 4)?)?.into_parts();
    /// assert_eq!(consumed, 14);
    /// let SharedLocation::ObjectHeader(address) = reference.location else {
    ///     panic!("a version 1 reference refers to an object header");
    /// };
    /// assert_eq!(address.get(), 0x1234);
    /// # Ok::<(), FormatError>(())
    /// ```
    fn decode_prefix(input: &[u8], widths: FormatWidths) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let [version, ref_type] = cursor.array()?;
        let (ref_type, location) = match version {
            VERSION_1 => (
                REF_TYPE_COMMITTED,
                SharedLocation::ObjectHeader(symbol_table_entry_address(&mut cursor, widths)?),
            ),
            VERSION_2 | VERSION_3 if ref_type == REF_TYPE_SOHM => {
                (ref_type, SharedLocation::SohmHeap(cursor.array()?))
            }
            VERSION_2 | VERSION_3 => (
                ref_type,
                SharedLocation::ObjectHeader(cursor.address(widths.offsets)?),
            ),
            _ => return Err(FormatError::InvalidSharedMessageVersion(version)),
        };
        Ok(Parsed::from_cursor(
            Self {
                version,
                ref_type,
                location,
            },
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for SharedMessageRef {
    type Context = FormatWidths;
    type Error = FormatError;

    fn decode_frame(frame: &[u8], widths: FormatWidths) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, widths)?)
    }
}

impl Sealed for SharedMessageRef {}

/// Whether a message refers to a committed datatype for its datatype, and where that datatype is.
///
/// `H5Tcommit` writes a datatype to an object header of its own, and a dataset or attribute that
/// uses it stores a reference to that header in place of the encoding. A parser returns the same
/// [`Datatype`](crate::Datatype) for both forms, and `h5dump` reports which form a message has.
///
/// The type does not implement `Default`, so a caller chooses the variant at every construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatatypeLocation {
    /// Not in a committed datatype: encoded in the message, or in the file's shared-message heap.
    /// A serializer encodes it in the message.
    Inline,
    /// In the committed datatype whose object header is at this address, in the file the message
    /// belongs to.
    Committed(StoredAddress),
}

impl DatatypeLocation {
    /// Returns the reference a message stores in place of the datatype encoding, with an address
    /// `offset_width` bytes wide, or `None` for an inline datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if a defined address exceeds the range of
    /// `offset_width`, or [`FormatError::DefinedAddressIsUndefined`] if it equals that width's
    /// undefined marker.
    pub fn reference_bytes(
        &self,
        offset_width: OffsetWidth,
    ) -> Result<Option<Vec<u8>>, FormatError> {
        match self {
            Self::Inline => Ok(None),
            Self::Committed(addr) => encode_committed_ref(*addr, offset_width).map(Some),
        }
    }

    /// Returns `true` if the datatype is stored in a committed datatype and not in the message.
    pub fn is_committed(&self) -> bool {
        !matches!(self, Self::Inline)
    }
}

/// Takes the reserved bytes, the local heap address, and the object header address of a version 1
/// reference from `cursor`, and returns the object header address.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if `cursor` ends inside the reference.
fn symbol_table_entry_address(
    cursor: &mut ByteCursor<'_>,
    widths: FormatWidths,
) -> Result<StoredAddress, FormatError> {
    let skipped = VERSION_1_RESERVED_LEN + usize::from(widths.lengths.get());
    let entry = cursor.take(skipped + usize::from(widths.offsets.get()))?;
    Ok(StoredAddress::new(bytes::read_offset_width(
        entry,
        skipped,
        widths.offsets,
    )?))
}

// Section `subsec_fmt4_dataobject_hdr_msg`, version 4.0, defines shared message versions 1 to 3.
const VERSION_1: u8 = 1;
const VERSION_2: u8 = 2;
const VERSION_3: u8 = 3;

// libhdf5 skips six reserved bytes and a local heap address of the file's length width before the
// address of a version 1 reference (`H5O__shared_decode` in `H5Oshared.c`, HDF5 2.2.0). Section
// `subsec_fmt4_dataobject_hdr_msg`, version 4.0, shows the address after the reserved bytes alone.
const VERSION_1_RESERVED_LEN: usize = 6;

/// Encodes a reference to the committed datatype object at `address`.
///
/// The inverse of the address arm of [`SharedMessageRef::decode_prefix`], and the body a
/// message record with the shared flag holds in place of its content.
///
/// # Errors
///
/// Returns [`FormatError::AddressTooLarge`] if `address` exceeds the range of `offset_width`, or
/// [`FormatError::DefinedAddressIsUndefined`] if it equals that width's undefined marker.
pub fn encode_committed_ref(
    address: StoredAddress,
    offset_width: OffsetWidth,
) -> Result<Vec<u8>, FormatError> {
    Ok(PreparedSharedReference::object_header(offset_width, address)?.to_bytes())
}

/// Encodes a reference to the shared-message heap object `heap_id`.
///
/// The inverse of [`SharedMessageRef::decode_prefix`]'s heap arm, and the modern form of a
/// reference a rewrite has to keep unchanged: it refers to the same heap
/// entry, so the message's reference count is the same before and after.
pub fn encode_sohm_ref(heap_id: &[u8; FHEAP_ID_LEN]) -> Vec<u8> {
    PreparedSharedReference::heap(*heap_id).to_bytes()
}

/// A shared message reference whose fields are checked against the file's widths.
///
/// Each constructor selects the reference version:
///
/// - [`symbol_table_entry`](Self::symbol_table_entry): version 1, with 6 reserved bytes, a link
///   name offset, and the object header address
/// - [`object_header`](Self::object_header): version 2, with the object header address
/// - [`heap`](Self::heap): version 3, with an 8-byte ID in the shared-message heap
///
/// [`MessageRecordLayout::prepare_shared_record`][record] places a reference in an object header
/// record with the shared flag. The reference is defined in "Data Object Header Messages" of the
/// [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::StoredAddressExt;
/// use hdf5_pure_core::{FormatError, OffsetWidth, StoredAddress};
/// use hdf5_pure_format::__private::PreparedSharedReference;
///
/// let reference =
///     PreparedSharedReference::object_header(OffsetWidth::Two, StoredAddress::new(0x1234))?;
/// assert_eq!(reference.to_bytes(), [2, 2, 0x34, 0x12]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [record]: crate::object_header::MessageRecordLayout::prepare_shared_record
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedSharedReference(PreparedLocation);

impl PreparedSharedReference {
    /// Prepares a version 1 reference to the object header at `address`, with `name_offset` as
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
        address: StoredAddress,
    ) -> Result<Self, FormatError> {
        bytes::require_length(name_offset, widths.lengths)?;
        Ok(Self(PreparedLocation::SymbolTableEntry {
            widths,
            name_offset,
            address: DecodedStoredAddress::Defined(address).to_stored(widths.offsets)?,
        }))
    }

    /// Prepares a version 2 reference to the object header at `address`.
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
        address: StoredAddress,
    ) -> Result<Self, FormatError> {
        Ok(Self(PreparedLocation::ObjectHeader {
            offset_width,
            address: DecodedStoredAddress::Defined(address).to_stored(offset_width)?,
        }))
    }

    /// Prepares a version 3 reference to the object `heap_id` in the shared-message heap.
    pub fn heap(heap_id: [u8; FHEAP_ID_LEN]) -> Self {
        Self(PreparedLocation::Heap(heap_id))
    }

    /// Writes the reference to a newly allocated vector of
    /// [`encoded_len`](Encode::encoded_len) bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        self.write_body(&mut bytes);
        bytes
    }

    /// Writes the reference at the start of `field`.
    ///
    /// # Panics
    ///
    /// Panics if `field` is shorter than the reference.
    pub(crate) fn write_body(&self, field: &mut [u8]) {
        assert!(
            self.encode_into(field).is_ok(),
            "the caller reserves the prepared reference length"
        );
    }
}

impl Encode for PreparedSharedReference {
    type Error = bytes::UnexpectedEof;

    fn encoded_len(&self) -> usize {
        HEADER_LEN
            + match self.0 {
                PreparedLocation::SymbolTableEntry { widths, .. } => {
                    VERSION_1_RESERVED_LEN
                        + usize::from(widths.lengths.get())
                        + usize::from(widths.offsets.get())
                }
                PreparedLocation::ObjectHeader { offset_width, .. } => {
                    usize::from(offset_width.get())
                }
                PreparedLocation::Heap(_) => FHEAP_ID_LEN,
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
            PreparedLocation::SymbolTableEntry {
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
            PreparedLocation::ObjectHeader { address, .. } => {
                header.copy_from_slice(&[VERSION_2, REF_TYPE_COMMITTED]);
                write_low_bytes(location, address.get());
            }
            PreparedLocation::Heap(heap_id) => {
                header.copy_from_slice(&[VERSION_3, REF_TYPE_SOHM]);
                location.copy_from_slice(&heap_id);
            }
        }
        Ok(len)
    }
}

impl Sealed for PreparedSharedReference {}

/// The version of a [`PreparedSharedReference`] and the fields after its version and type bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PreparedLocation {
    SymbolTableEntry {
        widths: FormatWidths,
        name_offset: u64,
        address: StoredAddress,
    },
    ObjectHeader {
        offset_width: OffsetWidth,
        address: StoredAddress,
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

/// Reads the message that a shared message reference stands for.
///
/// A reference locates the message in another object header or in the shared message heap, so
/// resolving it reads past the message body. A parser that may meet a reference takes a resolver.
pub trait SharedResolver {
    /// Resolves `reference` into the body of the `target`-typed message it refers to.
    ///
    /// An implementation returns the body with the origin of the message: a message in another
    /// object header has [`BodyOrigin::ObjectHeaderRecord`] with that header's version, and a
    /// message in the shared-message heap has [`BodyOrigin::ExactObject`].
    ///
    /// # Errors
    ///
    /// An implementation returns an error if the read of the message fails.
    ///
    /// [`BodyOrigin::ObjectHeaderRecord`]: crate::object_header::BodyOrigin::ObjectHeaderRecord
    /// [`BodyOrigin::ExactObject`]: crate::object_header::BodyOrigin::ExactObject
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError>;

    /// Decodes the shared message reference in `body` under the file's `widths`, and resolves it
    /// as [`resolve`](Self::resolve) does.
    ///
    /// A reference in a standalone object must end at the last byte of the object, and a reference
    /// in an object header record may have bytes after it, as [`BorrowedBody::decode`] describes.
    ///
    /// # Errors
    ///
    /// Returns the error of [`BorrowedBody::decode`] if the reference does not decode, and the
    /// error of [`resolve`](Self::resolve) if the resolution fails.
    fn resolve_body(
        &self,
        body: BorrowedBody<'_>,
        widths: FormatWidths,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        self.resolve(body.decode::<SharedMessageRef>(widths)?.value(), target)
    }
}

/// Rejects every reference, for parses that hold a message body but not the file
/// it came from. Returning the encoding stored *at* the reference would be a
/// different message entirely, so the only honest result is an error.
pub(crate) struct Unresolvable;

impl SharedResolver for Unresolvable {
    fn resolve(
        &self,
        _reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        Err(FormatError::UnresolvedSharedMessage(target.to_u16()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Version 2 is version + type + address, with no reserved bytes. This is the
    /// encoding libhdf5 writes for every committed datatype, so reading the
    /// address anywhere else lands in whatever follows the field.
    #[test]
    fn parse_v2_committed_ref() {
        let mut data = vec![2, REF_TYPE_COMMITTED];
        data.extend_from_slice(&0x320u64.to_le_bytes());

        let shared = decode(&data, 8, 8).unwrap();
        assert_eq!(shared.version, 2);
        assert_eq!(shared.ref_type, REF_TYPE_COMMITTED);
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(0x320))
        );
    }

    /// The exact 10-byte field h5py 3.14 / libhdf5 1.14.6 wrote for an attribute
    /// whose datatype is `f["mytype"]`, address and all. A layout change that
    /// still parses would move the address, so the value is the assertion.
    #[test]
    fn parse_v2_ref_as_libhdf5_writes_it() {
        let data = [0x02, 0x02, 0x20, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let shared = decode(&data, 8, 8).unwrap();
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(800))
        );
    }

    /// Version 1 stores a symbol-table entry: the object-header address follows a
    /// local-heap address of `length_size` bytes, not the reserved bytes alone.
    #[test]
    fn parse_v1_ref_skips_the_local_heap_address() {
        let mut data = vec![1, 0];
        data.extend_from_slice(&[0u8; 6]); // reserved
        data.extend_from_slice(&0x1111u64.to_le_bytes()); // local heap address
        data.extend_from_slice(&0x5678u64.to_le_bytes()); // object header address

        let shared = decode(&data, 8, 8).unwrap();
        assert_eq!(shared.version, 1);
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(0x5678))
        );
    }

    /// A version 1 reference in a file with 4-byte lengths puts the address four
    /// bytes earlier, so the skip is the file's length size and not a constant.
    #[test]
    fn parse_v1_ref_uses_the_files_length_size() {
        let mut data = vec![1, 0];
        data.extend_from_slice(&[0u8; 6]);
        data.extend_from_slice(&0x1111u32.to_le_bytes()); // local heap address
        data.extend_from_slice(&0x5678u32.to_le_bytes()); // object header address

        let shared = decode(&data, 4, 4).unwrap();
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(0x5678))
        );
    }

    #[test]
    fn parse_v3_committed_ref() {
        let mut data = vec![3, REF_TYPE_COMMITTED];
        data.extend_from_slice(&0xABCDu64.to_le_bytes());

        let shared = decode(&data, 8, 8).unwrap();
        assert_eq!(shared.version, 3);
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(0xABCD))
        );
    }

    /// Type 1 is the SOHM heap, not an object header. Reading its 8-byte heap id
    /// as an address is how a fractal-heap id becomes a plausible file offset.
    #[test]
    fn parse_v3_sohm_ref() {
        let mut data = vec![3, REF_TYPE_SOHM];
        data.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);

        let shared = decode(&data, 8, 8).unwrap();
        assert_eq!(shared.ref_type, REF_TYPE_SOHM);
        assert_eq!(
            shared.location,
            SharedLocation::SohmHeap([0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44])
        );
    }

    /// A heap reference re-encoded from a parse is the same eight bytes at the
    /// same offset, under version 3, the only version that defines a heap ID.
    #[test]
    fn a_heap_reference_round_trips_through_its_encoding() {
        let id = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let encoded = encode_sohm_ref(&id);
        assert_eq!(encoded[0], 3);
        assert_eq!(
            decode(&encoded, 8, 8).unwrap().location,
            SharedLocation::SohmHeap(id)
        );
    }

    #[test]
    fn parse_v3_sohm_too_short() {
        let data = vec![3, REF_TYPE_SOHM, 0xAA, 0xBB];
        let err = decode(&data, 8, 8).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: 10,
                available: 4
            }
        );
    }

    #[test]
    fn invalid_version() {
        let data = vec![99, 0];
        let err = decode(&data, 8, 8).unwrap_err();
        assert_eq!(err, FormatError::InvalidSharedMessageVersion(99));
    }

    #[test]
    fn truncated_data() {
        let data = vec![3u8]; // too short
        let err = decode(&data, 8, 8).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: 2,
                available: 1
            }
        );
    }

    #[test]
    fn parse_four_byte_offsets() {
        let mut data = vec![3, REF_TYPE_COMMITTED];
        data.extend_from_slice(&0x1000u32.to_le_bytes());

        let shared = decode(&data, 4, 4).unwrap();
        assert_eq!(
            shared.location,
            SharedLocation::ObjectHeader(StoredAddress::new(0x1000))
        );
    }

    /// A heap reference identifies no object header, and says so with `None`, not
    /// an error: the message it stands for is one anonymous copy, not a
    /// committed object every user shares by name.
    #[test]
    fn a_sohm_reference_names_no_committed_object() {
        let mut reference = vec![3, REF_TYPE_SOHM];
        reference.extend_from_slice(&[0xFF; 8]);
        assert_eq!(
            decode(&reference, 8, 8).unwrap().object_header_address(),
            None
        );
    }

    /// Nothing resolves without the file the reference addresses.
    #[test]
    fn the_unresolvable_resolver_rejects_a_reference() {
        let reference = decode(&[2, REF_TYPE_COMMITTED, 0, 0, 0, 0, 0, 0, 0, 0], 8, 8).unwrap();
        let err = Unresolvable
            .resolve(&reference, MessageType::DATATYPE)
            .unwrap_err();
        assert_eq!(
            err,
            FormatError::UnresolvedSharedMessage(MessageType::DATATYPE.to_u16())
        );
    }

    #[test]
    fn encoded_references_parse_back_to_their_locations() {
        let address = StoredAddress::new(800);
        let committed = encode_committed_ref(address, OffsetWidth::Eight).unwrap();
        assert_eq!(
            decode(&committed, 8, 8).map(|reference| reference.location),
            Ok(SharedLocation::ObjectHeader(address))
        );
        assert_eq!(
            decode(&committed, 8, 8).map(|reference| reference.object_header_address()),
            Ok(Some(address))
        );

        let heap_id = [7; FHEAP_ID_LEN];
        let heap = decode(&encode_sohm_ref(&heap_id), 8, 8).unwrap();
        assert_eq!(heap.object_header_address(), None);
        assert_eq!(
            Unresolvable.resolve(&heap, MessageType::DATASPACE),
            Err(FormatError::UnresolvedSharedMessage(
                MessageType::DATASPACE.to_u16()
            ))
        );
    }

    fn decode(
        data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<SharedMessageRef, FormatError> {
        SharedMessageRef::decode_prefix(data, FormatWidths::from_sizes(offset_size, length_size)?)
            .map(Parsed::into_value)
    }
}
