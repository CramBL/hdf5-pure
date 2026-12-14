use crate::address::RelativeAddress;
use crate::address::RelativeAddressExt;
use crate::bytes;
use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::BorrowedBody;
use crate::object_header::OwnedBody;
use crate::width::FormatWidths;

/// Fractal heap ID length for SOHM entries (fixed at 8 bytes).
pub const FHEAP_ID_LEN: usize = 8;

/// Shared-message location type: the message lives in the SOHM heap
/// (`H5O_SHARE_TYPE_SOHM`). Every other code identifies an object header, which is how
/// the C library reads them: `H5O__shared_decode` branches on this one value and
/// decodes an address for all the rest.
pub(super) const REF_TYPE_SOHM: u8 = 1;

/// Shared-message location type: the message lives in another object header
/// (`H5O_SHARE_TYPE_COMMITTED`), a committed datatype. This is the only type the
/// C library's encoder writes besides [`REF_TYPE_SOHM`], and the type a version 1
/// reference is defined to have.
pub(super) const REF_TYPE_COMMITTED: u8 = 2;

/// Where a shared message actually lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedLocation {
    /// In another object header, at this address. A committed (`H5Tcommit`)
    /// datatype is stored this way, as is every version 1 reference.
    ObjectHeader(RelativeAddress),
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
    pub fn object_header_address(&self) -> Option<RelativeAddress> {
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
    Committed(RelativeAddress),
}

impl DatatypeLocation {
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
) -> Result<RelativeAddress, FormatError> {
    let skipped = VERSION_1_RESERVED_LEN + usize::from(widths.lengths.get());
    let entry = cursor.take(skipped + usize::from(widths.offsets.get()))?;
    Ok(RelativeAddress::new(bytes::read_offset_width(
        entry,
        skipped,
        widths.offsets,
    )?))
}

// Section `subsec_fmt4_dataobject_hdr_msg`, version 4.0, defines shared message versions 1 to 3.
pub(super) const VERSION_1: u8 = 1;
pub(super) const VERSION_2: u8 = 2;
pub(super) const VERSION_3: u8 = 3;

// libhdf5 skips six reserved bytes and a local heap address of the file's length width before the
// address of a version 1 reference (`H5O__shared_decode` in `H5Oshared.c`, HDF5 2.2.0). Section
// `subsec_fmt4_dataobject_hdr_msg`, version 4.0, shows the address after the reserved bytes alone.
pub(super) const VERSION_1_RESERVED_LEN: usize = 6;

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
