//! Canonical encoding of semantic datatype descriptions.

use alloc::vec::Vec;

use hdf5_pure_core::Datatype;

use super::write;
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// Serializes a datatype into an HDF5 Datatype message body.
///
/// Writes fixed-point, time, string, bitfield, opaque, and little- or big-endian floating-point
/// descriptions at version 1, and VAX floating-point descriptions at version 3.
/// Uses version 1 as the minimum for variable-length descriptions and version 3 for compounds,
/// enumerations, and arrays. Writes object and dataset-region references at version 1, retaining
/// their supplied sizes.
/// Writes [`Datatype::Complex`] as class 11 in version 5, with one floating-point parent.
/// Writes each containing datatype at a message version at least as high as its children's.
/// Writes a nonempty opaque tag with a NUL terminator and zero padding to a multiple of eight
/// bytes, recording that complete property length in the class bit field. Writes an empty tag
/// with a zero-length property. Preserves non-ASCII tag bytes.
///
/// Sizes variable-length descriptors for an eight-byte offset width at every level. Checks
/// compound member ranges and computes array sizes from the stored element sizes at that width.
///
/// Canonical serialization accepts empty compound or enumeration member sets and zero
/// array extents. An enumeration's value width must match its base type's size at the
/// eight-byte offset width. Descriptors in a decoded enumeration's base must use eight-byte
/// offsets. Writes each enumeration value as supplied.
///
/// # Errors
///
/// Returns the errors of [`write::PreparedDatatype::new`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{Datatype, FixedPointType, FormatError};
/// use hdf5_pure_format::__private::serialize_datatype;
///
/// let datatype = Datatype::FixedPoint(FixedPointType::u16());
/// assert_eq!(
///     serialize_datatype(&datatype)?,
///     [0x10, 0, 0, 0, 2, 0, 0, 0, 0, 0, 16, 0],
/// );
/// # Ok::<(), FormatError>(())
/// ```
pub fn serialize_datatype(datatype: &Datatype) -> Result<Vec<u8>, FormatError> {
    serialize_datatype_with_offset_width(datatype, OffsetWidth::Eight)
}

/// Serializes a datatype using the file's offset width.
///
/// Sizes variable-length descriptors at every level using `offset_width`. Selects member-offset
/// field widths from the declared compound size, and computes array sizes from their encoded base
/// types.
///
/// # Errors
///
/// Returns the errors of [`write::PreparedDatatype::new`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{Datatype, FixedPointType, FormatError, VariableLengthType};
/// use hdf5_pure_format::__private::{
///     serialize_datatype_with_offset_width, DatatypeMessage, OffsetWidth,
/// };
///
/// let sequence = Datatype::VariableLength(VariableLengthType::sequence(
///     Datatype::FixedPoint(FixedPointType::u16()),
/// ));
/// let array = Datatype::Array { base_type: Box::new(sequence), dimensions: vec![2] };
/// let bytes = serialize_datatype_with_offset_width(&array, OffsetWidth::Two)?;
/// assert_eq!(&bytes[..8], &[0x3a, 0, 0, 0, 20, 0, 0, 0]);
/// assert_eq!(&bytes[13..21], &[0x19, 0, 0, 0, 10, 0, 0, 0]);
/// let parsed = DatatypeMessage::parse(&bytes)?;
/// assert_eq!(parsed.to_datatype()?, array);
/// # Ok::<(), FormatError>(())
/// ```
pub fn serialize_datatype_with_offset_width(
    datatype: &Datatype,
    offset_width: OffsetWidth,
) -> Result<Vec<u8>, FormatError> {
    Ok(write::PreparedDatatype::new(datatype, offset_width)?.to_bytes())
}
