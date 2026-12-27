//! Compound, enumeration, and array datatype message fixtures.
//!
//! The layout is defined in "The Datatype Message" of the [format specification,
//! version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage

use super::Class;
use super::leaf::{Leaf, Version};

/// Builds a compound message with scalar members in version 1.
///
/// Accepts unchecked header fields, names, offsets, and child encodings for malformed
/// fixtures. The count in `flags` is independent of `members`. Pads each NUL-terminated name to
/// a multiple of eight bytes in versions 1 and 2. Truncates offsets to the low bytes selected by
/// `width` and writes a zeroed dimension block after each version 1 offset.
///
/// # Examples
///
/// ```
/// use test_util::datatype::{self, containers::{compound, CompoundField, MemberOffset}};
///
/// let child = datatype::fixed_string(1);
/// let bytes = compound(3, [1, 0, 0], 1, MemberOffset::One, &[CompoundField {
///     name: b"x",
///     offset: 0,
///     datatype: &child,
/// }]);
/// assert_eq!(&bytes[..11], &[0x36, 1, 0, 0, 1, 0, 0, 0, b'x', 0, 0]);
/// assert_eq!(&bytes[11..], child);
/// ```
pub fn compound(
    version: u8,
    flags: [u8; 3],
    size: u32,
    width: MemberOffset,
    members: &[CompoundField<'_>],
) -> Vec<u8> {
    let mut bytes = super::header(Class::COMPOUND, version, flags, size);
    for CompoundField {
        name,
        offset,
        datatype,
    } in members
    {
        append_member_name(&mut bytes, version, name);
        bytes.extend_from_slice(&offset.to_le_bytes()[..width.get()]);
        if version == Version::One.get() {
            bytes.extend_from_slice(&[0; COMPOUND_DIMENSION_BLOCK_LEN]);
        }
        bytes.extend_from_slice(datatype);
    }
    bytes
}

/// A compound member's raw property fields.
#[derive(Debug)]
pub struct CompoundField<'a> {
    /// The name bytes without the appended NUL terminator.
    pub name: &'a [u8],
    /// The byte offset from the start of the compound element.
    pub offset: u64,
    /// The complete encoded child description.
    pub datatype: &'a [u8],
}

/// The width of a compound member's byte-offset field.
#[derive(Clone, Copy, Debug)]
pub enum MemberOffset {
    /// A four-byte offset.
    Four,
    /// A one-byte offset.
    One,
    /// A three-byte offset.
    Three,
    /// A two-byte offset.
    Two,
}

impl MemberOffset {
    /// Returns the number of bytes in the offset field.
    pub const fn get(self) -> usize {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
        }
    }
}

/// Builds an enumeration message with padded or unpadded names.
///
/// Writes the parent, all NUL-terminated names, and all raw values in that order. Pads each
/// terminated name to a multiple of eight bytes in versions 1 and 2. Accepts unchecked
/// header fields, parent bytes, names, and values for malformed fixtures. The count in
/// `flags` is independent of `members`. The layout is defined in
/// "The Datatype Message" of the [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use test_util::datatype::{containers::{self, EnumValue}, leaf::{Leaf, Version}};
///
/// let parent = Leaf::LittleInteger.bytes(Version::One);
/// let bytes = containers::enumeration(3, [1, 0, 0], 4, &parent, &[EnumValue {
///     name: b"x",
///     value: &[7, 0, 0, 0],
/// }]);
/// assert_eq!(&bytes[..8], &[0x38, 1, 0, 0, 4, 0, 0, 0]);
/// assert_eq!(&bytes[8..20], parent);
/// assert_eq!(&bytes[20..], &[b'x', 0, 7, 0, 0, 0]);
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
pub fn enumeration(
    version: u8,
    flags: [u8; 3],
    size: u32,
    parent: &[u8],
    members: &[EnumValue<'_>],
) -> Vec<u8> {
    let mut bytes = super::header(Class::ENUMERATED, version, flags, size);
    bytes.extend_from_slice(parent);
    for EnumValue { name, value: _ } in members {
        append_member_name(&mut bytes, version, name);
    }
    for EnumValue { name: _, value } in members {
        bytes.extend_from_slice(value);
    }
    bytes
}

fn append_member_name(bytes: &mut Vec<u8>, version: u8, name: &[u8]) {
    let start = bytes.len();
    bytes.extend_from_slice(name);
    bytes.push(0);
    if version <= Version::Two.get() {
        while !(bytes.len() - start).is_multiple_of(MEMBER_NAME_ALIGNMENT) {
            bytes.push(0);
        }
    }
}

// "The Datatype Message" of the format specification, version 4.0, defines this alignment
// in bytes for terminated compound and enumeration names in versions 1 and 2.
const MEMBER_NAME_ALIGNMENT: usize = 8;

// "The Datatype Message" of the format specification, version 4.0, gives the fields
// of the dimension block after a version 1 compound member offset.
const COMPOUND_DIMENSION_BLOCK_LEN: usize = 28;

/// An enumeration member's raw name and stored value bytes.
#[derive(Debug)]
pub struct EnumValue<'a> {
    /// The name bytes without the appended NUL terminator.
    pub name: &'a [u8],
    /// The bytes appended unchanged after all names.
    pub value: &'a [u8],
}

/// Builds a version 2 compound with one member at byte offset four.
pub fn legacy_compound_v2() -> Vec<u8> {
    let child = Leaf::Integer.bytes(Version::One);
    let mut bytes = super::header(Class::COMPOUND, Version::Two.get(), [1, 0, 0], 8);
    bytes.extend_from_slice(b"offset\0\0");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&child);
    bytes
}

/// Builds a version 1 enumeration with two padded names and big-endian integer values.
pub fn legacy_enumeration() -> Vec<u8> {
    let child = Leaf::Integer.bytes(Version::One);
    let mut bytes = super::header(Class::ENUMERATED, Version::One.get(), [2, 0, 0], 4);
    bytes.extend_from_slice(&child);
    bytes.extend_from_slice(b"first\0\0\0second\0\0");
    bytes.extend_from_slice(&0xf000_000fu32.to_be_bytes());
    bytes.extend_from_slice(&0xf000_0017u32.to_be_bytes());
    bytes
}

/// Builds a version 2 array with dimensions two and three and identity permutation indices.
pub fn legacy_array() -> Vec<u8> {
    let child = Leaf::Integer.bytes(Version::One);
    let mut bytes = super::header(Class::ARRAY, Version::Two.get(), [0; 3], 24);
    bytes.extend_from_slice(&[2, 0, 0, 0]);
    for dimension in [2u32, 3] {
        bytes.extend_from_slice(&dimension.to_le_bytes());
    }
    for index in 0u32..2 {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    bytes.extend_from_slice(&child);
    bytes
}
