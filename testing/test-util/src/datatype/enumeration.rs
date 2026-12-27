//! Enumeration datatype fixtures with floating-point and variable-length parents.

use crate::data_layout;
use crate::dataspace;
use crate::image::Image;
use crate::link_message::HardLink;
use crate::object_header::v2::Header;
use crate::object_header::{Message, MessageType};
use crate::superblock::v2::Superblock;
use crate::widths::Widths;

use super::{Class, VariableLengthSequence, containers, leaf};

/// Encodes a version 3 enumeration with a binary32 base and one member.
///
/// Pass `4` for a matching declared size or another size to test mismatched widths.
pub fn float_enum_body(size: u32) -> Vec<u8> {
    let mut parent = super::header(
        Class::FLOATING_POINT,
        leaf::Version::One.get(),
        IEEE754_BINARY32_CLASS_FIELDS,
        4,
    );
    parent.extend_from_slice(&[0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0]);
    containers::enumeration(
        leaf::Version::Three.get(),
        [1, 0, 0],
        size,
        &parent,
        &[containers::EnumValue {
            name: b"one",
            value: &1.0f32.to_le_bytes(),
        }],
    )
}

/// Builds a file with a compact dataset whose datatype comes from [`float_enum_body`].
///
/// # Panics
///
/// Panics if an address exceeds [`u64::MAX`].
pub fn float_enum_dataset(size: u32) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; ENUM_FIXTURE_SUPERBLOCK_SIZE]);
    let datatype = float_enum_body(size);
    let dataspace = dataspace::v2(
        1,
        dataspace::Flags::NONE,
        dataspace::Kind::SIMPLE,
        &[1],
        None,
    );
    let layout = data_layout::compact(&1.0f32.to_le_bytes());
    let dataset = u64::try_from(
        image.append(
            &Header::new()
                .messages([
                    Message::new(MessageType::DATASPACE, &dataspace),
                    Message::new(MessageType::DATATYPE, &datatype),
                    Message::new(MessageType::DATA_LAYOUT, &layout),
                ])
                .build(),
        ),
    )
    .unwrap();
    let mut link_info = vec![ENUM_FIXTURE_LINK_INFO_VERSION, 0];
    link_info.extend_from_slice(&[u8::MAX; 16]);
    let root = u64::try_from(
        image.append(
            &Header::new()
                .messages([
                    Message::new(MessageType::LINK_INFO, &link_info),
                    Message::new(
                        MessageType::GROUP_INFO,
                        &[ENUM_FIXTURE_GROUP_INFO_VERSION, 0],
                    ),
                    Message::new(
                        MessageType::LINK,
                        &HardLink::new("values", dataset).build(Widths::EIGHT),
                    ),
                ])
                .build(),
        ),
    )
    .unwrap();
    let superblock = Superblock::new(Widths::EIGHT)
        .root_header_address(root)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

/// Encodes an enumeration whose base has one sequence descriptor and four padding bytes.
///
/// The descriptor uses four-byte offsets. `sequence_version` selects the version of the
/// sequence's datatype description.
pub fn enum_with_padded_sequence_parent(sequence_version: leaf::Version) -> Vec<u8> {
    let leaf = leaf::unsigned_byte(leaf::Version::One);
    let version = leaf::Version::Three.get();
    let size = 16;
    let sequence = VariableLengthSequence::new(sequence_version, 4, &leaf).build();
    let compound = containers::compound(
        version,
        [1, 0, 0],
        size,
        containers::MemberOffset::One,
        &[containers::CompoundField {
            name: b"field",
            offset: 0,
            datatype: &sequence,
        }],
    );
    containers::enumeration(
        version,
        [1, 0, 0],
        size,
        &compound,
        &[containers::EnumValue {
            name: b"value",
            value: &[1, 0, 0, 0, 0, 0x10, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        }],
    )
}

// "The Datatype Message" of the format specification, version 4.0, defines 2 as the
// normalization value for an implied leading bit.
const MANTISSA_NORMALIZATION_IMPLIED_LEADING_ONE: u8 = 2 << 4;
const IEEE754_BINARY32_CLASS_FIELDS: [u8; 3] = [MANTISSA_NORMALIZATION_IMPLIED_LEADING_ONE, 31, 0];

// "Format Signature and Superblock", "The Link Info Message", and "The Group Info
// Message" in the format specification, version 4.0, define these structures.
const ENUM_FIXTURE_SUPERBLOCK_SIZE: usize = 48;
const ENUM_FIXTURE_LINK_INFO_VERSION: u8 = 0;
const ENUM_FIXTURE_GROUP_INFO_VERSION: u8 = 0;
