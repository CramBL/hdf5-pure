//! Fixed-length string datatypes, padding rules, and character encodings.
//!
//! "The Datatype Message" of the [format specification, version 4.0][spec] defines the padding
//! and character-set fields for fixed-length and variable-length strings.
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage

use core::fmt;
use core::num::NonZeroU32;

/// A fixed-length string datatype with a positive byte size, padding rule, and character set.
///
/// Class 3 of the datatype message is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StringType {
    size: NonZeroU32,
    padding: StringPadding,
    charset: CharacterSet,
}

impl StringType {
    /// Constructs a fixed-length string datatype.
    #[must_use]
    pub const fn new(size: NonZeroU32, padding: StringPadding, charset: CharacterSet) -> Self {
        Self {
            size,
            padding,
            charset,
        }
    }

    /// Returns the fixed size of one string element in bytes.
    #[must_use]
    pub const fn size(self) -> NonZeroU32 {
        self.size
    }

    /// Returns the padding rule for unused bytes in a string element.
    #[must_use]
    pub const fn padding(self) -> StringPadding {
        self.padding
    }

    /// Returns the character encoding of the string bytes.
    #[must_use]
    pub const fn charset(self) -> CharacterSet {
        self.charset
    }
}

/// The treatment of unused bytes in a string element.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum StringPadding {
    /// Terminates a shortened string with a null byte.
    NullTerminate,
    /// Pads unused bytes with null bytes.
    NullPad,
    /// Pads unused bytes with spaces.
    SpacePad,
}

impl fmt::Display for StringPadding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::NullTerminate => "null-term",
            Self::NullPad => "null-pad",
            Self::SpacePad => "space-pad",
        })
    }
}

/// The character encoding of a string element.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CharacterSet {
    /// Uses ASCII encoding.
    Ascii,
    /// Uses UTF-8 encoding.
    Utf8,
}

impl fmt::Display for CharacterSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Ascii => "ascii",
            Self::Utf8 => "utf8",
        })
    }
}
