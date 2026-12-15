use alloc::boxed::Box;

use super::definition::Datatype;
use super::layout::FixedPointType;
use super::string::{CharacterSet, StringPadding};
use crate::{FormatError, OffsetWidth};

/// A variable-length sequence or string.
///
/// Strings have required padding and character-set metadata. Sequences hold their element
/// datatype.
///
/// The variable-length class for datatype message versions 1 through 5 is defined in "The
/// Datatype Message" of the [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use core::num::NonZeroU32;
/// use hdf5_pure_core::{CharacterSet, Datatype, StringPadding, StringType, VariableLengthType};
///
/// let element = Datatype::String(StringType::new(
///     NonZeroU32::new(1).unwrap(),
///     StringPadding::NullTerminate,
///     CharacterSet::Ascii,
/// ));
/// let sequence = VariableLengthType::sequence(element);
/// let VariableLengthType::Sequence(sequence) = sequence else {
///     panic!("expected a sequence");
/// };
/// assert_eq!(sequence.element_type().fixed_size().unwrap().get(), 1);
///
/// let datatype = Datatype::VariableLength(VariableLengthType::string(
///     StringPadding::NullTerminate,
///     CharacterSet::Utf8,
/// ));
/// let Datatype::VariableLength(VariableLengthType::String(string)) = datatype else {
///     panic!("expected a variable-length string");
/// };
/// assert_eq!(string.charset(), CharacterSet::Utf8);
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VariableLengthType {
    /// A sequence whose elements share one datatype.
    Sequence(VariableLengthSequenceType),
    /// A string with padding and character-set metadata.
    String(VariableLengthStringType),
}

impl VariableLengthType {
    /// Constructs a sequence with the supplied element datatype.
    #[must_use]
    pub fn sequence(element_type: Datatype) -> Self {
        Self::Sequence(VariableLengthSequenceType::new(element_type))
    }

    /// Constructs a string with an unsigned one-byte integer parent datatype.
    #[must_use]
    pub fn string(padding: StringPadding, charset: CharacterSet) -> Self {
        Self::String(VariableLengthStringType::new(padding, charset))
    }

    /// Returns the element datatype of a sequence or the parent datatype of a string.
    #[must_use]
    pub fn base_type(&self) -> &Datatype {
        match self {
            Self::Sequence(sequence) => sequence.element_type(),
            Self::String(string) => string.base_type(),
        }
    }
}

/// A variable-length sequence's element datatype.
///
/// The variable-length class for datatype message versions 1 through 5 is defined in "The
/// Datatype Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VariableLengthSequenceType {
    element_type: Box<Datatype>,
}

impl VariableLengthSequenceType {
    /// Constructs a variable-length sequence with the supplied element datatype.
    #[must_use]
    pub fn new(element_type: Datatype) -> Self {
        Self {
            element_type: Box::new(element_type),
        }
    }

    /// Returns the datatype of each element in the sequence.
    #[must_use]
    pub fn element_type(&self) -> &Datatype {
        &self.element_type
    }
}

/// A variable-length string's padding, character set, and parent datatype.
///
/// The parent datatype has a positive element size. [`Self::new`] uses an unsigned one-byte
/// integer parent, and [`Self::with_base_type`] retains a supplied parent datatype.
///
/// The variable-length class for datatype message versions 1 through 5 is defined in "The
/// Datatype Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VariableLengthStringType {
    padding: StringPadding,
    charset: CharacterSet,
    base_type: Box<Datatype>,
}

impl VariableLengthStringType {
    /// Constructs a string with an unsigned one-byte integer parent datatype.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{CharacterSet, StringPadding, VariableLengthStringType};
    ///
    /// let string = VariableLengthStringType::new(StringPadding::SpacePad, CharacterSet::Ascii);
    /// assert_eq!(string.padding(), StringPadding::SpacePad);
    /// assert_eq!(string.charset(), CharacterSet::Ascii);
    /// assert_eq!(string.base_type().fixed_size().unwrap().get(), 1);
    /// ```
    #[must_use]
    pub fn new(padding: StringPadding, charset: CharacterSet) -> Self {
        Self {
            padding,
            charset,
            base_type: Box::new(Datatype::FixedPoint(FixedPointType::u8())),
        }
    }

    /// Constructs a string with the supplied parent datatype.
    ///
    /// The parent datatype is retained as part of the string metadata.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if `base_type`'s stored size at
    /// [`OffsetWidth::Two`] exceeds [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_core::{
    ///     CharacterSet, Datatype, FormatError, StringPadding, StringType,
    ///     VariableLengthStringType,
    /// };
    ///
    /// let base = Datatype::String(StringType::new(
    ///     NonZeroU32::new(1).unwrap(),
    ///     StringPadding::NullPad,
    ///     CharacterSet::Ascii,
    /// ));
    /// let string = VariableLengthStringType::with_base_type(
    ///     StringPadding::SpacePad,
    ///     CharacterSet::Utf8,
    ///     base.clone(),
    /// )?;
    /// assert_eq!(string.base_type(), &base);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn with_base_type(
        padding: StringPadding,
        charset: CharacterSet,
        base_type: Datatype,
    ) -> Result<Self, FormatError> {
        // H5O__dtype_decode_helper in H5Odtype.c, libhdf5 1.14.6, rejects a zero-sized datatype.
        let _ = base_type.stored_size(OffsetWidth::Two)?;
        Ok(Self {
            padding,
            charset,
            base_type: Box::new(base_type),
        })
    }

    /// Returns the treatment of unused string bytes.
    #[must_use]
    pub const fn padding(&self) -> StringPadding {
        self.padding
    }

    /// Returns the encoding of the string bytes.
    #[must_use]
    pub const fn charset(&self) -> CharacterSet {
        self.charset
    }

    /// Returns the parent datatype stored with the string metadata.
    #[must_use]
    pub fn base_type(&self) -> &Datatype {
        &self.base_type
    }
}

#[cfg(test)]
#[path = "variable_length_tests.rs"]
mod tests;
