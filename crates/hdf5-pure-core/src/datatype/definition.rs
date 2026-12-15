use core::num::NonZeroU32;

use super::array::ArrayType;
use super::complex::ComplexType;
use super::compound::CompoundType;
use super::enumeration::EnumerationType;
use super::layout::{BitFieldType, FixedPointType, FloatingPointType, TimeType};
use super::opaque::OpaqueType;
use super::reference::ReferenceType;
use super::stored_size;
use super::string::StringType;
use super::variable_length::VariableLengthType;
use crate::{FormatError, OffsetWidth};

/// The element datatype described by an HDF5 datatype message.
///
/// Every variant wraps a payload type with a checked size and class invariants, and each
/// payload type converts into [`Datatype`] through [`From`]. [`stored_size`](Self::stored_size)
/// and [`fixed_size`](Self::fixed_size) return the element size in bytes. Metadata for a numeric
/// type wider than eight bytes or with an unsupported floating-point encoding is available even
/// when numeric value conversions cannot decode its values.
///
/// "The Datatype Message" of the [format specification, version 4.0][spec] defines datatype
/// message versions 1 through 5. [`Complex`](Self::Complex) represents the homogeneous
/// rectangular form of class 11.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Datatype {
    /// Fixed-point integers (class 0).
    FixedPoint(FixedPointType),
    /// Floating-point numbers (class 1).
    FloatingPoint(FloatingPointType),
    /// Time values (class 2).
    Time(TimeType),
    /// Fixed-length strings (class 3).
    String(StringType),
    /// Bit fields (class 4).
    BitField(BitFieldType),
    /// Opaque data (class 5).
    Opaque(OpaqueType),
    /// Compound elements with named fields (class 6).
    Compound(CompoundType),
    /// Object or dataset region references (class 7).
    Reference(ReferenceType),
    /// Enumerations with value widths checked by [`EnumerationType`] (class 8).
    Enumeration(EnumerationType),
    /// Variable-length sequences and strings (class 9).
    VariableLength(VariableLengthType),
    /// Fixed-size arrays (class 10).
    Array(ArrayType),
    /// Homogeneous rectangular complex numbers (class 11).
    Complex(ComplexType),
}

impl Datatype {
    /// Returns the stored size of one element in bytes at `offset_width`.
    ///
    /// For [`VariableLength`](Self::VariableLength), the stored descriptor occupies
    /// `8 + offset_width` bytes: a four-byte sequence length, an `offset_width`-byte global
    /// heap collection address, and a four-byte object index. For [`Array`](Self::Array), the
    /// stored size is the product of the base datatype's stored size and the array dimensions.
    /// Every other variant has a fixed declared size independent of `offset_width`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if an array element size exceeds [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{
    ///     CharacterSet, Datatype, FixedPointType, FormatError, OffsetWidth, StringPadding,
    ///     VariableLengthType,
    /// };
    ///
    /// let integer = Datatype::from(FixedPointType::i32());
    /// assert_eq!(integer.stored_size(OffsetWidth::Two)?.get(), 4);
    /// assert_eq!(integer.stored_size(OffsetWidth::Eight)?.get(), 4);
    ///
    /// let vlen = Datatype::from(VariableLengthType::string(
    ///     StringPadding::NullTerminate,
    ///     CharacterSet::Utf8,
    /// ));
    /// assert_eq!(vlen.stored_size(OffsetWidth::Two)?.get(), 10);
    /// assert_eq!(vlen.stored_size(OffsetWidth::Four)?.get(), 12);
    /// assert_eq!(vlen.stored_size(OffsetWidth::Eight)?.get(), 16);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn stored_size(&self, offset_width: OffsetWidth) -> Result<NonZeroU32, FormatError> {
        stored_size::stored_size_with_offsets(self, Some(offset_width))
    }

    /// Returns the element size in bytes if it does not depend on a file's offset width.
    ///
    /// Returns `None` for [`VariableLength`](Self::VariableLength) and for an
    /// [`Array`](Self::Array) whose innermost base datatype is variable-length. Use
    /// [`stored_size`](Self::stored_size) when a file's [`OffsetWidth`] is known.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_core::{
    ///     ArrayType, CharacterSet, Datatype, FixedPointType, FormatError, StringPadding,
    ///     VariableLengthType,
    /// };
    ///
    /// let integer = Datatype::from(FixedPointType::i32());
    /// assert_eq!(integer.fixed_size(), NonZeroU32::new(4));
    ///
    /// let vlen = Datatype::from(VariableLengthType::string(
    ///     StringPadding::NullTerminate,
    ///     CharacterSet::Utf8,
    /// ));
    /// assert_eq!(vlen.fixed_size(), None);
    ///
    /// let vlen_array = Datatype::from(ArrayType::new(vlen, vec![3])?);
    /// assert_eq!(vlen_array.fixed_size(), None);
    /// # Ok::<(), FormatError>(())
    /// ```
    #[must_use]
    pub fn fixed_size(&self) -> Option<NonZeroU32> {
        match self {
            Self::FixedPoint(datatype) => Some(datatype.size()),
            Self::FloatingPoint(datatype) => Some(datatype.size()),
            Self::Time(datatype) => Some(datatype.size()),
            Self::String(datatype) => Some(datatype.size()),
            Self::BitField(datatype) => Some(datatype.size()),
            Self::Opaque(datatype) => Some(datatype.size()),
            Self::Compound(datatype) => Some(datatype.size()),
            Self::Reference(datatype) => Some(datatype.size()),
            Self::Enumeration(datatype) => Some(datatype.size()),
            Self::Complex(datatype) => Some(datatype.size()),
            Self::VariableLength(_) => None,
            Self::Array(datatype) => {
                let base_size = datatype.base_type().fixed_size()?;
                let total = datatype
                    .dimensions()
                    .iter()
                    .try_fold(base_size.get(), |size, &dimension| {
                        size.checked_mul(dimension)
                    })?;
                NonZeroU32::new(total)
            }
        }
    }
}

impl From<FixedPointType> for Datatype {
    fn from(datatype: FixedPointType) -> Self {
        Self::FixedPoint(datatype)
    }
}

impl From<FloatingPointType> for Datatype {
    fn from(datatype: FloatingPointType) -> Self {
        Self::FloatingPoint(datatype)
    }
}

impl From<TimeType> for Datatype {
    fn from(datatype: TimeType) -> Self {
        Self::Time(datatype)
    }
}

impl From<StringType> for Datatype {
    fn from(datatype: StringType) -> Self {
        Self::String(datatype)
    }
}

impl From<BitFieldType> for Datatype {
    fn from(datatype: BitFieldType) -> Self {
        Self::BitField(datatype)
    }
}

impl From<OpaqueType> for Datatype {
    fn from(datatype: OpaqueType) -> Self {
        Self::Opaque(datatype)
    }
}

impl From<CompoundType> for Datatype {
    fn from(datatype: CompoundType) -> Self {
        Self::Compound(datatype)
    }
}

impl From<ReferenceType> for Datatype {
    fn from(datatype: ReferenceType) -> Self {
        Self::Reference(datatype)
    }
}

impl From<EnumerationType> for Datatype {
    fn from(datatype: EnumerationType) -> Self {
        Self::Enumeration(datatype)
    }
}

impl From<VariableLengthType> for Datatype {
    fn from(datatype: VariableLengthType) -> Self {
        Self::VariableLength(datatype)
    }
}

impl From<ArrayType> for Datatype {
    fn from(datatype: ArrayType) -> Self {
        Self::Array(datatype)
    }
}

impl From<ComplexType> for Datatype {
    fn from(datatype: ComplexType) -> Self {
        Self::Complex(datatype)
    }
}
