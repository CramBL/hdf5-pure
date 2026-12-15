use core::num::NonZeroU32;

use super::array::ArrayType;
use super::complex::ComplexType;
use super::compound::CompoundType;
use super::enumeration::EnumerationType;
use super::layout::{BitFieldType, FixedPointType, FloatingPointType, TimeType};
use super::opaque::OpaqueType;
use super::reference::ReferenceType;
use super::string::StringType;
use super::variable_length::VariableLengthType;
use crate::FormatError;

/// The element datatype described by an HDF5 datatype message.
///
/// Every variant wraps a payload type with a checked size and class invariants, and each
/// payload type converts into [`Datatype`] through [`From`]. [`type_size`](Self::type_size)
/// returns the element size in bytes. Metadata for a numeric type wider than eight bytes or
/// with an unsupported floating-point encoding is available even when numeric value
/// conversions cannot decode its values.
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
    /// Returns the size in bytes of one element.
    ///
    /// Uses 16 bytes for a variable-length descriptor, the size with an eight-byte file offset.
    /// For arrays, multiplies the element size by the dimension extents using saturating
    /// arithmetic.
    pub fn type_size(&self) -> u32 {
        match self {
            Datatype::FixedPoint(datatype) => datatype.size().get(),
            Datatype::FloatingPoint(datatype) => datatype.size().get(),
            Datatype::Time(datatype) => datatype.size().get(),
            Datatype::String(datatype) => datatype.size().get(),
            Datatype::BitField(datatype) => datatype.size().get(),
            Datatype::Opaque(datatype) => datatype.size().get(),
            Datatype::Compound(datatype) => datatype.size().get(),
            Datatype::Reference(datatype) => datatype.size().get(),
            Datatype::Enumeration(datatype) => datatype.size().get(),
            Datatype::VariableLength(_) => 16,
            Datatype::Complex(datatype) => datatype.size().get(),
            Datatype::Array(datatype) => {
                let elem_count: u32 = datatype
                    .dimensions()
                    .iter()
                    .copied()
                    .fold(1u32, u32::saturating_mul);
                datatype.base_type().type_size().saturating_mul(elem_count)
            }
        }
    }

    /// Returns the class code stored in the low four bits of a datatype message's first byte.
    ///
    /// "The Datatype Message" of the format specification, version 4.0, defines the class field.
    fn class_code(&self) -> u8 {
        match self {
            Datatype::FixedPoint(..) => 0,
            Datatype::FloatingPoint(..) => 1,
            Datatype::Time(..) => 2,
            Datatype::String(..) => 3,
            Datatype::BitField(..) => 4,
            Datatype::Opaque(..) => 5,
            Datatype::Compound(..) => 6,
            Datatype::Reference(..) => 7,
            Datatype::Enumeration(_) => 8,
            Datatype::VariableLength(_) => 9,
            Datatype::Array(..) => 10,
            Datatype::Complex(_) => COMPLEX_CLASS,
        }
    }

    /// Returns the size in bytes of one element.
    ///
    /// Uses the same size as [`Self::type_size`]. The [`NonZeroU32`] result can serve as a divisor.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroSizedDatatype`] if the element type occupies
    /// zero bytes.
    pub fn element_size(&self) -> Result<NonZeroU32, FormatError> {
        match self {
            Self::FixedPoint(datatype) => Ok(datatype.size()),
            Self::FloatingPoint(datatype) => Ok(datatype.size()),
            Self::Time(datatype) => Ok(datatype.size()),
            Self::String(datatype) => Ok(datatype.size()),
            Self::BitField(datatype) => Ok(datatype.size()),
            Self::Opaque(datatype) => Ok(datatype.size()),
            Self::Compound(datatype) => Ok(datatype.size()),
            Self::Reference(datatype) => Ok(datatype.size()),
            Self::Enumeration(datatype) => Ok(datatype.size()),
            Self::Complex(datatype) => Ok(datatype.size()),
            Self::VariableLength(_) | Self::Array(_) => {
                NonZeroU32::new(self.type_size()).ok_or(FormatError::ZeroSizedDatatype {
                    class: self.class_code(),
                })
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

/// The native complex datatype class code.
///
/// The code for datatype message version 5 is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
const COMPLEX_CLASS: u8 = 0x0B;
