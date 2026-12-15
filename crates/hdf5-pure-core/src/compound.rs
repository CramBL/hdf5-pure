//! Safe field-wise encoding and decoding for HDF5 compound datatypes.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::datatype::byte_order::DatatypeByteOrder;
use crate::datatype::compound::CompoundType;
use crate::datatype::compound_member::CompoundMember;
use crate::datatype::definition::Datatype;
use crate::datatype::layout::{FixedPointType, FloatingPointLayout, FloatingPointType};
use crate::datatype::member_name::DatatypeMemberName;
use crate::error::FormatError;

/// A type that can occupy one field of an HDF5 compound value.
///
/// Built-in implementations cover the ten fixed-width numeric primitives
/// (`i8` through `i64`, `u8` through `u64`, `f32`, and `f64`) and tuples of one
/// through twelve [`H5CompoundField`] types. Implementations encode and decode the
/// field explicitly. They must not copy padding bytes or rely on the Rust
/// memory layout of `Self`.
pub trait H5CompoundField: Sized {
    /// Returns the canonical datatype used when writing this field.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the field datatype cannot be constructed.
    fn datatype() -> Result<Datatype, FormatError>;

    /// Appends this field's byte representation to `output` using the datatype
    /// returned by [`datatype`](Self::datatype).
    ///
    /// Built-in numeric implementations encode in little-endian byte order.
    /// User-defined implementations write bytes matching the size and layout
    /// defined by their associated datatype.
    fn encode_field(&self, output: &mut Vec<u8>);

    /// Decodes this field from bytes described by `datatype`.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` or `bytes` do not match `Self`.
    fn decode_field(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError>;
}

/// A safely encoded HDF5 compound element.
///
/// Built-in implementations cover tuples of one through twelve [`H5CompoundField`]
/// types, with fields named `"0"`, `"1"`, and so on in the file. The tuple's
/// Rust memory representation is never inspected.
///
/// User-defined structs can implement this trait by encoding each field
/// explicitly and decoding fields according to the offsets in the supplied
/// [`Datatype`].
pub trait H5Compound: Sized {
    /// Returns the canonical datatype used when creating a dataset for this type.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the compound datatype cannot be constructed.
    fn datatype() -> Result<Datatype, FormatError>;

    /// Appends one compound element to `output` using the datatype returned by
    /// [`datatype`](Self::datatype).
    ///
    /// Built-in tuple implementations encode each field with
    /// [`H5CompoundField::encode_field`]. User-defined implementations write
    /// bytes matching the member offsets and total size defined by their
    /// associated datatype.
    fn encode(&self, output: &mut Vec<u8>);

    /// Decodes one element from `bytes` using its exact on-disk datatype.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` or `bytes` do not match `Self`.
    fn decode(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError>;
}

fn require_bytes(bytes: &[u8], size: usize) -> Result<&[u8], FormatError> {
    if bytes.len() != size {
        return Err(FormatError::DataSizeMismatch {
            expected: size,
            actual: bytes.len(),
        });
    }
    Ok(bytes)
}

fn integer_order(
    datatype: &Datatype,
    size: u32,
    signed: bool,
    name: &str,
) -> Result<DatatypeByteOrder, FormatError> {
    if let Datatype::FixedPoint(numeric) = datatype
        && numeric.size().get() == size
        && numeric.signed() == signed
        && numeric.layout().bit_offset() == 0
        && u32::from(numeric.layout().bit_precision().get()) == size * 8
    {
        return Ok(numeric.byte_order());
    }
    Err(FormatError::CompoundFieldTypeMismatch(String::from(name)))
}

fn float_order(
    datatype: &Datatype,
    size: u32,
    name: &str,
) -> Result<DatatypeByteOrder, FormatError> {
    if let Datatype::FloatingPoint(numeric) = datatype
        && numeric.size().get() == size
        && matches!(
            (size, numeric.with_padding(false, false, false).layout()),
            (4, FloatingPointLayout::IEEE754_BINARY32) | (8, FloatingPointLayout::IEEE754_BINARY64)
        )
    {
        return Ok(numeric.byte_order());
    }
    Err(FormatError::CompoundFieldTypeMismatch(String::from(name)))
}

fn ordered<const N: usize>(bytes: &[u8], order: DatatypeByteOrder) -> Result<[u8; N], FormatError> {
    let bytes = require_bytes(bytes, N)?;
    let mut array = [0u8; N];
    array.copy_from_slice(bytes);
    match order {
        DatatypeByteOrder::LittleEndian => Ok(array),
        DatatypeByteOrder::BigEndian => {
            array.reverse();
            Ok(array)
        }
        DatatypeByteOrder::Vax => Err(FormatError::InvalidByteOrder(2)),
    }
}

macro_rules! impl_integer_field {
    ($ty:ty, $ctor:ident, $size:expr, $signed:expr) => {
        impl H5CompoundField for $ty {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FixedPoint(FixedPointType::$ctor()))
            }

            fn encode_field(&self, output: &mut Vec<u8>) {
                output.extend_from_slice(&self.to_le_bytes());
            }

            fn decode_field(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError> {
                let order = integer_order(datatype, $size, $signed, "")?;
                Ok(<$ty>::from_le_bytes(ordered(bytes, order)?))
            }
        }
    };
}

impl_integer_field!(i8, i8, 1, true);
impl_integer_field!(i16, i16, 2, true);
impl_integer_field!(i32, i32, 4, true);
impl_integer_field!(i64, i64, 8, true);
impl_integer_field!(u8, u8, 1, false);
impl_integer_field!(u16, u16, 2, false);
impl_integer_field!(u32, u32, 4, false);
impl_integer_field!(u64, u64, 8, false);

macro_rules! impl_float_field {
    ($ty:ty, $ctor:ident, $size:expr) => {
        impl H5CompoundField for $ty {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FloatingPoint(FloatingPointType::$ctor(
                    DatatypeByteOrder::LittleEndian,
                )))
            }

            fn encode_field(&self, output: &mut Vec<u8>) {
                output.extend_from_slice(&self.to_le_bytes());
            }

            fn decode_field(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError> {
                let order = float_order(datatype, $size, "")?;
                Ok(<$ty>::from_le_bytes(ordered(bytes, order)?))
            }
        }
    };
}

impl_float_field!(f32, ieee754_binary32, 4);
impl_float_field!(f64, ieee754_binary64, 8);

fn size_to_usize(size: u32) -> Result<usize, FormatError> {
    usize::try_from(size).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value: u64::from(size),
        target: "usize",
    })
}

fn compound_parts<'a>(
    datatype: &'a Datatype,
    bytes: &[u8],
) -> Result<(&'a [CompoundMember], u32), FormatError> {
    let Datatype::Compound(compound) = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "Compound",
            actual: "non-Compound",
        });
    };
    let size = compound.size().get();
    require_bytes(bytes, size_to_usize(size)?)?;
    Ok((compound.members(), size))
}

fn reported_compound_size(bytes: &[u8]) -> u32 {
    u32::try_from(bytes.len()).unwrap_or(u32::MAX)
}

fn decode_named<T: H5CompoundField>(
    members: &[CompoundMember],
    bytes: &[u8],
    name: &str,
) -> Result<T, FormatError> {
    let member = members
        .iter()
        .find(|member| member.name().as_bytes() == name.as_bytes())
        .ok_or_else(|| FormatError::CompoundFieldMissing(String::from(name)))?;
    let field_size = member
        .datatype()
        .fixed_size()
        .ok_or_else(|| FormatError::CompoundFieldTypeMismatch(String::from(name)))?
        .get();
    let out_of_bounds = || FormatError::CompoundFieldOutOfBounds {
        name: member.name().clone(),
        offset: member.byte_offset(),
        field_size,
        compound_size: reported_compound_size(bytes),
    };
    let start = usize::try_from(member.byte_offset()).map_err(|_error| out_of_bounds())?;
    let end = start
        .checked_add(size_to_usize(field_size)?)
        .ok_or_else(out_of_bounds)?;
    let field_bytes = bytes.get(start..end).ok_or_else(out_of_bounds)?;
    T::decode_field(member.datatype(), field_bytes).map_err(|error| {
        if let FormatError::CompoundFieldTypeMismatch(inner) = error {
            let path = if inner.is_empty() {
                String::from(name)
            } else {
                format!("{name}.{inner}")
            };
            FormatError::CompoundFieldTypeMismatch(path)
        } else {
            error
        }
    })
}

macro_rules! impl_compound_tuple {
    ($($type:ident:$index:tt),+) => {
        impl<$($type: H5CompoundField),+> H5Compound for ($($type,)+) {
            fn datatype() -> Result<Datatype, FormatError> {
                let mut offset = 0u64;
                let mut members = Vec::new();
                $(
                    let datatype = $type::datatype()?;
                    let field_size = datatype
                        .fixed_size()
                        .ok_or_else(|| {
                            FormatError::CompoundFieldTypeMismatch(String::from(stringify!($index)))
                        })?
                        .get();
                    members.push(CompoundMember::new(
                        DatatypeMemberName::new(stringify!($index))?,
                        offset,
                        datatype,
                    ));
                    offset += u64::from(field_size);
                )+
                let size = u32::try_from(offset).map_err(|_error| {
                    FormatError::ValueTooLargeForRepresentation {
                        value: offset,
                        target: "u32",
                    }
                })?;
                let size = NonZeroU32::new(size).ok_or(FormatError::InvalidCompoundSize)?;
                Ok(Datatype::Compound(CompoundType::new(size, members)?))
            }

            fn encode(&self, output: &mut Vec<u8>) {
                $(self.$index.encode_field(output);)+
            }

            fn decode(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError> {
                let (members, _) = compound_parts(datatype, bytes)?;
                Ok(($(decode_named::<$type>(members, bytes, stringify!($index))?,)+))
            }
        }

        impl<$($type: H5CompoundField),+> H5CompoundField for ($($type,)+) {
            fn datatype() -> Result<Datatype, FormatError> {
                <Self as H5Compound>::datatype()
            }

            fn encode_field(&self, output: &mut Vec<u8>) {
                <Self as H5Compound>::encode(self, output);
            }

            fn decode_field(
                datatype: &Datatype,
                bytes: &[u8],
            ) -> Result<Self, FormatError> {
                <Self as H5Compound>::decode(datatype, bytes)
            }
        }
    };
}

impl_compound_tuple!(A:0);
impl_compound_tuple!(A:0, B:1);
impl_compound_tuple!(A:0, B:1, C:2);
impl_compound_tuple!(A:0, B:1, C:2, D:3);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10);
impl_compound_tuple!(A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11);
