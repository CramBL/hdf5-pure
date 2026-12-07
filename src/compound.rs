//! Safe field-wise encoding and decoding for HDF5 compound datatypes.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem;
use core::num::NonZeroUsize;

use crate::DatatypeMemberName;
use crate::FixedPointType;
use crate::FloatingPointType;
use crate::convert::Narrow;
use crate::datatype::byte_order::DatatypeByteOrder;
use crate::datatype::layout::FloatingPointLayout;
use crate::datatype::{CompoundMember, Datatype};
use crate::error::FormatError;

/// A type that can occupy one field of an HDF5 compound value.
///
/// Implementations encode and decode the field explicitly. They must not copy
/// padding bytes or rely on the Rust memory layout of `Self`.
pub trait CompoundField: Sized {
    /// Canonical datatype used when writing this field.
    fn datatype() -> Result<Datatype, FormatError>;

    /// Appends this field's byte representation to `output` using the datatype
    /// returned by [`datatype`](Self::datatype).
    ///
    /// Built-in numeric fields write in little-endian byte order. User-defined
    /// implementations write bytes matching the size and layout defined by their
    /// associated datatype.
    fn encode_field(&self, output: &mut Vec<u8>);

    /// Decode this field from bytes described by `datatype`.
    fn decode_field(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError>;
}

/// A safely encoded HDF5 compound element.
///
/// The built-in implementations cover tuples of one through twelve numeric
/// fields. Tuple fields are named `"0"`, `"1"`, and so on in the file. The
/// tuple's Rust memory representation is never inspected.
///
/// User-defined structs can implement this trait by encoding each field
/// explicitly and decoding fields according to the offsets in the supplied
/// [`Datatype`].
///
/// It is the bound of [`with_compound_values`] and [`read_compound`], which the [compound types
/// guide](crate::_guide::compound_types) covers.
///
/// [`with_compound_values`]: crate::DatasetBuilder::with_compound_values
/// [`read_compound`]: crate::Dataset::read_compound
pub trait CompoundType: Sized {
    /// Canonical datatype used when creating a dataset for this type.
    fn datatype() -> Result<Datatype, FormatError>;

    /// Appends one compound element to `output` using the datatype returned by
    /// [`datatype`](Self::datatype).
    ///
    /// Built-in numeric tuple implementations encode each field in little-endian
    /// byte order. User-defined implementations write bytes matching the member
    /// offsets and total size defined by their associated datatype.
    fn encode(&self, output: &mut Vec<u8>);

    /// Decode one element from `bytes` using its exact on-disk datatype.
    fn decode(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError>;
}

/// Encodes `values` into their compound [`Datatype`] and packed element bytes.
///
/// # Errors
///
/// Returns errors from [`CompoundType::datatype`] or [`require_compound_size`],
/// or [`FormatError::DataSizeMismatch`] if [`CompoundType::encode`] writes a
/// different number of bytes than the datatype's element size.
pub(crate) fn encode_compound_slice<T: CompoundType>(
    values: &[T],
) -> Result<(Datatype, Vec<u8>), FormatError> {
    let datatype = T::datatype()?;
    let element_size = require_compound_size(&datatype)?.get();
    let mut raw = Vec::with_capacity(values.len().saturating_mul(element_size));
    for value in values {
        let start = raw.len();
        value.encode(&mut raw);
        let actual = raw.len() - start;
        if actual != element_size {
            return Err(FormatError::DataSizeMismatch {
                expected: element_size,
                actual,
            });
        }
    }
    Ok((datatype, raw))
}

/// Decodes packed compound element bytes into a vector of `T`.
///
/// # Errors
///
/// Returns errors from [`require_compound_size`] or [`CompoundType::decode`],
/// or [`FormatError::DataSizeMismatch`] if `raw` contains an incomplete element.
pub(crate) fn decode_compound_slice<T: CompoundType>(
    datatype: &Datatype,
    raw: &[u8],
) -> Result<Vec<T>, FormatError> {
    let element_size = require_compound_size(datatype)?.get();
    if !raw.len().is_multiple_of(element_size) {
        return Err(FormatError::DataSizeMismatch {
            expected: element_size,
            actual: raw.len(),
        });
    }
    raw.chunks_exact(element_size)
        .map(|bytes| T::decode(datatype, bytes))
        .collect()
}

/// Returns the nonzero element byte size of a compound [`Datatype`].
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::Compound`],
/// [`FormatError::ValueTooLargeForPlatform`] if its size exceeds [`usize::MAX`], or
/// [`FormatError::InvalidCompoundSize`] if its size is zero.
pub(crate) fn require_compound_size(datatype: &Datatype) -> Result<NonZeroUsize, FormatError> {
    let Datatype::Compound { size, .. } = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "Compound",
            actual: "non-Compound",
        });
    };
    let element_size = size.to_usize()?;
    NonZeroUsize::new(element_size).ok_or(FormatError::InvalidCompoundSize)
}

/// A numeric scalar type that forms the components of a complex `{real, imag}` compound dataset.
///
/// Sealed to the ten built-in numeric primitives supported for complex pairs.
pub(crate) trait ComplexComponent: complex_component::Sealed + Copy {
    fn datatype() -> Datatype;

    fn append_le_bytes(self, output: &mut Vec<u8>);

    fn decode_le(bytes: &[u8]) -> Result<Self, FormatError>;
}

pub(crate) fn encode_complex_pairs<T: ComplexComponent>(data: &[(T, T)]) -> (Datatype, Vec<u8>) {
    let mut raw = Vec::with_capacity(mem::size_of_val(data));
    for &(re, im) in data {
        re.append_le_bytes(&mut raw);
        im.append_le_bytes(&mut raw);
    }
    (complex_pair_datatype::<T>(), raw)
}

fn complex_pair_datatype<T: ComplexComponent>() -> Datatype {
    let component = T::datatype();
    let width = component.type_size();
    Datatype::Compound {
        size: width * 2,
        members: vec![
            CompoundMember::new(DatatypeMemberName::from(c"real"), 0, component.clone()),
            CompoundMember::new(
                DatatypeMemberName::from(c"imag"),
                u64::from(width),
                component,
            ),
        ],
    }
}

mod complex_component {
    pub trait Sealed {}
}

macro_rules! impl_complex_component {
    ($($ty:ty => $datatype:expr),* $(,)?) => {
        $(
            impl complex_component::Sealed for $ty {}
            impl ComplexComponent for $ty {
                fn datatype() -> Datatype {
                    $datatype
                }
                fn append_le_bytes(self, output: &mut Vec<u8>) {
                    output.extend_from_slice(&self.to_le_bytes());
                }
                fn decode_le(bytes: &[u8]) -> Result<Self, FormatError> {
                    let array = bytes.try_into().map_err(|_error| FormatError::DataSizeMismatch {
                        expected: mem::size_of::<Self>(),
                        actual: bytes.len(),
                    })?;
                    Ok(Self::from_le_bytes(array))
                }
            }
        )*
    };
}

impl_complex_component! {
    f64 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    )),
    f32 => Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    )),
    i64 => Datatype::FixedPoint(FixedPointType::i64()),
    i32 => Datatype::FixedPoint(FixedPointType::i32()),
    i16 => Datatype::FixedPoint(FixedPointType::i16()),
    i8 => Datatype::FixedPoint(FixedPointType::i8()),
    u64 => Datatype::FixedPoint(FixedPointType::u64()),
    u32 => Datatype::FixedPoint(FixedPointType::u32()),
    u16 => Datatype::FixedPoint(FixedPointType::u16()),
    u8 => Datatype::FixedPoint(FixedPointType::u8()),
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
        && numeric.layout().signed() == signed
        && numeric.layout().bit_offset() == 0
        && u32::from(numeric.layout().bit_precision()) == size * 8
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
        impl CompoundField for $ty {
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
        impl CompoundField for $ty {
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
    let Datatype::Compound { size, members } = datatype else {
        return Err(FormatError::TypeMismatch {
            expected: "Compound",
            actual: "non-Compound",
        });
    };
    require_bytes(bytes, size_to_usize(*size)?)?;
    Ok((members, *size))
}

fn reported_compound_size(bytes: &[u8]) -> u32 {
    u32::try_from(bytes.len()).unwrap_or(u32::MAX)
}

fn decode_named<T: CompoundField>(
    members: &[CompoundMember],
    bytes: &[u8],
    name: &str,
) -> Result<T, FormatError> {
    let member = members
        .iter()
        .find(|member| member.name.as_bytes() == name.as_bytes())
        .ok_or_else(|| FormatError::CompoundFieldMissing(String::from(name)))?;
    let out_of_bounds = || FormatError::CompoundFieldOutOfBounds {
        name: member.name.clone(),
        offset: member.byte_offset,
        field_size: member.datatype.type_size(),
        compound_size: reported_compound_size(bytes),
    };
    let start = usize::try_from(member.byte_offset).map_err(|_error| out_of_bounds())?;
    let end = start
        .checked_add(size_to_usize(member.datatype.type_size())?)
        .ok_or_else(out_of_bounds)?;
    let field_bytes = bytes.get(start..end).ok_or_else(out_of_bounds)?;
    T::decode_field(&member.datatype, field_bytes).map_err(|error| {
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
        impl<$($type: CompoundField),+> CompoundType for ($($type,)+) {
            fn datatype() -> Result<Datatype, FormatError> {
                let mut offset = 0u64;
                let mut members = Vec::new();
                $(
                    let datatype = $type::datatype()?;
                    members.push(CompoundMember::new(DatatypeMemberName::new(stringify!($index))?, offset, datatype.clone()));
                    offset += u64::from(datatype.type_size());
                )+
                let size = u32::try_from(offset).map_err(|_error| {
                    FormatError::ValueTooLargeForRepresentation {
                        value: offset,
                        target: "u32",
                    }
                })?;
                Ok(Datatype::Compound {
                    size,
                    members,
                })
            }

            fn encode(&self, output: &mut Vec<u8>) {
                $(self.$index.encode_field(output);)+
            }

            fn decode(datatype: &Datatype, bytes: &[u8]) -> Result<Self, FormatError> {
                let (members, _) = compound_parts(datatype, bytes)?;
                Ok(($(decode_named::<$type>(members, bytes, stringify!($index))?,)+))
            }
        }

        impl<$($type: CompoundField),+> CompoundField for ($($type,)+) {
            fn datatype() -> Result<Datatype, FormatError> {
                <Self as CompoundType>::datatype()
            }

            fn encode_field(&self, output: &mut Vec<u8>) {
                <Self as CompoundType>::encode(self, output);
            }

            fn decode_field(
                datatype: &Datatype,
                bytes: &[u8],
            ) -> Result<Self, FormatError> {
                <Self as CompoundType>::decode(datatype, bytes)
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

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::mem;

    use crate::FixedPointType;
    use crate::compound::{self, ComplexComponent, CompoundType};
    use crate::datatype::Datatype;
    use crate::error::FormatError;

    #[test]
    fn encode_and_decode_slice_round_trip_tuples() {
        let values: Vec<(i8, u64, f32)> = vec![(-5, 42, 1.5), (127, u64::MAX, -0.25)];
        let (datatype, raw) = compound::encode_compound_slice(&values).unwrap();
        assert_eq!(datatype.type_size(), 13);
        assert_eq!(raw.len(), 26);
        let decoded: Vec<(i8, u64, f32)> =
            compound::decode_compound_slice(&datatype, &raw).unwrap();
        assert_eq!(decoded, values);

        let empty: Vec<(i32, f64)> = Vec::new();
        let (empty_dt, empty_raw) = compound::encode_compound_slice(&empty).unwrap();
        assert!(empty_raw.is_empty());
        assert_eq!(
            compound::decode_compound_slice::<(i32, f64)>(&empty_dt, &empty_raw).unwrap(),
            empty
        );
    }

    #[test]
    fn encode_slice_rejects_non_compound_and_zero_size_datatypes() {
        struct NonCompound;
        impl CompoundType for NonCompound {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FixedPoint(FixedPointType::i32()))
            }
            fn encode(&self, _output: &mut Vec<u8>) {}
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        struct ZeroSizeCompound;
        impl CompoundType for ZeroSizeCompound {
            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::Compound {
                    size: 0,
                    members: Vec::new(),
                })
            }
            fn encode(&self, _output: &mut Vec<u8>) {}
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        assert_eq!(
            compound::encode_compound_slice(&[NonCompound]).unwrap_err(),
            FormatError::TypeMismatch {
                expected: "Compound",
                actual: "non-Compound",
            }
        );
        assert_eq!(
            compound::encode_compound_slice(&[ZeroSizeCompound]).unwrap_err(),
            FormatError::InvalidCompoundSize
        );
    }

    #[test]
    fn encode_slice_rejects_element_length_mismatch() {
        struct ShortEncoder;
        impl CompoundType for ShortEncoder {
            fn datatype() -> Result<Datatype, FormatError> {
                <(i32, i32)>::datatype()
            }
            fn encode(&self, output: &mut Vec<u8>) {
                output.extend_from_slice(&[1, 2, 3]);
            }
            fn decode(_datatype: &Datatype, _bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(Self)
            }
        }

        assert_eq!(
            compound::encode_compound_slice(&[ShortEncoder]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 8,
                actual: 3,
            }
        );
    }

    #[test]
    fn decode_slice_rejects_invalid_datatype_and_misaligned_bytes() {
        assert_eq!(
            compound::decode_compound_slice::<(i32,)>(
                &Datatype::FixedPoint(FixedPointType::i32()),
                &[0; 4],
            )
            .unwrap_err(),
            FormatError::TypeMismatch {
                expected: "Compound",
                actual: "non-Compound",
            }
        );

        let zero_compound = Datatype::Compound {
            size: 0,
            members: Vec::new(),
        };
        assert_eq!(
            compound::decode_compound_slice::<(i32,)>(&zero_compound, &[]).unwrap_err(),
            FormatError::InvalidCompoundSize
        );

        let datatype = <(i32, i16)>::datatype().unwrap();
        assert_eq!(
            compound::decode_compound_slice::<(i32, i16)>(&datatype, &[0; 7]).unwrap_err(),
            FormatError::DataSizeMismatch {
                expected: 6,
                actual: 7,
            }
        );
    }

    fn assert_complex_encoding<T>(pairs: &[(T, T)], expected_bytes: &[u8])
    where
        T: ComplexComponent,
    {
        let width = mem::size_of::<T>();
        let (datatype, raw) = compound::encode_complex_pairs(pairs);
        assert_eq!(datatype, super::complex_pair_datatype::<T>());
        let Datatype::Compound { size, members } = &datatype else {
            panic!("expected compound datatype, got {datatype:?}");
        };
        assert_eq!(*size, (width * 2) as u32);
        assert_eq!(members.len(), 2);
        assert_eq!(members[0].name.as_bytes(), b"real");
        assert_eq!(members[0].byte_offset, 0);
        assert_eq!(members[0].datatype, T::datatype());
        assert_eq!(members[1].name.as_bytes(), b"imag");
        assert_eq!(members[1].byte_offset, width as u64);
        assert_eq!(members[1].datatype, T::datatype());
        assert_eq!(raw, expected_bytes);
    }

    #[test]
    fn encode_complex_pairs_builds_real_imag_compound_and_le_bytes() {
        assert_complex_encoding::<f64>(&[], &[]);
        assert_complex_encoding(
            &[(1.5f64, -2.5f64), (0.0, 3.25)],
            &[
                1.5f64.to_le_bytes(),
                (-2.5f64).to_le_bytes(),
                0.0f64.to_le_bytes(),
                3.25f64.to_le_bytes(),
            ]
            .concat(),
        );
        assert_complex_encoding(
            &[(1.0f32, -0.5f32)],
            &[1.0f32.to_le_bytes(), (-0.5f32).to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-1i64, 2i64)],
            &[(-1i64).to_le_bytes(), 2i64.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-3i32, 4i32)],
            &[(-3i32).to_le_bytes(), 4i32.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(-5i16, 6i16)],
            &[(-5i16).to_le_bytes(), 6i16.to_le_bytes()].concat(),
        );
        assert_complex_encoding(&[(-7i8, 8i8)], &[(-7i8).to_le_bytes()[0], 8]);
        assert_complex_encoding(
            &[(9u64, 10u64)],
            &[9u64.to_le_bytes(), 10u64.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(11u32, 12u32)],
            &[11u32.to_le_bytes(), 12u32.to_le_bytes()].concat(),
        );
        assert_complex_encoding(
            &[(13u16, 14u16)],
            &[13u16.to_le_bytes(), 14u16.to_le_bytes()].concat(),
        );
        assert_complex_encoding(&[(15u8, 16u8)], &[15, 16]);
    }
}
