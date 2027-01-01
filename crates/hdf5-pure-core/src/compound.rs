//! Safe field-wise encoding and decoding for HDF5 compound datatypes.

use alloc::format;
use alloc::string::String;
use core::array;
use core::num::NonZeroU32;

use crate::datatype::array::ArrayType;
use crate::datatype::byte_order::DatatypeByteOrder;
use crate::datatype::compound::CompoundType;
use crate::datatype::compound_member::CompoundMember;
use crate::datatype::definition::Datatype;
use crate::datatype::layout::{FixedPointType, FloatingPointLayout, FloatingPointType};
use crate::datatype::member_name::DatatypeMemberName;
use crate::datatype::string::{CharacterSet, StringPadding, StringType};
use crate::error::FormatError;
use crate::fallible_alloc;
use crate::fixed_ascii::{FixedAscii, FixedAsciiWidth};

/// A type that can occupy one field of an HDF5 compound value.
///
/// Built-in implementations cover the ten fixed-width numeric primitives
/// (`i8` through `i64`, `u8` through `u64`, `f32`, and `f64`), [`FixedAscii`],
/// fixed-size arrays `[T; N]` of [`H5CompoundField`] elements, and tuples of
/// one through twelve [`H5CompoundField`] types. Implementations encode and
/// decode the field explicitly. They must not copy padding bytes or rely on
/// the Rust memory layout of `Self`.
pub trait H5CompoundField: Sized {
    /// Per-datatype state constructed once by [`field_decoder`](Self::field_decoder) and reused
    /// across elements.
    type Decoder;

    /// Returns the canonical datatype used when writing this field.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the field datatype cannot be constructed.
    fn datatype() -> Result<Datatype, FormatError>;

    /// Validates `datatype` and builds a decoder for this field.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` is incompatible with `Self` or uses an unsupported
    /// representation.
    fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError>;

    /// Returns the byte length written by [`encode_field`](Self::encode_field).
    ///
    /// The default implementation reads [`Datatype::fixed_size`] from [`datatype`](Self::datatype).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::CompoundFieldTypeMismatch`] if the datatype has no fixed size,
    /// [`FormatError::ValueTooLargeForPlatform`] if the byte size exceeds `usize::MAX`, or
    /// propagates errors from [`datatype`](Self::datatype).
    fn encoded_size() -> Result<usize, FormatError> {
        let size = Self::datatype()?
            .fixed_size()
            .ok_or_else(|| FormatError::CompoundFieldTypeMismatch(String::new()))?
            .get();
        size_to_usize(size)
    }

    /// Writes this field's byte representation into `output` using the datatype
    /// returned by [`datatype`](Self::datatype).
    ///
    /// Built-in numeric implementations encode in little-endian byte order.
    /// User-defined implementations write bytes matching the size and layout
    /// defined by their associated datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `output.len()` differs from the field's
    /// encoded byte size, or another [`FormatError`] if encoding the field fails.
    fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError>;

    /// Decodes this field from `bytes` using `decoder`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the expected field
    /// size, or another [`FormatError`] if `bytes` cannot be decoded into `Self`.
    fn decode_field(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError>;
}

/// A safely encoded HDF5 compound element.
///
/// Built-in implementations cover tuples of one through twelve [`H5CompoundField`]
/// types, with fields named `"0"`, `"1"`, and so on in the file. The tuple's
/// Rust memory representation is never inspected.
///
/// User-defined structs can implement this trait by encoding each field
/// explicitly in [`encode`](Self::encode), validating and resolving member
/// offsets from the supplied [`CompoundType`] in [`decoder`](Self::decoder),
/// and decoding each element in [`decode`](Self::decode).
pub trait H5Compound: Sized {
    /// Per-datatype state constructed once by [`decoder`](Self::decoder) and reused across
    /// elements.
    type Decoder;

    /// Returns the canonical datatype used when creating a dataset for this type.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if the compound datatype cannot be constructed.
    fn datatype() -> Result<CompoundType, FormatError>;

    /// Validates `datatype` and builds a decoder for this compound type.
    ///
    /// # Errors
    ///
    /// Returns a [`FormatError`] if `datatype` is missing a required field, has an incompatible
    /// member type, or places a member outside the compound byte size.
    fn decoder(datatype: &CompoundType) -> Result<Self::Decoder, FormatError>;

    /// Writes one compound element into `output` using the datatype returned by
    /// [`datatype`](Self::datatype).
    ///
    /// Built-in tuple implementations encode each field with
    /// [`H5CompoundField::encode_field`]. User-defined implementations write
    /// bytes matching the member offsets and total size defined by their
    /// associated datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `output.len()` differs from the datatype's
    /// element size, or another [`FormatError`] if encoding a field fails.
    fn encode(&self, output: &mut [u8]) -> Result<(), FormatError>;

    /// Decodes one compound element from `bytes` using `decoder`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the expected
    /// element size, or another [`FormatError`] if decoding a field fails.
    fn decode(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError>;
}

#[expect(
    unnameable_types,
    reason = "callers obtain this decoder through `<T as H5CompoundField>::Decoder` and never name it directly"
)]
#[derive(Clone, Copy, Debug)]
pub struct NumericFieldDecoder {
    byte_order: PrimitiveByteOrder,
}

#[derive(Clone, Copy, Debug)]
enum PrimitiveByteOrder {
    LittleEndian,
    BigEndian,
}

#[expect(
    unnameable_types,
    reason = "callers obtain this decoder through `<FixedAscii<N> as H5CompoundField>::Decoder` and never name it directly"
)]
#[derive(Clone, Copy, Debug)]
pub struct FixedAsciiFieldDecoder<const N: usize> {
    width: FixedAsciiWidth<N>,
    padding: StringPadding,
}

#[expect(
    unnameable_types,
    reason = "callers obtain this decoder through `<[T; N] as H5CompoundField>::Decoder` and never name it directly"
)]
#[derive(Clone, Debug)]
pub struct ArrayFieldDecoder<D, const N: usize> {
    element_decoder: D,
    element_size: usize,
    total_size: usize,
}

#[expect(
    unnameable_types,
    reason = "callers obtain this decoder through `<T as H5Compound>::Decoder` and never name it directly"
)]
#[derive(Clone, Debug)]
pub struct TupleCompoundDecoder<F> {
    size: usize,
    fields: F,
}

#[expect(
    unnameable_types,
    reason = "this type is an internal component of `TupleCompoundDecoder` and is never named directly"
)]
#[derive(Clone, Debug)]
pub struct TupleFieldDecoder<D> {
    start: usize,
    end: usize,
    decoder: D,
}

macro_rules! impl_integer_field {
    ($ty:ty, $ctor:ident, $size:expr, $signed:expr) => {
        impl H5CompoundField for $ty {
            type Decoder = NumericFieldDecoder;

            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FixedPoint(FixedPointType::$ctor()))
            }

            fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
                Ok(NumericFieldDecoder {
                    byte_order: integer_order(datatype, $size, $signed)?,
                })
            }

            fn encoded_size() -> Result<usize, FormatError> {
                Ok($size)
            }

            fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError> {
                encode_fixed_bytes(self.to_le_bytes(), output)
            }

            fn decode_field(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(<$ty>::from_le_bytes(decode_ordered(
                    bytes,
                    decoder.byte_order,
                )?))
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
            type Decoder = NumericFieldDecoder;

            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::FloatingPoint(FloatingPointType::$ctor(
                    DatatypeByteOrder::LittleEndian,
                )))
            }

            fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
                Ok(NumericFieldDecoder {
                    byte_order: float_order(datatype, $size)?,
                })
            }

            fn encoded_size() -> Result<usize, FormatError> {
                Ok($size)
            }

            fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError> {
                encode_fixed_bytes(self.to_le_bytes(), output)
            }

            fn decode_field(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
                Ok(<$ty>::from_le_bytes(decode_ordered(
                    bytes,
                    decoder.byte_order,
                )?))
            }
        }
    };
}

impl_float_field!(f32, ieee754_binary32, 4);
impl_float_field!(f64, ieee754_binary64, 8);

impl<const N: usize> H5CompoundField for FixedAscii<N> {
    type Decoder = FixedAsciiFieldDecoder<N>;

    fn datatype() -> Result<Datatype, FormatError> {
        let width = FixedAsciiWidth::<N>::parse()?;
        Ok(Datatype::String(StringType::new(
            width.get(),
            StringPadding::NullPad,
            CharacterSet::Ascii,
        )))
    }

    fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
        let width = FixedAsciiWidth::<N>::parse()?;
        let Datatype::String(string) = datatype else {
            return Err(FormatError::CompoundFieldTypeMismatch(String::new()));
        };
        if string.charset() != CharacterSet::Ascii || string.size() != width.get() {
            return Err(FormatError::CompoundFieldTypeMismatch(String::new()));
        }
        Ok(FixedAsciiFieldDecoder {
            width,
            padding: string.padding(),
        })
    }

    fn encoded_size() -> Result<usize, FormatError> {
        let _width = FixedAsciiWidth::<N>::parse()?;
        Ok(N)
    }

    fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError> {
        if output.len() != N {
            return Err(FormatError::DataSizeMismatch {
                expected: N,
                actual: output.len(),
            });
        }
        output.copy_from_slice(self.as_bytes());
        Ok(())
    }

    fn decode_field(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
        let bytes = require_bytes(bytes, N)?;
        match decoder.padding {
            StringPadding::NullPad => decoder.width.decode_scalar(bytes),
            StringPadding::NullTerminate => {
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                Self::new(bytes.get(..end).unwrap_or(bytes))
            }
            StringPadding::SpacePad => {
                let end = bytes
                    .iter()
                    .rposition(|&b| b != b' ')
                    .map_or(0, |index| index + 1);
                Self::new(bytes.get(..end).unwrap_or(bytes))
            }
        }
    }
}

impl<T: H5CompoundField, const N: usize> H5CompoundField for [T; N] {
    type Decoder = ArrayFieldDecoder<T::Decoder, N>;

    fn datatype() -> Result<Datatype, FormatError> {
        let len = array_len::<N>()?;
        Ok(Datatype::Array(ArrayType::new(
            T::datatype()?,
            fallible_alloc::vec_from_array([len.get()])?,
        )?))
    }

    fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
        let len = array_len::<N>()?;
        let Datatype::Array(array) = datatype else {
            return Err(FormatError::CompoundFieldTypeMismatch(String::new()));
        };
        if array.dimensions() != [len.get()] {
            return Err(FormatError::CompoundFieldTypeMismatch(String::new()));
        }
        let element_size = array
            .base_type()
            .fixed_size()
            .ok_or_else(|| FormatError::CompoundFieldTypeMismatch(String::new()))?
            .get();
        let element_size = size_to_usize(element_size)?;
        let total_size = datatype
            .fixed_size()
            .ok_or_else(|| FormatError::CompoundFieldTypeMismatch(String::new()))?
            .get();
        let total_size = size_to_usize(total_size)?;
        let element_decoder = T::field_decoder(array.base_type())?;
        Ok(ArrayFieldDecoder {
            element_decoder,
            element_size,
            total_size,
        })
    }

    fn encoded_size() -> Result<usize, FormatError> {
        let _len = array_len::<N>()?;
        let element_size = T::encoded_size()?;
        element_size
            .checked_mul(N)
            .ok_or_else(|| FormatError::ValueTooLargeForPlatform {
                value: (element_size as u64).saturating_mul(N as u64),
                target: "usize",
            })
    }

    fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError> {
        let _len = array_len::<N>()?;
        let element_size = T::encoded_size()?;
        let total_size =
            element_size
                .checked_mul(N)
                .ok_or_else(|| FormatError::ValueTooLargeForPlatform {
                    value: (element_size as u64).saturating_mul(N as u64),
                    target: "usize",
                })?;
        if output.len() != total_size {
            return Err(FormatError::DataSizeMismatch {
                expected: total_size,
                actual: output.len(),
            });
        }
        if element_size == 0 {
            return Err(FormatError::ZeroSizedDatatype { class: ARRAY_CLASS });
        }
        for (value, slot) in self.iter().zip(output.chunks_exact_mut(element_size)) {
            value.encode_field(slot)?;
        }
        Ok(())
    }

    fn decode_field(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
        let bytes = require_bytes(bytes, decoder.total_size)?;
        let mut slots: [Option<T>; N] = array::from_fn(|_| None);
        for (slot, chunk) in slots
            .iter_mut()
            .zip(bytes.chunks_exact(decoder.element_size))
        {
            *slot = Some(T::decode_field(&decoder.element_decoder, chunk)?);
        }
        Ok(collect_decoded_array(slots))
    }
}

macro_rules! impl_compound_tuple {
    ($($type:ident:$index:tt),+) => {
        impl<$($type: H5CompoundField),+> H5Compound for ($($type,)+) {
            type Decoder = TupleCompoundDecoder<($(TupleFieldDecoder<$type::Decoder>,)+)>;

            fn datatype() -> Result<CompoundType, FormatError> {
                let mut offset = 0u64;
                let mut members =
                    fallible_alloc::vec_with_exact_capacity([$(stringify!($index)),+].len())?;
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
                CompoundType::new(size, members)
            }

            fn decoder(datatype: &CompoundType) -> Result<Self::Decoder, FormatError> {
                let compound_size = datatype.size().get();
                let size = size_to_usize(compound_size)?;
                let members = datatype.members();
                let fields = ($(
                    build_field_decoder::<$type>(members, compound_size, stringify!($index))?,
                )+);
                Ok(TupleCompoundDecoder { size, fields })
            }

            fn encode(&self, output: &mut [u8]) -> Result<(), FormatError> {
                let mut total = 0usize;
                let sizes = ($(
                    {
                        let size = field_byte_size::<$type>(stringify!($index))?;
                        total = total.checked_add(size).ok_or(FormatError::ValueTooLargeForPlatform {
                            value: (total as u64).saturating_add(size as u64),
                            target: "usize",
                        })?;
                        size
                    },
                )+);
                if output.len() != total {
                    return Err(FormatError::DataSizeMismatch {
                        expected: total,
                        actual: output.len(),
                    });
                }
                let mut rest = output;
                $(
                    let Some((field_out, remaining)) = rest.split_at_mut_checked(sizes.$index) else {
                        return Err(FormatError::DataSizeMismatch {
                            expected: total,
                            actual: 0,
                        });
                    };
                    self.$index.encode_field(field_out)?;
                    rest = remaining;
                )+
                if !rest.is_empty() {
                    return Err(FormatError::DataSizeMismatch {
                        expected: total,
                        actual: total.saturating_add(rest.len()),
                    });
                }
                Ok(())
            }

            fn decode(decoder: &Self::Decoder, bytes: &[u8]) -> Result<Self, FormatError> {
                require_bytes(bytes, decoder.size)?;
                Ok(($(decode_tuple_field::<$type>(&decoder.fields.$index, bytes)?,)+))
            }
        }

        impl<$($type: H5CompoundField),+> H5CompoundField for ($($type,)+) {
            type Decoder = <Self as H5Compound>::Decoder;

            fn datatype() -> Result<Datatype, FormatError> {
                Ok(Datatype::Compound(<Self as H5Compound>::datatype()?))
            }

            fn field_decoder(datatype: &Datatype) -> Result<Self::Decoder, FormatError> {
                let Datatype::Compound(compound) = datatype else {
                    return Err(FormatError::CompoundFieldTypeMismatch(String::new()));
                };
                <Self as H5Compound>::decoder(compound)
            }

            fn encoded_size() -> Result<usize, FormatError> {
                let mut total = 0usize;
                $(
                    let size = field_byte_size::<$type>(stringify!($index))?;
                    total = total.checked_add(size).ok_or(FormatError::ValueTooLargeForPlatform {
                        value: (total as u64).saturating_add(size as u64),
                        target: "usize",
                    })?;
                )+
                Ok(total)
            }

            fn encode_field(&self, output: &mut [u8]) -> Result<(), FormatError> {
                <Self as H5Compound>::encode(self, output)
            }

            fn decode_field(
                decoder: &Self::Decoder,
                bytes: &[u8],
            ) -> Result<Self, FormatError> {
                <Self as H5Compound>::decode(decoder, bytes)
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

fn require_bytes(bytes: &[u8], size: usize) -> Result<&[u8], FormatError> {
    if bytes.len() != size {
        return Err(FormatError::DataSizeMismatch {
            expected: size,
            actual: bytes.len(),
        });
    }
    Ok(bytes)
}

fn encode_fixed_bytes<const N: usize>(
    bytes: [u8; N],
    output: &mut [u8],
) -> Result<(), FormatError> {
    if output.len() != N {
        return Err(FormatError::DataSizeMismatch {
            expected: N,
            actual: output.len(),
        });
    }
    output.copy_from_slice(&bytes);
    Ok(())
}

fn integer_order(
    datatype: &Datatype,
    size: u32,
    signed: bool,
) -> Result<PrimitiveByteOrder, FormatError> {
    if let Datatype::FixedPoint(numeric) = datatype
        && numeric.size().get() == size
        && numeric.signed() == signed
        && numeric.layout().bit_offset() == 0
        && u32::from(numeric.layout().bit_precision().get()) == size * 8
    {
        return primitive_byte_order(numeric.byte_order());
    }
    Err(FormatError::CompoundFieldTypeMismatch(String::new()))
}

fn float_order(datatype: &Datatype, size: u32) -> Result<PrimitiveByteOrder, FormatError> {
    if let Datatype::FloatingPoint(numeric) = datatype
        && numeric.size().get() == size
        && matches!(
            (size, numeric.with_padding(false, false, false).layout()),
            (4, FloatingPointLayout::IEEE754_BINARY32) | (8, FloatingPointLayout::IEEE754_BINARY64)
        )
    {
        return primitive_byte_order(numeric.byte_order());
    }
    Err(FormatError::CompoundFieldTypeMismatch(String::new()))
}

fn primitive_byte_order(order: DatatypeByteOrder) -> Result<PrimitiveByteOrder, FormatError> {
    match order {
        DatatypeByteOrder::LittleEndian => Ok(PrimitiveByteOrder::LittleEndian),
        DatatypeByteOrder::BigEndian => Ok(PrimitiveByteOrder::BigEndian),
        DatatypeByteOrder::Vax => Err(FormatError::InvalidByteOrder(2)),
    }
}

fn decode_ordered<const N: usize>(
    bytes: &[u8],
    order: PrimitiveByteOrder,
) -> Result<[u8; N], FormatError> {
    let mut array: [u8; N] = bytes
        .try_into()
        .map_err(|_error| FormatError::DataSizeMismatch {
            expected: N,
            actual: bytes.len(),
        })?;
    if matches!(order, PrimitiveByteOrder::BigEndian) {
        array.reverse();
    }
    Ok(array)
}

fn size_to_usize(size: u32) -> Result<usize, FormatError> {
    usize::try_from(size).map_err(|_error| FormatError::ValueTooLargeForPlatform {
        value: u64::from(size),
        target: "usize",
    })
}

fn field_byte_size<T: H5CompoundField>(name: &str) -> Result<usize, FormatError> {
    T::encoded_size().map_err(|error| {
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

fn build_field_decoder<T: H5CompoundField>(
    members: &[CompoundMember],
    compound_size: u32,
    name: &str,
) -> Result<TupleFieldDecoder<T::Decoder>, FormatError> {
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
        compound_size,
    };
    let start = usize::try_from(member.byte_offset()).map_err(|_error| out_of_bounds())?;
    let end = start
        .checked_add(size_to_usize(field_size)?)
        .ok_or_else(out_of_bounds)?;
    if end > size_to_usize(compound_size)? {
        return Err(out_of_bounds());
    }
    let decoder = T::field_decoder(member.datatype()).map_err(|error| {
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
    })?;
    Ok(TupleFieldDecoder {
        start,
        end,
        decoder,
    })
}

fn decode_tuple_field<T: H5CompoundField>(
    field: &TupleFieldDecoder<T::Decoder>,
    bytes: &[u8],
) -> Result<T, FormatError> {
    let field_bytes = bytes
        .get(field.start..field.end)
        .ok_or(FormatError::DataSizeMismatch {
            expected: field.end,
            actual: bytes.len(),
        })?;
    T::decode_field(&field.decoder, field_bytes)
}

fn array_len<const N: usize>() -> Result<NonZeroU32, FormatError> {
    let len = u32::try_from(N).map_err(|_error| FormatError::ValueTooLargeForRepresentation {
        value: u64::try_from(N).unwrap_or(u64::MAX),
        target: "u32",
    })?;
    NonZeroU32::new(len).ok_or(FormatError::ZeroSizedDatatype { class: ARRAY_CLASS })
}

fn collect_decoded_array<T, const N: usize>(slots: [Option<T>; N]) -> [T; N] {
    let mut iter = slots.into_iter();
    array::from_fn(|_| {
        #[expect(
            clippy::expect_used,
            reason = "decode_field populates every slot in the N-element array before calling this helper"
        )]
        iter.next().flatten().expect("all array elements decoded")
    })
}

// "The Datatype Message" of the format specification, version 4.0, defines class 10 as Array.
const ARRAY_CLASS: u8 = 10;
