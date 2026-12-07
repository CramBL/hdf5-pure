//! Encoding of [`AttrValue`] and fixed-width strings into stored HDF5 payloads.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::{
    AttrValue, CharacterSet, Datatype, DatatypeByteOrder, FixedPointType, FloatingPointType,
    FormatError, StringPadding, VariableLengthType,
};
use hdf5_pure_format::__private::{Dataspace, Narrow};

use crate::fixed_string;
use crate::primitive_bytes::PrimitiveBytes;
use crate::vl_data;

/// An encoded attribute payload together with its datatype and dataspace.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedAttrValue {
    pub datatype: Datatype,
    pub dataspace: Dataspace,
    pub raw_data: Vec<u8>,
}

/// Encodes an [`AttrValue`] into its datatype, dataspace, and raw element bytes.
///
/// For variable-length string variants, encodes placeholder global-heap
/// descriptors via [`vl_data::vl_string_reference_bytes`] for the writer
/// to patch after placing the heap collections.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length
/// string exceeds [`u32::MAX`] bytes, or [`FormatError::Internal`] if `value`
/// is an unsupported [`AttrValue`] variant.
pub fn encode_attr_value(value: &AttrValue) -> Result<EncodedAttrValue, FormatError> {
    Ok(match value {
        AttrValue::F32(v) => numeric_scalar_value(make_f32_type(), &v.to_le_bytes()),
        AttrValue::F32Array(a) => numeric_array_value(make_f32_type(), a)?,
        AttrValue::F64(v) => numeric_scalar_value(make_f64_type(), &v.to_le_bytes()),
        AttrValue::F64Array(a) => numeric_array_value(make_f64_type(), a)?,
        AttrValue::I8(v) => {
            numeric_scalar_value(Datatype::FixedPoint(FixedPointType::i8()), &v.to_le_bytes())
        }
        AttrValue::I8Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::i8()), a)?
        }
        AttrValue::I16(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::i16()),
            &v.to_le_bytes(),
        ),
        AttrValue::I16Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::i16()), a)?
        }
        AttrValue::I32(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::i32()),
            &v.to_le_bytes(),
        ),
        AttrValue::I32Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::i32()), a)?
        }
        AttrValue::I64(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::i64()),
            &v.to_le_bytes(),
        ),
        AttrValue::I64Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::i64()), a)?
        }
        AttrValue::U8(v) => {
            numeric_scalar_value(Datatype::FixedPoint(FixedPointType::u8()), &v.to_le_bytes())
        }
        AttrValue::U8Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::u8()), a)?
        }
        AttrValue::U16(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::u16()),
            &v.to_le_bytes(),
        ),
        AttrValue::U16Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::u16()), a)?
        }
        AttrValue::U32(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::u32()),
            &v.to_le_bytes(),
        ),
        AttrValue::U32Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::u32()), a)?
        }
        AttrValue::U64(v) => numeric_scalar_value(
            Datatype::FixedPoint(FixedPointType::u64()),
            &v.to_le_bytes(),
        ),
        AttrValue::U64Array(a) => {
            numeric_array_value(Datatype::FixedPoint(FixedPointType::u64()), a)?
        }
        AttrValue::String(s) => encode_fixed_string_scalar(s, None, CharacterSet::Utf8),
        AttrValue::StringSized { value, width, .. } => {
            encode_fixed_string_scalar(value, Some(*width), CharacterSet::Utf8)
        }
        AttrValue::StringArray(arr) => fixed_string_array_value(arr, None, CharacterSet::Utf8)?,
        AttrValue::StringArraySized { values, width, .. } => {
            fixed_string_array_value(values, Some(*width), CharacterSet::Utf8)?
        }
        AttrValue::AsciiString(s) => encode_fixed_string_scalar(s, None, CharacterSet::Ascii),
        AttrValue::AsciiStringSized { value, width, .. } => {
            encode_fixed_string_scalar(value, Some(*width), CharacterSet::Ascii)
        }
        AttrValue::AsciiStringArray(arr) => {
            fixed_string_array_value(arr, None, CharacterSet::Ascii)?
        }
        AttrValue::AsciiStringArraySized { values, width, .. } => {
            fixed_string_array_value(values, Some(*width), CharacterSet::Ascii)?
        }
        AttrValue::VarLenAsciiCharArray(values) => {
            vlen_string_array_value(values, make_vlen_ascii_char_sequence_type())?
        }
        AttrValue::VarLenString(value) => vlen_string_scalar_value(value, CharacterSet::Utf8)?,
        AttrValue::VarLenAsciiString(value) => {
            vlen_string_scalar_value(value, CharacterSet::Ascii)?
        }
        AttrValue::VarLenStringArray(values) => {
            vlen_string_array_value(values, make_vlen_string_type(CharacterSet::Utf8))?
        }
        AttrValue::VarLenAsciiStringArray(values) => {
            vlen_string_array_value(values, make_vlen_string_type(CharacterSet::Ascii))?
        }
        _ => {
            return Err(FormatError::Internal(
                "unsupported attribute value variant".into(),
            ));
        }
    })
}

/// Encodes a fixed-width string with a scalar dataspace.
///
/// Pads to at least `width` bytes when provided, widening to
/// [`fixed_string::derived_string_width`] if `value` is longer.
pub fn encode_fixed_string_scalar(
    value: &str,
    width: Option<NonZeroU32>,
    charset: CharacterSet,
) -> EncodedAttrValue {
    fixed_string_value(
        core::slice::from_ref(&value),
        width,
        charset,
        Dataspace::scalar(),
    )
}

/// Encodes `values` as NUL-padded fixed-width strings with their HDF5 string [`Datatype`].
///
/// # Errors
///
/// Returns [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
pub fn encode_fixed_string_values<S: AsRef<str>>(
    values: &[S],
    width: NonZeroU32,
    charset: CharacterSet,
) -> Result<(Datatype, Vec<u8>), FormatError> {
    core_private::checked_fixed_width(values, width.get())?;
    let raw = pad_fixed_strings(values, width).0;
    let datatype = Datatype::String {
        size: width.get(),
        padding: StringPadding::NullPad,
        charset,
    };
    Ok((datatype, raw))
}

fn make_f32_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
        DatatypeByteOrder::LittleEndian,
    ))
}

fn make_f64_type() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    ))
}

fn make_vlen_string_type(charset: CharacterSet) -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        charset,
    ))
}

fn numeric_scalar_value(datatype: Datatype, raw_data: &[u8]) -> EncodedAttrValue {
    EncodedAttrValue {
        datatype,
        dataspace: Dataspace::scalar(),
        raw_data: raw_data.to_vec(),
    }
}

fn numeric_array_value<T: PrimitiveBytes>(
    datatype: Datatype,
    values: &[T],
) -> Result<EncodedAttrValue, FormatError> {
    let mut raw_data = Vec::with_capacity(core::mem::size_of_val(values));
    T::append_le(values, &mut raw_data);
    Ok(EncodedAttrValue {
        datatype,
        dataspace: Dataspace::simple(vec![values.len().to_u64()], None)?,
        raw_data,
    })
}

fn fixed_string_value<S: AsRef<str>>(
    values: &[S],
    width: Option<NonZeroU32>,
    charset: CharacterSet,
    dataspace: Dataspace,
) -> EncodedAttrValue {
    let (raw_data, width) = pad_fixed_strings(values, width.unwrap_or(NonZeroU32::MIN));
    EncodedAttrValue {
        datatype: Datatype::String {
            size: width.get(),
            padding: StringPadding::NullPad,
            charset,
        },
        dataspace,
        raw_data,
    }
}

fn fixed_string_array_value<S: AsRef<str>>(
    values: &[S],
    width: Option<NonZeroU32>,
    charset: CharacterSet,
) -> Result<EncodedAttrValue, FormatError> {
    let dataspace = Dataspace::simple(vec![values.len().to_u64()], None)?;
    Ok(fixed_string_value(values, width, charset, dataspace))
}

/// Returns the datatype for a variable-length sequence of one-byte ASCII strings.
fn make_vlen_ascii_char_sequence_type() -> Datatype {
    Datatype::VariableLength(VariableLengthType::sequence(Datatype::String {
        size: 1,
        padding: StringPadding::NullTerminate,
        charset: CharacterSet::Ascii,
    }))
}

fn vlen_string_value(
    strings: &[String],
    datatype: Datatype,
    dataspace: Dataspace,
) -> Result<EncodedAttrValue, FormatError> {
    Ok(EncodedAttrValue {
        datatype,
        dataspace,
        raw_data: vl_data::vl_string_reference_bytes(strings)?,
    })
}

fn vlen_string_scalar_value(
    value: &String,
    charset: CharacterSet,
) -> Result<EncodedAttrValue, FormatError> {
    vlen_string_value(
        core::slice::from_ref(value),
        make_vlen_string_type(charset),
        Dataspace::scalar(),
    )
}

fn vlen_string_array_value(
    values: &[String],
    datatype: Datatype,
) -> Result<EncodedAttrValue, FormatError> {
    vlen_string_value(
        values,
        datatype,
        Dataspace::simple(vec![values.len().to_u64()], None)?,
    )
}

/// Pads every element with trailing NUL bytes to the larger of `min_width` and
/// [`fixed_string::derived_string_width`], returning the packed bytes and chosen width.
fn pad_fixed_strings<S: AsRef<str>>(values: &[S], min_width: NonZeroU32) -> (Vec<u8>, NonZeroU32) {
    let width = min_width.max(fixed_string::derived_string_width(values));
    let width_bytes = width.get() as usize;
    let mut raw = Vec::with_capacity(values.len().saturating_mul(width_bytes));
    for value in values {
        let bytes = value.as_ref().as_bytes();
        let bytes = &bytes[..bytes.len().min(width_bytes)];
        raw.extend_from_slice(bytes);
        raw.resize(raw.len() + (width_bytes - bytes.len()), 0);
    }
    (raw, width)
}
