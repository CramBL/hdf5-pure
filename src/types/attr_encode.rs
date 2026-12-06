//! Encoding of [`AttrValue`] and fixed-width strings into stored HDF5 payloads.

use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_data::__private::PrimitiveBytes;

use crate::VariableLengthType;
use crate::dataspace::Dataspace;
use crate::datatype::{CharacterSet, Datatype, StringPadding};
use crate::error::FormatError;
use crate::type_builders::{self, AttrValue};

/// An encoded attribute payload together with its datatype and dataspace.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EncodedAttrValue {
    pub(crate) datatype: Datatype,
    pub(crate) dataspace: Dataspace,
    pub(crate) raw_data: Vec<u8>,
}

/// Encodes an [`AttrValue`] into its datatype, dataspace, and raw element bytes.
///
/// For variable-length string variants, encodes placeholder global-heap
/// descriptors via [`type_builders::vl_string_reference_bytes`] for the writer
/// to patch after placing the heap collections.
///
/// # Errors
///
/// Returns [`FormatError::ValueTooLargeForRepresentation`] if a variable-length
/// string exceeds [`u32::MAX`] bytes.
pub(crate) fn encode_attr_value(value: &AttrValue) -> Result<EncodedAttrValue, FormatError> {
    Ok(match value {
        AttrValue::F32(v) => numeric_scalar_value(type_builders::make_f32_type(), &v.to_le_bytes()),
        AttrValue::F32Array(a) => numeric_array_value(type_builders::make_f32_type(), a)?,
        AttrValue::F64(v) => numeric_scalar_value(type_builders::make_f64_type(), &v.to_le_bytes()),
        AttrValue::F64Array(a) => numeric_array_value(type_builders::make_f64_type(), a)?,
        AttrValue::I8(v) => numeric_scalar_value(type_builders::make_i8_type(), &v.to_le_bytes()),
        AttrValue::I8Array(a) => numeric_array_value(type_builders::make_i8_type(), a)?,
        AttrValue::I16(v) => numeric_scalar_value(type_builders::make_i16_type(), &v.to_le_bytes()),
        AttrValue::I16Array(a) => numeric_array_value(type_builders::make_i16_type(), a)?,
        AttrValue::I32(v) => numeric_scalar_value(type_builders::make_i32_type(), &v.to_le_bytes()),
        AttrValue::I32Array(a) => numeric_array_value(type_builders::make_i32_type(), a)?,
        AttrValue::I64(v) => numeric_scalar_value(type_builders::make_i64_type(), &v.to_le_bytes()),
        AttrValue::I64Array(a) => numeric_array_value(type_builders::make_i64_type(), a)?,
        AttrValue::U8(v) => numeric_scalar_value(type_builders::make_u8_type(), &v.to_le_bytes()),
        AttrValue::U8Array(a) => numeric_array_value(type_builders::make_u8_type(), a)?,
        AttrValue::U16(v) => numeric_scalar_value(type_builders::make_u16_type(), &v.to_le_bytes()),
        AttrValue::U16Array(a) => numeric_array_value(type_builders::make_u16_type(), a)?,
        AttrValue::U32(v) => numeric_scalar_value(type_builders::make_u32_type(), &v.to_le_bytes()),
        AttrValue::U32Array(a) => numeric_array_value(type_builders::make_u32_type(), a)?,
        AttrValue::U64(v) => numeric_scalar_value(type_builders::make_u64_type(), &v.to_le_bytes()),
        AttrValue::U64Array(a) => numeric_array_value(type_builders::make_u64_type(), a)?,
        AttrValue::String(s) => encode_fixed_string_scalar(s, None, CharacterSet::Utf8),
        AttrValue::StringSized { value, width } => {
            encode_fixed_string_scalar(value, Some(*width), CharacterSet::Utf8)
        }
        AttrValue::StringArray(arr) => fixed_string_array_value(arr, None, CharacterSet::Utf8)?,
        AttrValue::StringArraySized { values, width } => {
            fixed_string_array_value(values, Some(*width), CharacterSet::Utf8)?
        }
        AttrValue::AsciiString(s) => encode_fixed_string_scalar(s, None, CharacterSet::Ascii),
        AttrValue::AsciiStringSized { value, width } => {
            encode_fixed_string_scalar(value, Some(*width), CharacterSet::Ascii)
        }
        AttrValue::AsciiStringArray(arr) => {
            fixed_string_array_value(arr, None, CharacterSet::Ascii)?
        }
        AttrValue::AsciiStringArraySized { values, width } => {
            fixed_string_array_value(values, Some(*width), CharacterSet::Ascii)?
        }
        AttrValue::VarLenAsciiCharArray(values) => {
            vlen_string_array_value(values, make_matlab_vlen_ascii_type())?
        }
        AttrValue::VarLenString(value) => vlen_string_scalar_value(value, CharacterSet::Utf8)?,
        AttrValue::VarLenAsciiString(value) => {
            vlen_string_scalar_value(value, CharacterSet::Ascii)?
        }
        AttrValue::VarLenStringArray(values) => vlen_string_array_value(
            values,
            type_builders::make_vlen_string_type(CharacterSet::Utf8),
        )?,
        AttrValue::VarLenAsciiStringArray(values) => vlen_string_array_value(
            values,
            type_builders::make_vlen_string_type(CharacterSet::Ascii),
        )?,
    })
}

/// Encodes a fixed-width string with a scalar dataspace.
///
/// Pads to at least `width` bytes when provided, widening to
/// [`derived_string_width`] if `value` is longer.
pub(crate) fn encode_fixed_string_scalar(
    value: &str,
    width: Option<NonZeroU32>,
    charset: CharacterSet,
) -> EncodedAttrValue {
    fixed_string_value(
        core::slice::from_ref(&value),
        width,
        charset,
        type_builders::scalar_ds(),
    )
}

/// Validates a caller-supplied fixed-string byte width against `values`.
///
/// # Errors
///
/// Returns [`FormatError::ZeroFixedStringWidth`] if `width` is zero, or
/// [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
pub(crate) fn checked_fixed_width<S: AsRef<str>>(
    values: &[S],
    width: u32,
) -> Result<NonZeroU32, FormatError> {
    let width = NonZeroU32::new(width).ok_or(FormatError::ZeroFixedStringWidth)?;
    check_fixed_width(values, width)?;
    Ok(width)
}

/// Returns the byte width derived from `values`, at least 1 byte.
pub(crate) fn derived_string_width<S: AsRef<str>>(values: &[S]) -> NonZeroU32 {
    fixed_string_size(values.iter().map(|s| s.as_ref().len()).max().unwrap_or(0))
}

/// Encodes `values` as NUL-padded fixed-width strings with their HDF5 string [`Datatype`].
///
/// # Errors
///
/// Returns [`FormatError::FixedStringTooLong`] if any element exceeds `width` bytes.
pub(crate) fn encode_fixed_string_values<S: AsRef<str>>(
    values: &[S],
    width: NonZeroU32,
    charset: CharacterSet,
) -> Result<(Datatype, Vec<u8>), FormatError> {
    check_fixed_width(values, width)?;
    let raw = pad_fixed_strings(values, width).0;
    let datatype = Datatype::String {
        size: width.get(),
        padding: StringPadding::NullPad,
        charset,
    };
    Ok((datatype, raw))
}

fn numeric_scalar_value(datatype: Datatype, raw_data: &[u8]) -> EncodedAttrValue {
    EncodedAttrValue {
        datatype,
        dataspace: type_builders::scalar_ds(),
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
        dataspace: type_builders::simple_1d(values.len() as u64)?,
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
    let dataspace = type_builders::simple_1d(values.len() as u64)?;
    Ok(fixed_string_value(values, width, charset, dataspace))
}

/// Constructs MATLAB's variable-length sequence of one-byte ASCII strings.
fn make_matlab_vlen_ascii_type() -> Datatype {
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
        raw_data: type_builders::vl_string_reference_bytes(strings)?,
    })
}

fn vlen_string_scalar_value(
    value: &String,
    charset: CharacterSet,
) -> Result<EncodedAttrValue, FormatError> {
    vlen_string_value(
        core::slice::from_ref(value),
        type_builders::make_vlen_string_type(charset),
        type_builders::scalar_ds(),
    )
}

fn vlen_string_array_value(
    values: &[String],
    datatype: Datatype,
) -> Result<EncodedAttrValue, FormatError> {
    vlen_string_value(
        values,
        datatype,
        type_builders::simple_1d(values.len() as u64)?,
    )
}

/// Converts a byte length to a nonzero `u32`, clamping zero to 1 and overflow to [`u32::MAX`].
fn fixed_string_size(len: usize) -> NonZeroU32 {
    NonZeroU32::new(u32::try_from(len).unwrap_or(u32::MAX)).unwrap_or(NonZeroU32::MIN)
}

fn check_fixed_width<S: AsRef<str>>(values: &[S], width: NonZeroU32) -> Result<(), FormatError> {
    for (index, value) in values.iter().enumerate() {
        let len = value.as_ref().len();
        if len > width.get() as usize {
            return Err(FormatError::FixedStringTooLong {
                index,
                len,
                width: width.get(),
            });
        }
    }
    Ok(())
}

/// Pads every element with trailing NUL bytes to the larger of `min_width` and
/// [`derived_string_width`], returning the packed bytes and chosen width.
fn pad_fixed_strings<S: AsRef<str>>(values: &[S], min_width: NonZeroU32) -> (Vec<u8>, NonZeroU32) {
    let width = min_width.max(derived_string_width(values));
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
