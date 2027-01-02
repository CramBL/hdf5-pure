//! Decoding of stored attribute bytes into [`AttrValue`].

use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::{
    AttrValue, CharacterSet, Datatype, FormatError, OffsetWidth, VariableLengthType,
    VlenStringReadOptions,
};
use hdf5_pure_format::__private::{Narrow as _, VariableLengthDescriptor};

use crate::decode;
use crate::fixed_string;
use crate::numeric::{self, SupportedFloatWidth};
use crate::vl_data::{self, CheckedVlDescriptors};

/// Distinguishes format errors from payload-resolution errors when decoding a stored attribute.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AttrValueDecodeError<E> {
    /// A format, datatype, dataspace, or descriptor-parsing error.
    Format(FormatError),
    /// An error returned by the variable-length payload resolver.
    Resolve(E),
}

impl<E> From<FormatError> for AttrValueDecodeError<E> {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

/// Result of decoding one stored attribute into an [`AttrValue`].
#[derive(Debug, PartialEq)]
pub enum DecodedAttrValue {
    /// The attribute datatype has no [`AttrValue`] representation.
    Unsupported,
    /// The decoded attribute value.
    Value(AttrValue),
}

/// Decodes raw attribute bytes into an [`AttrValue`].
///
/// Returns [`DecodedAttrValue::Unsupported`] for datatypes outside the [`AttrValue`] variants,
/// including fixed-point types wider than 8 bytes and floating-point layouts other than 4-byte
/// IEEE 754 binary32 and 8-byte IEEE 754 binary64. For variable-length string attributes, parses
/// the descriptors with `offset_width` and passes non-empty descriptor slices to
/// `resolve_vlen_payloads`.
///
/// # Errors
///
/// Returns [`AttrValueDecodeError::Format`] if `raw_data` does not match `datatype` or
/// `dataspace`, if a supported numeric layout uses VAX byte order, or if variable-length descriptor
/// parsing fails, and [`AttrValueDecodeError::Resolve`] if `resolve_vlen_payloads` returns an
/// error.
pub fn decode_stored_attr_value<E>(
    datatype: &Datatype,
    dataspace: &Dataspace,
    raw_data: &[u8],
    offset_width: OffsetWidth,
    resolve_vlen_payloads: impl FnOnce(
        &[VariableLengthDescriptor],
        &mut dyn FnMut(Option<Vec<u8>>),
    ) -> Result<(), E>,
) -> Result<DecodedAttrValue, AttrValueDecodeError<E>> {
    let scalar = dataspace.space_type() == DataspaceType::Scalar;

    Ok(DecodedAttrValue::Value(
        match numeric::effective_numeric(datatype) {
            Datatype::FixedPoint(numeric) if numeric.size().get() > 8 => {
                return Ok(DecodedAttrValue::Unsupported);
            }
            Datatype::FloatingPoint(numeric) => match numeric::supported_float_width(numeric) {
                Some(SupportedFloatWidth::Binary32) => {
                    let vals = decode::read_as_f32(raw_data, datatype)?;
                    if scalar {
                        AttrValue::F32(numeric_scalar(&vals, 4)?)
                    } else {
                        AttrValue::F32Array(vals)
                    }
                }
                Some(SupportedFloatWidth::Binary64) => {
                    let vals = decode::read_as_f64(raw_data, datatype)?;
                    if scalar {
                        AttrValue::F64(numeric_scalar(&vals, 8)?)
                    } else {
                        AttrValue::F64Array(vals)
                    }
                }
                None => return Ok(DecodedAttrValue::Unsupported),
            },
            Datatype::FixedPoint(numeric) if numeric.layout().signed() => signed_attr_value(
                decode::read_as_i64(raw_data, datatype)?,
                scalar,
                numeric.size().get(),
            )?,
            Datatype::FixedPoint(numeric) => unsigned_attr_value(
                decode::read_as_u64(raw_data, datatype)?,
                scalar,
                numeric.size().get(),
            )?,
            Datatype::String(string) => {
                let strings = fixed_string::read_as_strings(raw_data, datatype)?;
                let charset = string.charset();
                let size = string.size().get();
                if scalar {
                    decoded_fixed_string(one_or_empty(strings), size, &charset)?
                } else {
                    decoded_fixed_string_array(strings, size, &charset)?
                }
            }
            Datatype::VariableLength(kind) if vl_data::is_vlen_string_datatype(datatype) => {
                let descriptors = CheckedVlDescriptors::parse(
                    raw_data,
                    dataspace.element_count()?,
                    offset_width,
                    VlenStringReadOptions::default(),
                )?;
                let mut strings = Vec::with_capacity(descriptors.len());
                if !descriptors.as_slice().is_empty() {
                    resolve_vlen_payloads(descriptors.as_slice(), &mut |payload| {
                        strings.push(vl_data::decode_vl_string_owned(payload));
                    })
                    .map_err(AttrValueDecodeError::Resolve)?;
                }
                match (vlen_string_shape(kind), scalar) {
                    (VlenStringShape::AsciiCharSequence, true) => {
                        AttrValue::AsciiString(one_or_empty(strings))
                    }
                    (VlenStringShape::AsciiCharSequence, false) => {
                        AttrValue::VarLenAsciiCharArray(strings)
                    }
                    (VlenStringShape::Ascii, true) => {
                        AttrValue::VarLenAsciiString(one_or_empty(strings))
                    }
                    (VlenStringShape::Ascii, false) => AttrValue::VarLenAsciiStringArray(strings),
                    (VlenStringShape::Utf8, true) => AttrValue::VarLenString(one_or_empty(strings)),
                    (VlenStringShape::Utf8, false) => AttrValue::VarLenStringArray(strings),
                }
            }
            Datatype::Time(_)
            | Datatype::BitField(_)
            | Datatype::Opaque(_)
            | Datatype::Compound(_)
            | Datatype::Reference(_)
            | Datatype::Enumeration(_)
            | Datatype::VariableLength(_)
            | Datatype::Array(_)
            | Datatype::Complex(_)
            | _ => return Ok(DecodedAttrValue::Unsupported),
        },
    ))
}

fn decoded_fixed_string(
    value: String,
    width: u32,
    charset: &CharacterSet,
) -> Result<AttrValue, FormatError> {
    let ascii = *charset == CharacterSet::Ascii;
    match (
        fixed_string::declared_string_width(core::slice::from_ref(&value), width),
        ascii,
    ) {
        (Some(width), true) => AttrValue::ascii_string_sized(value, width.get()),
        (Some(width), false) => AttrValue::string_sized(value, width.get()),
        (None, true) => Ok(AttrValue::AsciiString(value)),
        (None, false) => Ok(AttrValue::String(value)),
    }
}

fn decoded_fixed_string_array(
    values: Vec<String>,
    width: u32,
    charset: &CharacterSet,
) -> Result<AttrValue, FormatError> {
    let ascii = *charset == CharacterSet::Ascii;
    match (fixed_string::declared_string_width(&values, width), ascii) {
        (Some(width), true) => AttrValue::ascii_string_array_sized(values, width.get()),
        (Some(width), false) => AttrValue::string_array_sized(values, width.get()),
        (None, true) => Ok(AttrValue::AsciiStringArray(values)),
        (None, false) => Ok(AttrValue::StringArray(values)),
    }
}

/// Returns the first element of a scalar numeric read.
///
/// # Errors
///
/// Returns [`FormatError::DataSizeMismatch`] if `values` is empty, or
/// [`FormatError::ValueTooLargeForPlatform`] if `width` does not fit in [`usize`].
fn numeric_scalar<T: Copy>(values: &[T], width: u32) -> Result<T, FormatError> {
    values
        .first()
        .copied()
        .ok_or(FormatError::DataSizeMismatch {
            expected: width.to_usize()?,
            actual: 0,
        })
}

/// Selects a signed [`AttrValue`] variant for `width`, falling back to 64-bit.
///
/// Uses the 1-, 2-, or 4-byte variant when `width` matches and every selected
/// element fits, and [`AttrValue::I64`] or [`AttrValue::I64Array`] otherwise.
///
/// # Errors
///
/// Returns the errors of [`numeric_scalar`] when `scalar` is true and `values`
/// is empty.
pub(super) fn signed_attr_value(
    values: Vec<i64>,
    scalar: bool,
    width: u32,
) -> Result<AttrValue, FormatError> {
    let narrowed = match width {
        1 => narrow_elements(&values, scalar, AttrValue::I8, AttrValue::I8Array),
        2 => narrow_elements(&values, scalar, AttrValue::I16, AttrValue::I16Array),
        4 => narrow_elements(&values, scalar, AttrValue::I32, AttrValue::I32Array),
        _ => None,
    };
    Ok(match narrowed {
        Some(value) => value,
        None if scalar => AttrValue::I64(numeric_scalar(&values, width)?),
        None => AttrValue::I64Array(values),
    })
}

/// Selects an unsigned [`AttrValue`] variant for `width`, falling back to 64-bit.
///
/// Uses the same width-matching rules as [`signed_attr_value`], falling back to
/// [`AttrValue::U64`] or [`AttrValue::U64Array`].
///
/// # Errors
///
/// Returns the errors of [`numeric_scalar`] when `scalar` is true and `values`
/// is empty.
pub(super) fn unsigned_attr_value(
    values: Vec<u64>,
    scalar: bool,
    width: u32,
) -> Result<AttrValue, FormatError> {
    let narrowed = match width {
        1 => narrow_elements(&values, scalar, AttrValue::U8, AttrValue::U8Array),
        2 => narrow_elements(&values, scalar, AttrValue::U16, AttrValue::U16Array),
        4 => narrow_elements(&values, scalar, AttrValue::U32, AttrValue::U32Array),
        _ => None,
    };
    Ok(match narrowed {
        Some(value) => value,
        None if scalar => AttrValue::U64(numeric_scalar(&values, width)?),
        None => AttrValue::U64Array(values),
    })
}

/// Converts the first element for a scalar or every element for an array,
/// returning `None` on empty scalar input or conversion failure.
fn narrow_elements<S: Copy, T: TryFrom<S>>(
    values: &[S],
    scalar: bool,
    one: fn(T) -> AttrValue,
    many: fn(Vec<T>) -> AttrValue,
) -> Option<AttrValue> {
    if scalar {
        return Some(one(T::try_from(*values.first()?).ok()?));
    }
    let narrowed: Vec<T> = values
        .iter()
        .map(|&v| T::try_from(v).ok())
        .collect::<Option<Vec<T>>>()?;
    Some(many(narrowed))
}

/// The [`AttrValue`] string shape for a variable-length string datatype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum VlenStringShape {
    /// A variable-length ASCII string (`H5T_STRING`, `STRSIZE = VAR`).
    Ascii,
    /// A variable-length sequence of one-byte ASCII strings.
    AsciiCharSequence,
    /// A variable-length UTF-8 string (`H5T_STRING`, `STRSIZE = VAR`).
    Utf8,
}

/// Classifies a variable-length datatype into its [`VlenStringShape`].
pub(super) fn vlen_string_shape(kind: &VariableLengthType) -> VlenStringShape {
    match kind {
        VariableLengthType::Sequence { .. } => VlenStringShape::AsciiCharSequence,
        VariableLengthType::String(string) => match string.charset() {
            CharacterSet::Ascii => VlenStringShape::Ascii,
            CharacterSet::Utf8 => VlenStringShape::Utf8,
        },
    }
}

/// Returns the first decoded string, or an empty string if `strings` is empty.
fn one_or_empty(strings: Vec<String>) -> String {
    strings.into_iter().next().unwrap_or_default()
}
