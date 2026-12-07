//! Stored-value decoders for numeric and fixed-length string buffers.

use alloc::string::String;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::num::NonZeroUsize;

use crate::data_read::primitive::{self, FromEndianBytes, H5Conversion, NumericReadTarget};
use crate::datatype::byte_order::FixedWidthByteOrder;
use crate::datatype::layout::StandardWidth;
use crate::datatype::{Datatype, NumericDecodePlan, NumericEncoding};
use crate::error::FormatError;

/// Decodes raw bytes into `f64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_f64(raw: &[u8], datatype: &Datatype) -> Result<Vec<f64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(raw)
}

/// Decodes raw bytes into `u64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_u64(src: &[u8], datatype: &Datatype) -> Result<Vec<u64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_u32(src: &[u8], datatype: &Datatype) -> Result<Vec<u32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u16` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_u16(src: &[u8], datatype: &Datatype) -> Result<Vec<u16>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u8` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_u8(src: &[u8], datatype: &Datatype) -> Result<Vec<u8>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `f32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_f32(src: &[u8], datatype: &Datatype) -> Result<Vec<f32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_i64(raw: &[u8], datatype: &Datatype) -> Result<Vec<i64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(raw)
}

/// Decodes raw bytes into `i32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_i32(src: &[u8], datatype: &Datatype) -> Result<Vec<i32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i16` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_i16(src: &[u8], datatype: &Datatype) -> Result<Vec<i16>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i8` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub(crate) fn read_as_i8(src: &[u8], datatype: &Datatype) -> Result<Vec<i8>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes fixed-length strings from raw bytes.
///
/// # Errors
///
/// Returns [`FormatError::TypeMismatch`] if `datatype` is not [`Datatype::String`],
/// [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds `usize::MAX`,
/// or [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
pub(crate) fn read_as_strings(src: &[u8], datatype: &Datatype) -> Result<Vec<String>, FormatError> {
    match datatype {
        Datatype::String { size, padding, .. } => {
            let Ok(size_usize) = usize::try_from(*size) else {
                return Err(FormatError::ValueTooLargeForPlatform {
                    value: u64::from(*size),
                    target: "usize",
                });
            };
            let Some(elem_size) = NonZeroUsize::new(size_usize) else {
                return Ok(Vec::new());
            };
            if !src.len().is_multiple_of(elem_size.get()) {
                return Err(FormatError::DataSizeMismatch {
                    expected: 0,
                    actual: src.len(),
                });
            }
            let mut result = Vec::with_capacity(src.len() / elem_size);
            for chunk in src.chunks_exact(elem_size.get()) {
                result.push(decode_fixed_string(chunk, padding));
            }
            Ok(result)
        }
        _ => Err(FormatError::TypeMismatch {
            expected: "String",
            actual: crate::datatype::datatype_class_name(datatype),
        }),
    }
}

pub(crate) fn decode_fixed_string(
    bytes: &[u8],
    padding: &crate::datatype::StringPadding,
) -> String {
    let end = match padding {
        crate::datatype::StringPadding::NullTerminate => {
            bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())
        }
        crate::datatype::StringPadding::NullPad => {
            bytes.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1)
        }
        crate::datatype::StringPadding::SpacePad => {
            bytes.iter().rposition(|&b| b != b' ').map_or(0, |p| p + 1)
        }
    };
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// A supported numeric source encoding paired with its destination type.
///
/// The caller can decode several buffers with the same parsed source encoding.
pub(crate) struct NumericDecoder<T> {
    plan: NumericDecodePlan,
    target: PhantomData<fn() -> T>,
}

impl<T: NumericReadTarget> NumericDecoder<T> {
    /// Parses the source encoding and element width for conversion to `T`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TypeMismatch`] if the datatype or its enumeration base is not numeric.
    /// Returns [`FormatError::NumericElementTooWide`] if the element size exceeds eight bytes, or
    /// [`FormatError::ValueTooLargeForPlatform`] if it exceeds the target's [`usize`] range.
    /// Returns [`FormatError::UnsupportedFloatingPointLayout`] if the floating-point encoding is
    /// not IEEE 754 binary32 or binary64 with the matching element size.
    /// Returns [`FormatError::UnsupportedVaxByteOrder`] if the byte order is VAX.
    pub(crate) fn parse(datatype: &Datatype) -> Result<Self, FormatError> {
        Ok(Self {
            plan: NumericDecodePlan::try_from(datatype)?,
            target: PhantomData,
        })
    }

    /// Borrows exactly one source element for conversion to `T`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if the byte length of `src` differs from
    /// the source element width.
    pub(crate) fn scalar<'a>(&'a self, src: &'a [u8]) -> Result<NumericScalar<'a, T>, FormatError> {
        let expected = self.plan.element_size();
        if src.len() != expected {
            return Err(FormatError::DataSizeMismatch {
                expected,
                actual: src.len(),
            });
        }
        Ok(NumericScalar { decoder: self, src })
    }

    /// Converts whole source elements into a new vector.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    pub(crate) fn decode(&self, src: &[u8]) -> Result<Vec<T>, FormatError> {
        let mut dst = Vec::new();
        self.append(src, &mut dst)?;
        Ok(dst)
    }

    /// Appends converted source elements, preserving the existing values in `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
    /// On error, `dst` is unchanged.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    pub(crate) fn append(&self, src: &[u8], dst: &mut Vec<T>) -> Result<(), FormatError> {
        let element_size = self.plan.element_size();
        if !src.len().is_multiple_of(element_size) {
            return Err(FormatError::DataSizeMismatch {
                expected: src.len() - src.len() % element_size,
                actual: src.len(),
            });
        }
        self.convert(src, dst)
    }

    /// Selects the source primitive and its conversion for `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `src` contains an incomplete fixed-width
    /// element, or if its byte length differs from the source width for a scalar destination.
    ///
    /// # Panics
    ///
    /// Panics if a vector destination's new capacity exceeds [`isize::MAX`] bytes.
    fn convert<O: NumericOutput<T>>(&self, src: &[u8], output: O) -> Result<O::Value, FormatError> {
        match self.plan.encoding() {
            NumericEncoding::FixedPoint(layout) if layout.signed() => output.fixed_point(
                src,
                self.plan.element_size(),
                |bytes| layout.read_signed(bytes),
                T::I64Conversion::default(),
            ),
            NumericEncoding::FixedPoint(layout) => output.fixed_point(
                src,
                self.plan.element_size(),
                |bytes| layout.read_unsigned(bytes),
                T::U64Conversion::default(),
            ),
            NumericEncoding::Float32(order) => {
                output.fixed_width::<4, f32, T::F32Conversion>(src, order)
            }
            NumericEncoding::Float64(order) => {
                output.fixed_width::<8, f64, T::F64Conversion>(src, order)
            }
            NumericEncoding::StandardFixedPoint { signed, layout } => {
                match (signed, layout.width) {
                    (true, StandardWidth::OneByte) => {
                        output.fixed_width::<1, i8, T::I8Conversion>(src, layout.order)
                    }
                    (true, StandardWidth::TwoBytes) => {
                        output.fixed_width::<2, i16, T::I16Conversion>(src, layout.order)
                    }
                    (true, StandardWidth::FourBytes) => {
                        output.fixed_width::<4, i32, T::I32Conversion>(src, layout.order)
                    }
                    (true, StandardWidth::EightBytes) => {
                        output.fixed_width::<8, i64, T::I64Conversion>(src, layout.order)
                    }
                    (false, StandardWidth::OneByte) => {
                        output.fixed_width::<1, u8, T::U8Conversion>(src, layout.order)
                    }
                    (false, StandardWidth::TwoBytes) => {
                        output.fixed_width::<2, u16, T::U16Conversion>(src, layout.order)
                    }
                    (false, StandardWidth::FourBytes) => {
                        output.fixed_width::<4, u32, T::U32Conversion>(src, layout.order)
                    }
                    (false, StandardWidth::EightBytes) => {
                        output.fixed_width::<8, u64, T::U64Conversion>(src, layout.order)
                    }
                }
            }
        }
    }
}

/// One source element paired with its numeric decoder.
///
/// The source byte length equals the element width of the parsed [`NumericDecoder`].
pub(crate) struct NumericScalar<'a, T> {
    decoder: &'a NumericDecoder<T>,
    src: &'a [u8],
}

impl<T: NumericReadTarget> NumericScalar<'_, T> {
    /// Converts the source element to the decoder's destination type.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if a fixed-width conversion receives a
    /// byte slice of a different width.
    pub(crate) fn decode(self) -> Result<T, FormatError> {
        self.decoder.convert(self.src, ScalarOutput)
    }
}

trait NumericOutput<T> {
    type Value;

    fn fixed_width<const W: usize, S: FromEndianBytes<W>, C: H5Conversion<S, T> + Default>(
        self,
        src: &[u8],
        order: FixedWidthByteOrder,
    ) -> Result<Self::Value, FormatError>;

    fn fixed_point<S>(
        self,
        src: &[u8],
        element_size: usize,
        read: impl Fn(&[u8]) -> Result<S, FormatError>,
        conversion: impl H5Conversion<S, T>,
    ) -> Result<Self::Value, FormatError>;
}

impl<T> NumericOutput<T> for &mut Vec<T> {
    type Value = ();

    fn fixed_width<const W: usize, S: FromEndianBytes<W>, C: H5Conversion<S, T> + Default>(
        self,
        src: &[u8],
        order: FixedWidthByteOrder,
    ) -> Result<(), FormatError> {
        primitive::decode_fixed_width_into::<W, S, T, C>(src, order, C::default(), self)
    }

    fn fixed_point<S>(
        self,
        src: &[u8],
        element_size: usize,
        read: impl Fn(&[u8]) -> Result<S, FormatError>,
        conversion: impl H5Conversion<S, T>,
    ) -> Result<(), FormatError> {
        self.reserve(src.len() / element_size);
        for bytes in src.chunks_exact(element_size) {
            self.push(conversion.convert(read(bytes)?));
        }
        Ok(())
    }
}

struct ScalarOutput;

impl<T> NumericOutput<T> for ScalarOutput {
    type Value = T;

    fn fixed_width<const W: usize, S: FromEndianBytes<W>, C: H5Conversion<S, T> + Default>(
        self,
        src: &[u8],
        order: FixedWidthByteOrder,
    ) -> Result<T, FormatError> {
        let bytes = src
            .try_into()
            .map_err(|_error| FormatError::DataSizeMismatch {
                expected: W,
                actual: src.len(),
            })?;
        Ok(C::default().convert(match order {
            FixedWidthByteOrder::LittleEndian => S::from_le_slice(bytes),
            FixedWidthByteOrder::BigEndian => S::from_be_slice(bytes),
        }))
    }

    fn fixed_point<S>(
        self,
        src: &[u8],
        _element_size: usize,
        read: impl Fn(&[u8]) -> Result<S, FormatError>,
        conversion: impl H5Conversion<S, T>,
    ) -> Result<T, FormatError> {
        Ok(conversion.convert(read(src)?))
    }
}
