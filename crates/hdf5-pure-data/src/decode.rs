//! Stored-value decoders for numeric buffers.

use alloc::vec::Vec;
use core::marker::PhantomData;

use hdf5_pure_core::{Datatype, FormatError};
use hdf5_pure_format::__private::{FixedWidthByteOrder, StandardWidth};

use crate::numeric::{NumericDecodePlan, NumericEncoding};
use crate::primitive::{self, FromEndianBytes, H5Conversion, NumericReadTarget};

/// Decodes raw bytes into `f64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_f64(raw: &[u8], datatype: &Datatype) -> Result<Vec<f64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(raw)
}

/// Decodes raw bytes into `u64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_u64(src: &[u8], datatype: &Datatype) -> Result<Vec<u64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_u32(src: &[u8], datatype: &Datatype) -> Result<Vec<u32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u16` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_u16(src: &[u8], datatype: &Datatype) -> Result<Vec<u16>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `u8` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_u8(src: &[u8], datatype: &Datatype) -> Result<Vec<u8>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `f32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_f32(src: &[u8], datatype: &Datatype) -> Result<Vec<f32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i64` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_i64(raw: &[u8], datatype: &Datatype) -> Result<Vec<i64>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(raw)
}

/// Decodes raw bytes into `i32` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_i32(src: &[u8], datatype: &Datatype) -> Result<Vec<i32>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i16` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_i16(src: &[u8], datatype: &Datatype) -> Result<Vec<i16>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// Decodes raw bytes into `i8` values via [`NumericDecoder`].
///
/// # Errors
///
/// Returns the errors of [`NumericDecoder::parse`] and [`NumericDecoder::decode`].
pub fn read_as_i8(src: &[u8], datatype: &Datatype) -> Result<Vec<i8>, FormatError> {
    NumericDecoder::parse(datatype)?.decode(src)
}

/// A supported numeric source encoding paired with its destination type.
///
/// The caller can decode several buffers with the same parsed source encoding.
#[derive(Debug)]
pub struct NumericDecoder<T> {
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
    pub fn parse(datatype: &Datatype) -> Result<Self, FormatError> {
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
    pub fn scalar<'a>(&'a self, src: &'a [u8]) -> Result<NumericScalar<'a, T>, FormatError> {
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
    pub fn decode(&self, src: &[u8]) -> Result<Vec<T>, FormatError> {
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
    pub fn append(&self, src: &[u8], dst: &mut Vec<T>) -> Result<(), FormatError> {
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
#[derive(Debug)]
pub struct NumericScalar<'a, T> {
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
    pub fn decode(self) -> Result<T, FormatError> {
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
        primitive::decode_fixed_width_into::<W, S, T, C>(src, order, &C::default(), self)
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

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::{
        CharacterSet, Datatype, DatatypeByteOrder, EnumerationType, FixedPointType,
        FloatingPointLayout, FloatingPointType, FloatingPointTypeBuilder, FormatError,
        MantissaNormalization, OffsetWidth, StringPadding, VariableLengthStringType,
        VariableLengthType,
    };
    use rstest::rstest;

    use super::NumericDecoder;
    use crate::numeric::NumericDecodePlan;

    macro_rules! assert_targets {
        ($assertion:ident, $($args:expr),+) => {
            $assertion!(f64, $($args),+);
            $assertion!(f32, $($args),+);
            $assertion!(i64, $($args),+);
            $assertion!(i32, $($args),+);
            $assertion!(i16, $($args),+);
            $assertion!(i8, $($args),+);
            $assertion!(u64, $($args),+);
            $assertion!(u32, $($args),+);
            $assertion!(u16, $($args),+);
            $assertion!(u8, $($args),+);
        };
    }

    macro_rules! assert_appends {
        ($target:ty, $raw:expr, $datatype:expr, $first:expr) => {{
            let [kept, first, second] =
                [7_u8, $first, 3].map(|value| <$target>::try_from(value).unwrap());
            let mut values = vec![kept];
            let decoder = NumericDecoder::<$target>::parse($datatype).unwrap();
            decoder.append($raw, &mut values).unwrap();
            let width = NumericDecodePlan::try_from($datatype)
                .unwrap()
                .element_size();
            assert_eq!(
                decoder.scalar(&$raw[..width]).unwrap().decode().unwrap(),
                first,
            );
            assert_eq!(values, vec![kept, first, second], stringify!($target));
        }};
    }

    macro_rules! assert_rejects {
        ($target:ty, $raw:expr, $datatype:expr, $error:expr) => {{
            let kept = <$target>::try_from(7_u8).unwrap();
            let mut values = vec![kept];
            let result = NumericDecoder::<$target>::parse($datatype)
                .and_then(|decoder| decoder.append($raw, &mut values));
            assert_eq!(
                result.unwrap_err(),
                $error,
                "{}: {:?}",
                stringify!($target),
                $datatype
            );
            assert_eq!(values, vec![kept], stringify!($target));
        }};
    }

    fn fixed(
        size: u32,
        signed: bool,
        byte_order: DatatypeByteOrder,
        bit_offset: u16,
        bit_precision: u16,
    ) -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(size, byte_order, signed, bit_offset, bit_precision).unwrap(),
        )
    }

    fn maybe_enumeration(datatype: Datatype, enumeration: bool) -> Datatype {
        if !enumeration {
            return datatype;
        }
        let Datatype::FixedPoint(base) = datatype else {
            panic!("expected fixed-point base, got {datatype:?}");
        };
        Datatype::Enumeration(EnumerationType::new(base, Vec::new()).unwrap())
    }

    fn wide_int(size: u32, signed: bool, byte_order: DatatypeByteOrder) -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(
                size,
                byte_order,
                signed,
                0,
                u16::try_from(size * 8).expect("test widths fit a u16"),
            )
            .unwrap(),
        )
    }

    fn binary32_builder() -> FloatingPointTypeBuilder {
        FloatingPointType::builder()
            .size(4)
            .byte_order(DatatypeByteOrder::LittleEndian)
            .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
            .sign_location(31)
            .bit_offset(0)
            .bit_precision(32)
            .exponent_location(23)
            .exponent_size(8)
            .mantissa_location(0)
            .mantissa_size(23)
            .exponent_bias(127)
    }

    fn binary64_builder() -> FloatingPointTypeBuilder {
        FloatingPointType::builder()
            .size(8)
            .byte_order(DatatypeByteOrder::LittleEndian)
            .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
            .sign_location(63)
            .bit_offset(0)
            .bit_precision(64)
            .exponent_location(52)
            .exponent_size(11)
            .mantissa_location(0)
            .mantissa_size(52)
            .exponent_bias(1023)
    }

    fn wide_float() -> Datatype {
        Datatype::FloatingPoint(
            FloatingPointType::builder()
                .size(16)
                .byte_order(DatatypeByteOrder::LittleEndian)
                .mantissa_normalization(MantissaNormalization::LeadingOne)
                .sign_location(79)
                .bit_offset(0)
                .bit_precision(80)
                .exponent_location(64)
                .exponent_size(15)
                .mantissa_location(0)
                .mantissa_size(64)
                .exponent_bias(16383)
                .build()
                .unwrap(),
        )
    }

    type Reader = (
        &'static str,
        fn(&[u8], &Datatype) -> Result<(), FormatError>,
    );

    const READERS: [Reader; 8] = [
        ("i64", |raw, dt| super::read_as_i64(raw, dt).map(|_| ())),
        ("u64", |raw, dt| super::read_as_u64(raw, dt).map(|_| ())),
        ("i32", |raw, dt| super::read_as_i32(raw, dt).map(|_| ())),
        ("u32", |raw, dt| super::read_as_u32(raw, dt).map(|_| ())),
        ("i16", |raw, dt| super::read_as_i16(raw, dt).map(|_| ())),
        ("u16", |raw, dt| super::read_as_u16(raw, dt).map(|_| ())),
        ("f64", |raw, dt| super::read_as_f64(raw, dt).map(|_| ())),
        ("f32", |raw, dt| super::read_as_f32(raw, dt).map(|_| ())),
    ];

    #[rstest]
    fn reads_unsigned_offset_nibble_as_f64(#[values(false, true)] enumeration: bool) {
        let datatype = fixed(1, false, DatatypeByteOrder::LittleEndian, 4, 4);
        let datatype = maybe_enumeration(datatype, enumeration);
        assert_eq!(super::read_as_f64(&[0xB0], &datatype).unwrap(), vec![11.0]);
    }

    #[rstest]
    #[case::one_byte(1, 0, 8)]
    #[case::two_bytes(2, 0, 16)]
    #[case::three_bytes(3, 0, 24)]
    #[case::four_bytes(4, 0, 32)]
    #[case::five_bytes(5, 0, 40)]
    #[case::six_bytes(6, 0, 48)]
    #[case::seven_bytes(7, 0, 56)]
    #[case::eight_bytes(8, 0, 64)]
    #[case::offset_nibble(1, 4, 4)]
    #[case::offset_byte(2, 4, 8)]
    #[case::high_nibble(8, 60, 4)]
    fn appends_every_fixed_point_element(
        #[case] size: u32,
        #[case] offset: u16,
        #[case] precision: u16,
        #[values(false, true)] signed: bool,
        #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
        order: DatatypeByteOrder,
        #[values(false, true)] enumeration: bool,
    ) {
        let datatype =
            maybe_enumeration(fixed(size, signed, order, offset, precision), enumeration);
        let first = if signed && precision == 4 { 3 } else { 11 };
        let raw = [first << offset, 3u64 << offset]
            .into_iter()
            .flat_map(|word| {
                let bytes = match order {
                    DatatypeByteOrder::LittleEndian => word.to_le_bytes(),
                    DatatypeByteOrder::BigEndian => word.to_be_bytes(),
                    DatatypeByteOrder::Vax => panic!("test case uses an unsupported byte order"),
                };
                match order {
                    DatatypeByteOrder::LittleEndian => bytes[..size as usize].to_vec(),
                    DatatypeByteOrder::BigEndian => bytes[8 - size as usize..].to_vec(),
                    DatatypeByteOrder::Vax => panic!("test case uses an unsupported byte order"),
                }
            })
            .collect::<Vec<_>>();
        if first == 3 {
            assert_targets!(assert_appends, &raw, &datatype, 3);
        } else {
            assert_targets!(assert_appends, &raw, &datatype, 11);
        }
    }

    #[rstest]
    #[case::binary32(4, FloatingPointLayout::IEEE754_BINARY32)]
    #[case::binary64(8, FloatingPointLayout::IEEE754_BINARY64)]
    fn appends_every_ieee_element(
        #[case] size: u32,
        #[case] layout: FloatingPointLayout,
        #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
        order: DatatypeByteOrder,
    ) {
        let datatype =
            Datatype::FloatingPoint(FloatingPointType::from_layout(size, order, layout).unwrap());
        let raw = if size == 4 {
            [11.0f32, 3.0]
                .into_iter()
                .flat_map(|value| match order {
                    DatatypeByteOrder::LittleEndian => value.to_le_bytes(),
                    DatatypeByteOrder::BigEndian => value.to_be_bytes(),
                    DatatypeByteOrder::Vax => panic!("test case uses an unsupported byte order"),
                })
                .collect::<Vec<_>>()
        } else {
            [11.0f64, 3.0]
                .into_iter()
                .flat_map(|value| match order {
                    DatatypeByteOrder::LittleEndian => value.to_le_bytes(),
                    DatatypeByteOrder::BigEndian => value.to_be_bytes(),
                    DatatypeByteOrder::Vax => panic!("test case uses an unsupported byte order"),
                })
                .collect::<Vec<_>>()
        };
        assert_targets!(assert_appends, &raw, &datatype, 11);
    }

    #[rstest]
    #[case::bias32(binary32_builder().exponent_bias(128).build().unwrap())]
    #[case::bias64(binary64_builder().exponent_bias(1024).build().unwrap())]
    #[case::offset(binary32_builder().size(5).sign_location(32).bit_offset(1).exponent_location(24).mantissa_location(1).build().unwrap())]
    #[case::precision(binary32_builder().sign_location(30).bit_precision(31).exponent_location(22).mantissa_size(22).build().unwrap())]
    #[case::exponent_location(binary32_builder().exponent_location(22).mantissa_size(22).build().unwrap())]
    #[case::exponent_size(binary32_builder().exponent_size(7).build().unwrap())]
    #[case::mantissa_location(binary32_builder().mantissa_location(1).mantissa_size(22).build().unwrap())]
    #[case::mantissa_size(binary32_builder().mantissa_size(22).build().unwrap())]
    #[case::sign(binary32_builder().sign_location(30).exponent_size(7).build().unwrap())]
    #[case::unnormalized(binary32_builder().mantissa_normalization(MantissaNormalization::Unnormalized).build().unwrap())]
    #[case::leading_one(binary32_builder().mantissa_normalization(MantissaNormalization::LeadingOne).build().unwrap())]
    #[case::size(FloatingPointType::from_layout(5, DatatypeByteOrder::LittleEndian, FloatingPointLayout::IEEE754_BINARY32).unwrap())]
    fn rejects_unsupported_float_layouts(
        #[case] numeric: FloatingPointType,
        #[values(&[][..], &[0][..], &[0; 8][..])] raw: &[u8],
    ) {
        let datatype = Datatype::FloatingPoint(numeric);
        let error = FormatError::UnsupportedFloatingPointLayout {
            size: numeric.size().get() as usize,
            layout: numeric.layout(),
        };
        assert_targets!(assert_rejects, raw, &datatype, error);
    }

    #[rstest]
    #[case::vax_float(Datatype::FloatingPoint(FloatingPointType::from_layout(4, DatatypeByteOrder::Vax, FloatingPointLayout::IEEE754_BINARY32).unwrap()))]
    fn rejects_unsupported_byte_order(
        #[case] datatype: Datatype,
        #[values(&[][..], &[0][..], &[0; 8][..])] raw: &[u8],
    ) {
        assert_targets!(
            assert_rejects,
            raw,
            &datatype,
            FormatError::UnsupportedVaxByteOrder
        );
    }

    #[rstest]
    fn rejects_partial_elements(#[values(false, true)] floating: bool) {
        let datatype = if floating {
            Datatype::FloatingPoint(
                FloatingPointType::from_layout(
                    4,
                    DatatypeByteOrder::LittleEndian,
                    FloatingPointLayout::IEEE754_BINARY32,
                )
                .unwrap(),
            )
        } else {
            fixed(2, true, DatatypeByteOrder::LittleEndian, 4, 8)
        };
        let raw = [0; 5];
        assert_targets!(
            assert_rejects,
            &raw,
            &datatype,
            FormatError::DataSizeMismatch {
                expected: 4,
                actual: 5
            }
        );
    }

    #[rstest]
    #[case::byte_nibble(1, 4, 4, &[0xB0, 0x70])]
    #[case::three_byte_nibble(3, 4, 4, &[0xB0, 0, 0, 0x70, 0, 0])]
    #[case::high_nibble(8, 60, 4, &[0, 0, 0, 0, 0, 0, 0, 0xB0, 0, 0, 0, 0, 0, 0, 0, 0x70])]
    fn sign_extends_supported_ranges(
        #[case] size: u32,
        #[case] offset: u16,
        #[case] precision: u16,
        #[case] raw: &[u8],
        #[values(false, true)] enumeration: bool,
    ) {
        let datatype = maybe_enumeration(
            fixed(
                size,
                true,
                DatatypeByteOrder::LittleEndian,
                offset,
                precision,
            ),
            enumeration,
        );
        assert_eq!(super::read_as_i64(raw, &datatype).unwrap(), vec![-5, 7]);
        assert_eq!(super::read_as_i8(raw, &datatype).unwrap(), [-5, 7]);
        assert_eq!(super::read_as_u8(raw, &datatype).unwrap(), [0, 7]);
        assert_eq!(super::read_as_f64(raw, &datatype).unwrap(), vec![-5.0, 7.0]);
        assert_eq!(super::read_as_f32(raw, &datatype).unwrap(), vec![-5.0, 7.0]);
    }

    #[rstest]
    fn decodes_ieee_binary32_with_each_padding_value(
        #[values(false, true)] low_padding: bool,
        #[values(false, true)] high_padding: bool,
        #[values(false, true)] internal_padding: bool,
    ) {
        let datatype = Datatype::FloatingPoint(
            FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian).with_padding(
                low_padding,
                high_padding,
                internal_padding,
            ),
        );
        assert_eq!(
            super::read_as_f64(&1.5f32.to_le_bytes(), &datatype).unwrap(),
            [1.5],
        );
    }

    #[rstest]
    #[case::empty(&[])]
    #[case::nonempty(b"text")]
    fn rejects_nonnumeric_element_conversion(#[case] raw: &[u8]) {
        let datatype = Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ));
        assert_targets!(
            assert_rejects,
            raw,
            &datatype,
            FormatError::TypeMismatch {
                expected: "numeric",
                actual: "string"
            }
        );
    }

    #[rstest]
    #[case::empty(&[])]
    #[case::partial(&[0])]
    #[case::extra_partial(&[0, 42, 0])]
    #[case::two_elements(&[0, 42, 0, 43])]
    fn rejects_scalar_element_count(#[case] raw: &[u8]) {
        let datatype = fixed(2, false, DatatypeByteOrder::BigEndian, 0, 16);
        let decoder = NumericDecoder::<u8>::parse(&datatype).unwrap();
        let Err(error) = decoder.scalar(raw) else {
            panic!("expected scalar size error for {raw:?}");
        };
        assert_eq!(
            error,
            FormatError::DataSizeMismatch {
                expected: 2,
                actual: raw.len()
            }
        );
    }

    #[rstest]
    #[case::negative(-300, i8::MIN, 0)]
    #[case::positive(300, i8::MAX, u8::MAX)]
    fn narrows_scalar_integer(#[case] value: i32, #[case] signed: i8, #[case] unsigned: u8) {
        let datatype = fixed(4, true, DatatypeByteOrder::BigEndian, 0, 32);
        let raw = value.to_be_bytes();
        let decoder = NumericDecoder::<i8>::parse(&datatype).unwrap();
        assert_eq!(decoder.scalar(&raw).unwrap().decode().unwrap(), signed);
        let decoder = NumericDecoder::<u8>::parse(&datatype).unwrap();
        assert_eq!(decoder.scalar(&raw).unwrap().decode().unwrap(), unsigned);
    }

    #[rstest]
    fn converts_scalar_bit_ranges(
        #[values(false, true)] enumeration: bool,
        #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
        order: DatatypeByteOrder,
    ) {
        let datatype = fixed(2, true, order, 4, 12);
        let datatype = maybe_enumeration(datatype, enumeration);
        let raw = match order {
            DatatypeByteOrder::LittleEndian => 0x02A0u16.to_le_bytes(),
            DatatypeByteOrder::BigEndian => 0x02A0u16.to_be_bytes(),
            DatatypeByteOrder::Vax => panic!("fixture requires little-endian or big-endian order"),
        };
        let decoder = NumericDecoder::<u8>::parse(&datatype).unwrap();
        assert_eq!(decoder.scalar(&raw).unwrap().decode().unwrap(), 42);
        assert_eq!(decoder.decode(&raw).unwrap(), [42]);
    }

    #[test]
    fn listed_numeric_readers_reject_sixteen_byte_elements() {
        let raw = [0xFFu8; 16];
        for dt in [
            wide_int(16, false, DatatypeByteOrder::LittleEndian),
            wide_int(16, true, DatatypeByteOrder::BigEndian),
            wide_float(),
        ] {
            for (name, read) in READERS {
                assert!(
                    matches!(
                        read(&raw, &dt),
                        Err(FormatError::NumericElementTooWide { size: 16 })
                    ),
                    "read_as_{name} accepted a {dt}"
                );
            }
        }
    }

    #[test]
    fn eight_bytes_decodes_at_full_range_and_nine_does_not() {
        let unsigned = wide_int(8, false, DatatypeByteOrder::LittleEndian);
        assert_eq!(
            super::read_as_u64(&u64::MAX.to_le_bytes(), &unsigned).unwrap(),
            vec![u64::MAX]
        );
        let signed = wide_int(8, true, DatatypeByteOrder::LittleEndian);
        assert_eq!(
            super::read_as_i64(&i64::MIN.to_le_bytes(), &signed).unwrap(),
            vec![i64::MIN]
        );

        assert!(matches!(
            super::read_as_u64(
                &[0u8; 9],
                &wide_int(9, false, DatatypeByteOrder::LittleEndian)
            ),
            Err(FormatError::NumericElementTooWide { size: 9 })
        ));
    }

    #[test]
    fn an_enumeration_over_a_wide_base_is_rejected() {
        let base = FixedPointType::new(16, DatatypeByteOrder::LittleEndian, false, 0, 128).unwrap();
        let dt = Datatype::Enumeration(EnumerationType::new(base, Vec::new()).unwrap());
        assert!(matches!(
            super::read_as_u64(&[0xFFu8; 16], &dt),
            Err(FormatError::NumericElementTooWide { size: 16 })
        ));
    }

    #[test]
    fn a_non_numeric_datatype_is_rejected_for_its_class_not_its_width() {
        let vlen = Datatype::VariableLength(VariableLengthType::String(
            VariableLengthStringType::with_base_type(
                StringPadding::NullTerminate,
                CharacterSet::Ascii,
                wide_int(1, false, DatatypeByteOrder::LittleEndian),
            )
            .unwrap(),
        ));
        assert_eq!(
            vlen.stored_size(OffsetWidth::Eight).unwrap().get(),
            16,
            "the premise: it looks like a wide one"
        );
        assert_eq!(
            super::read_as_u64(&[0u8; 16], &vlen).unwrap_err(),
            FormatError::TypeMismatch {
                expected: "numeric",
                actual: "variable-length",
            }
        );
    }

    #[test]
    fn a_wide_element_is_rejected_before_its_length_is_judged() {
        let dt = wide_int(16, false, DatatypeByteOrder::LittleEndian);
        assert!(matches!(
            super::read_as_u64(&[0xFFu8; 3], &dt),
            Err(FormatError::NumericElementTooWide { size: 16 })
        ));
    }

    #[test]
    fn reads_standard_unsigned_u8_as_f32() {
        let datatype = Datatype::FixedPoint(
            FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
        );

        let values = super::read_as_f32(&[0xff], &datatype).unwrap();

        assert_eq!(values, vec![255.0]);
    }
}
