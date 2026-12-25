//! Checked numeric decode plans and fixed-point bit extraction.

use core::num::NonZeroU16;
use core::num::NonZeroU32;
use core::num::NonZeroUsize;

use hdf5_pure_core::{
    Datatype, FixedPointType, FloatingPointLayout, FloatingPointType, FormatError,
};
use hdf5_pure_format::__private::{FixedWidthByteOrder, StandardNumericLayout, StandardWidth};

/// A supported numeric encoding and its element width.
///
/// Fixed-point ranges are nonempty and fit within one to eight bytes. Floating-point encodings
/// are IEEE 754 binary32 or binary64. Byte order is little-endian or big-endian, and enumeration
/// sizes match their base types.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NumericDecodePlan {
    element_size: NumericElementSize,
    encoding: NumericEncoding,
}

impl NumericDecodePlan {
    fn fixed_point(datatype: FixedPointType) -> Result<Self, FormatError> {
        let element_size = NumericElementSize::new(datatype.size())?;
        let order = FixedWidthByteOrder::try_from(datatype.byte_order())
            .map_err(|_order| FormatError::UnsupportedVaxByteOrder)?;
        let layout = datatype.layout();
        let signed = layout.signed();
        let bit_offset = layout.bit_offset();
        let precision = layout.bit_precision();
        let width = match (element_size.get(), bit_offset, precision.get()) {
            (1, 0, 8) => Some(StandardWidth::OneByte),
            (2, 0, 16) => Some(StandardWidth::TwoBytes),
            (4, 0, 32) => Some(StandardWidth::FourBytes),
            (8, 0, 64) => Some(StandardWidth::EightBytes),
            _ => None,
        };
        let encoding = match width {
            Some(width) => NumericEncoding::StandardFixedPoint {
                signed,
                layout: StandardNumericLayout { width, order },
            },
            None => NumericEncoding::FixedPoint(FixedPointDecode {
                element_size,
                order,
                signed,
                bit_offset,
                precision,
            }),
        };
        Ok(Self {
            element_size,
            encoding,
        })
    }

    /// Returns the stored element width in bytes.
    pub(crate) const fn element_size(self) -> usize {
        self.element_size.get()
    }

    /// Returns the selected decoding representation for this datatype.
    pub(crate) const fn encoding(self) -> NumericEncoding {
        self.encoding
    }
}

impl TryFrom<&Datatype> for NumericDecodePlan {
    type Error = FormatError;

    /// Builds a decode plan for a fixed-point, floating-point, or enumeration datatype.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NumericElementTooWide`] if the element width exceeds 8 bytes,
    /// [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds `usize::MAX`,
    /// [`FormatError::UnsupportedVaxByteOrder`] if the datatype uses VAX byte order,
    /// [`FormatError::UnsupportedFloatingPointLayout`] if a floating-point layout is neither
    /// IEEE 754 binary32 nor binary64, or [`FormatError::TypeMismatch`] for any other datatype.
    fn try_from(datatype: &Datatype) -> Result<Self, Self::Error> {
        let element_datatype = effective_numeric(datatype);
        match element_datatype {
            Datatype::FixedPoint(numeric) => Self::fixed_point(*numeric),
            Datatype::FloatingPoint(numeric) => {
                let element_size = NumericElementSize::new(numeric.size())?;
                let order = FixedWidthByteOrder::try_from(numeric.byte_order())
                    .map_err(|_order| FormatError::UnsupportedVaxByteOrder)?;
                let encoding = match supported_float_width(numeric) {
                    Some(SupportedFloatWidth::Binary32) => NumericEncoding::Float32(order),
                    Some(SupportedFloatWidth::Binary64) => NumericEncoding::Float64(order),
                    None => {
                        return Err(FormatError::UnsupportedFloatingPointLayout {
                            size: element_size.get(),
                            layout: numeric.layout(),
                        });
                    }
                };
                Ok(Self {
                    element_size,
                    encoding,
                })
            }
            Datatype::Time(_)
            | Datatype::String(_)
            | Datatype::BitField(_)
            | Datatype::Opaque(_)
            | Datatype::Compound(_)
            | Datatype::Reference(_)
            | Datatype::Enumeration(_)
            | Datatype::VariableLength(_)
            | Datatype::Array(_)
            | Datatype::Complex(_)
            | _ => Err(FormatError::TypeMismatch {
                expected: "numeric",
                actual: datatype_class_name(element_datatype),
            }),
        }
    }
}

/// The encodings supported by numeric reads, including fixed-point ranges within an element.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NumericEncoding {
    /// A fixed-point bit range outside the standard 1-, 2-, 4-, and 8-byte integer layouts.
    FixedPoint(FixedPointDecode),
    /// An IEEE 754 binary32 floating-point value.
    Float32(FixedWidthByteOrder),
    /// An IEEE 754 binary64 floating-point value.
    Float64(FixedWidthByteOrder),
    /// A 1-, 2-, 4-, or 8-byte integer with zero bit offset and full-width precision.
    StandardFixedPoint {
        /// Whether the integer uses two's-complement signed representation.
        signed: bool,
        /// The element width and byte order.
        layout: StandardNumericLayout,
    },
}

/// A nonempty fixed-point bit range within the decode plan's element width.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FixedPointDecode {
    element_size: NumericElementSize,
    order: FixedWidthByteOrder,
    signed: bool,
    bit_offset: u16,
    precision: NonZeroU16,
}

impl FixedPointDecode {
    /// Returns `true` if the bit range encodes a two's-complement signed integer.
    pub(crate) const fn signed(self) -> bool {
        self.signed
    }

    /// Extracts the bit range from one stored element as an unsigned integer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the element width.
    pub(crate) fn read_unsigned(self, bytes: &[u8]) -> Result<u64, FormatError> {
        let Self {
            element_size,
            order,
            signed: _,
            bit_offset,
            precision,
        } = self;
        if bytes.len() != element_size.get() {
            return Err(FormatError::DataSizeMismatch {
                expected: element_size.get(),
                actual: bytes.len(),
            });
        }
        let word = match order {
            FixedWidthByteOrder::LittleEndian => bytes
                .iter()
                .rev()
                .fold(0, |word, byte| (word << 8) | u64::from(*byte)),
            FixedWidthByteOrder::BigEndian => bytes
                .iter()
                .fold(0, |word, byte| (word << 8) | u64::from(*byte)),
        };
        let mask = u64::MAX >> (64 - precision.get());
        Ok((word >> bit_offset) & mask)
    }

    /// Extracts and sign-extends the bit range from one stored element.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `bytes.len()` differs from the element width.
    pub(crate) fn read_signed(self, bytes: &[u8]) -> Result<i64, FormatError> {
        let shift = 64 - self.precision.get();
        Ok(i64::from_ne_bytes((self.read_unsigned(bytes)? << shift).to_ne_bytes()) >> shift)
    }
}

/// IEEE 754 floating-point widths supported by numeric decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SupportedFloatWidth {
    /// Four-byte IEEE 754 binary32.
    Binary32,
    /// Eight-byte IEEE 754 binary64.
    Binary64,
}

/// Returns the supported IEEE 754 width of `numeric`, ignoring padding bits.
pub(crate) fn supported_float_width(numeric: &FloatingPointType) -> Option<SupportedFloatWidth> {
    match (
        numeric.size().get(),
        numeric.with_padding(false, false, false).layout(),
    ) {
        (4, FloatingPointLayout::IEEE754_BINARY32) => Some(SupportedFloatWidth::Binary32),
        (8, FloatingPointLayout::IEEE754_BINARY64) => Some(SupportedFloatWidth::Binary64),
        _ => None,
    }
}

/// Returns the datatype that governs numeric decoding of `dt`.
///
/// Follows enumeration bases until it finds a datatype that is not an enumeration.
/// The numeric readers use that datatype's encoding to decode the stored values.
pub(crate) fn effective_numeric(mut dt: &Datatype) -> &Datatype {
    while let Datatype::Enumeration(datatype) = dt {
        dt = datatype.base_type();
    }
    dt
}

/// Returns the HDF5 datatype class name of `datatype` for [`FormatError::TypeMismatch`].
pub(crate) fn datatype_class_name(datatype: &Datatype) -> &'static str {
    match datatype {
        Datatype::FixedPoint(..) => "fixed-point",
        Datatype::FloatingPoint(..) => "floating-point",
        Datatype::String { .. } => "string",
        Datatype::Time(..) => "time",
        Datatype::BitField(..) => "bit field",
        Datatype::Opaque { .. } => "opaque",
        Datatype::Compound { .. } => "compound",
        Datatype::Reference { .. } => "reference",
        Datatype::Enumeration(_) => "enumeration",
        Datatype::VariableLength(_) => "variable-length",
        Datatype::Array { .. } => "array",
        Datatype::Complex(_) => "complex",
        _ => "unknown",
    }
}

/// A numeric element size supported by the integer and floating-point readers.
///
/// The size is between one and eight bytes, inclusive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NumericElementSize(NonZeroUsize);

impl NumericElementSize {
    const MAX: usize = 8;

    /// Converts a datatype's element size to a supported numeric width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NumericElementTooWide`] for a size above eight bytes.
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the size does not fit in `usize`.
    fn new(size: NonZeroU32) -> Result<Self, FormatError> {
        #[expect(
            clippy::map_err_ignore,
            reason = "The semantics are fully communicated through the format error"
        )]
        let size =
            NonZeroUsize::try_from(size).map_err(|_| FormatError::ValueTooLargeForPlatform {
                value: size.get().into(),
                target: "usize",
            })?;

        if size.get() > Self::MAX {
            return Err(FormatError::NumericElementTooWide { size: size.get() });
        }

        Ok(Self(size))
    }

    /// Returns the element size in bytes.
    const fn get(self) -> usize {
        self.0.get()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use hdf5_pure_core::{
        CharacterSet, Datatype, DatatypeByteOrder, EnumerationType, FixedPointType,
        FloatingPointLayout, FloatingPointType, FormatError, MantissaNormalization, StringPadding,
    };
    use hdf5_pure_format::__private::{FixedWidthByteOrder, StandardWidth};
    use rstest::rstest;

    use crate::numeric::{self, FixedPointDecode, NumericDecodePlan, NumericEncoding};

    fn fixed_point(
        size: u32,
        signed: bool,
        order: DatatypeByteOrder,
        bit_offset: u16,
        precision: u16,
    ) -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(size, order, signed, bit_offset, precision).unwrap(),
        )
    }

    fn fixed_point_decode(
        size: u32,
        signed: bool,
        order: DatatypeByteOrder,
        bit_offset: u16,
        precision: u16,
    ) -> FixedPointDecode {
        let datatype = fixed_point(size, signed, order, bit_offset, precision);
        let plan = NumericDecodePlan::try_from(&datatype).unwrap();
        let NumericEncoding::FixedPoint(decode) = plan.encoding() else {
            panic!("expected FixedPoint encoding, got {:?}", plan.encoding());
        };
        decode
    }

    #[rstest]
    #[case::one_byte(1, StandardWidth::OneByte)]
    #[case::two_bytes(2, StandardWidth::TwoBytes)]
    #[case::four_bytes(4, StandardWidth::FourBytes)]
    #[case::eight_bytes(8, StandardWidth::EightBytes)]
    fn plans_standard_fixed_point_widths(
        #[case] size: u32,
        #[case] expected_width: StandardWidth,
        #[values(false, true)] signed: bool,
        #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
        order: DatatypeByteOrder,
    ) {
        let precision = u16::try_from(size * 8).unwrap();
        let datatype = fixed_point(size, signed, order, 0, precision);
        let plan = NumericDecodePlan::try_from(&datatype).unwrap();
        assert_eq!(plan.element_size(), usize::try_from(size).unwrap());
        let expected_order = FixedWidthByteOrder::try_from(order).unwrap();
        let NumericEncoding::StandardFixedPoint {
            signed: actual_signed,
            layout,
        } = plan.encoding()
        else {
            panic!(
                "expected StandardFixedPoint encoding, got {:?}",
                plan.encoding()
            );
        };
        assert_eq!(actual_signed, signed);
        assert_eq!(layout.width, expected_width);
        assert_eq!(layout.order, expected_order);
    }

    #[rstest]
    #[case::binary32(4, FloatingPointLayout::IEEE754_BINARY32)]
    #[case::binary64(8, FloatingPointLayout::IEEE754_BINARY64)]
    fn plans_ieee_floating_point_ignoring_padding_flags(
        #[case] size: u32,
        #[case] layout: FloatingPointLayout,
        #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
        order: DatatypeByteOrder,
    ) {
        let datatype = Datatype::FloatingPoint(
            FloatingPointType::from_layout(size, order, layout)
                .unwrap()
                .with_padding(true, true, true),
        );
        let plan = NumericDecodePlan::try_from(&datatype).unwrap();
        assert_eq!(plan.element_size(), usize::try_from(size).unwrap());
        let expected_order = FixedWidthByteOrder::try_from(order).unwrap();
        match (size, plan.encoding()) {
            (4, NumericEncoding::Float32(actual)) | (8, NumericEncoding::Float64(actual)) => {
                assert_eq!(actual, expected_order);
            }
            (_, other) => panic!("unexpected float encoding {other:?}"),
        }
    }

    #[test]
    fn plans_enumeration_using_its_base_fixed_point_type() {
        let base = FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 4, 12).unwrap();
        let datatype = Datatype::Enumeration(EnumerationType::new(base, Vec::new()).unwrap());
        let plan = NumericDecodePlan::try_from(&datatype).unwrap();
        assert_eq!(plan.element_size(), 2);
        let NumericEncoding::FixedPoint(decode) = plan.encoding() else {
            panic!("expected FixedPoint encoding, got {:?}", plan.encoding());
        };
        assert!(decode.signed());
        assert_eq!(decode.read_signed(&0x02A0u16.to_be_bytes()).unwrap(), 42);
    }

    #[test]
    fn rejects_numeric_element_wider_than_eight_bytes() {
        let datatype = fixed_point(16, false, DatatypeByteOrder::LittleEndian, 0, 64);
        assert_eq!(
            NumericDecodePlan::try_from(&datatype).unwrap_err(),
            FormatError::NumericElementTooWide { size: 16 }
        );
    }

    #[test]
    fn rejects_vax_floating_point_byte_order() {
        let datatype = Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                4,
                DatatypeByteOrder::Vax,
                FloatingPointLayout::IEEE754_BINARY32,
            )
            .unwrap(),
        );
        assert_eq!(
            NumericDecodePlan::try_from(&datatype).unwrap_err(),
            FormatError::UnsupportedVaxByteOrder
        );
    }

    #[test]
    fn rejects_unsupported_floating_point_layout() {
        let numeric = FloatingPointType::builder()
            .size(4)
            .byte_order(DatatypeByteOrder::LittleEndian)
            .mantissa_normalization(MantissaNormalization::Unnormalized)
            .sign_location(31)
            .bit_offset(0)
            .bit_precision(32)
            .exponent_location(23)
            .exponent_size(8)
            .mantissa_location(0)
            .mantissa_size(23)
            .exponent_bias(127)
            .build()
            .unwrap();
        let datatype = Datatype::FloatingPoint(numeric);
        assert_eq!(
            NumericDecodePlan::try_from(&datatype).unwrap_err(),
            FormatError::UnsupportedFloatingPointLayout {
                size: 4,
                layout: numeric.layout(),
            }
        );
    }

    #[test]
    fn rejects_nonnumeric_datatype_with_class_name() {
        let datatype = Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ));
        assert_eq!(
            NumericDecodePlan::try_from(&datatype).unwrap_err(),
            FormatError::TypeMismatch {
                expected: "numeric",
                actual: "string",
            }
        );
    }

    #[rstest]
    #[case::little_endian(DatatypeByteOrder::LittleEndian, &[0xB0, 0x00, 0x00])]
    #[case::big_endian(DatatypeByteOrder::BigEndian, &[0x00, 0x00, 0xB0])]
    fn reads_and_sign_extends_fixed_point_bit_range(
        #[case] order: DatatypeByteOrder,
        #[case] bytes: &[u8],
    ) {
        let decode = fixed_point_decode(3, true, order, 4, 4);
        assert!(decode.signed());
        assert_eq!(decode.read_unsigned(bytes).unwrap(), 11);
        assert_eq!(decode.read_signed(bytes).unwrap(), -5);
    }

    #[rstest]
    #[case::empty(&[])]
    #[case::short(&[0xB0, 0x00])]
    #[case::long(&[0xB0, 0x00, 0x00, 0x00])]
    fn fixed_point_decode_rejects_mismatched_byte_length(#[case] bytes: &[u8]) {
        let decode = fixed_point_decode(3, true, DatatypeByteOrder::LittleEndian, 4, 4);
        let expected_error = FormatError::DataSizeMismatch {
            expected: 3,
            actual: bytes.len(),
        };
        assert_eq!(decode.read_unsigned(bytes).unwrap_err(), expected_error);
        assert_eq!(decode.read_signed(bytes).unwrap_err(), expected_error);
    }

    #[test]
    fn effective_numeric_unwraps_enumeration_base() {
        let base = FixedPointType::new(4, DatatypeByteOrder::LittleEndian, false, 0, 32).unwrap();
        let enumeration = Datatype::Enumeration(EnumerationType::new(base, Vec::new()).unwrap());
        assert_eq!(
            numeric::effective_numeric(&enumeration),
            &Datatype::FixedPoint(base)
        );
    }

    #[test]
    fn datatype_class_name_reports_fixed_float_and_string() {
        let fixed = fixed_point(4, true, DatatypeByteOrder::LittleEndian, 0, 32);
        let float = Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
            DatatypeByteOrder::LittleEndian,
        ));
        let string = Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(4).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ));
        assert_eq!(numeric::datatype_class_name(&fixed), "fixed-point");
        assert_eq!(numeric::datatype_class_name(&float), "floating-point");
        assert_eq!(numeric::datatype_class_name(&string), "string");
    }
}
