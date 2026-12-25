use alloc::vec::Vec;

use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::EnumerationType;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FloatingPointLayout;
use hdf5_pure_core::FloatingPointType;
use hdf5_pure_core::FloatingPointTypeBuilder;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MantissaNormalization;
use hdf5_pure_core::StringPadding;
use rstest::rstest;

use crate::{Error, H5Element as _};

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

macro_rules! assert_converts {
    ($target:ty, $raw:expr, $datatype:expr, $first:expr) => {{
        assert_eq!(
            <$target>::convert_raw($raw, $datatype).unwrap(),
            [$first, 3_u8].map(|value| <$target>::try_from(value).unwrap())
        );
    }};
}

macro_rules! assert_rejects {
    ($target:ty, $raw:expr, $datatype:expr, $error:expr) => {{
        let error = <$target>::convert_raw($raw, $datatype).unwrap_err();
        let Error::Format(error) = error else {
            panic!("expected numeric format error, got {error:?}");
        };
        assert_eq!(error, $error);
    }};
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
fn converts_every_fixed_point_element(
    #[case] size: u32,
    #[case] offset: u16,
    #[case] precision: u16,
    #[values(false, true)] signed: bool,
    #[values(DatatypeByteOrder::LittleEndian, DatatypeByteOrder::BigEndian)]
    order: DatatypeByteOrder,
    #[values(false, true)] enumeration: bool,
) {
    let datatype = maybe_enumeration(fixed(size, signed, order, offset, precision), enumeration);
    let first = if signed && precision == 4 { 3 } else { 11 };
    let raw = [u64::from(first) << offset, 3u64 << offset]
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
    assert_targets!(assert_converts, &raw, &datatype, first);
}

#[rstest]
#[case::binary32(4, FloatingPointLayout::IEEE754_BINARY32)]
#[case::binary64(8, FloatingPointLayout::IEEE754_BINARY64)]
fn converts_every_ieee_element(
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
    assert_targets!(assert_converts, &raw, &datatype, 11);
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
    assert_eq!(i8::convert_raw(raw, &datatype).unwrap(), [-5, 7]);
    assert_eq!(u8::convert_raw(raw, &datatype).unwrap(), [0, 7]);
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
