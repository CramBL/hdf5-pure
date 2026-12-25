#![expect(
    deprecated,
    reason = "tests deprecated DType classification and Display behavior for compatibility"
)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::DISPLAY_MAX_MEMBERS;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::CompoundMember;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FloatingPointLayout;
use hdf5_pure_core::FloatingPointType;
use hdf5_pure_core::MantissaNormalization;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::TimeType;
use rstest::rstest;

use crate::types::dtype::{self, DType};

#[rstest]
#[case::fixed_point(Datatype::FixedPoint(FixedPointType::new(u32::MAX, DatatypeByteOrder::LittleEndian, true, 0, 1).unwrap()), "other(i34359738360(bits 0..1))")]
#[case::floating_point(Datatype::FloatingPoint(FloatingPointType::from_layout(u32::MAX, DatatypeByteOrder::LittleEndian, FloatingPointLayout::IEEE754_BINARY64).unwrap()), "other(f34359738360(bits 0..64))")]
fn an_unusual_size_arrives_whole_and_writes_its_width(
    #[case] datatype: Datatype,
    #[case] expected: &str,
) {
    let classified = dtype::classify_datatype(&datatype);
    assert_eq!(classified, DType::Other(Box::new(datatype)));
    assert_eq!(classified.to_string(), expected);
}

#[test]
fn an_unclassified_type_reaches_the_caller_whole_through_either_recursion() {
    let opaque = Datatype::Opaque(
        hdf5_pure_core::OpaqueType::new(
            const { core::num::NonZeroU32::new(3).unwrap() },
            b"rgb".to_vec(),
        )
        .unwrap(),
    );
    let carried = DType::Other(Box::new(opaque.clone()));

    let compound = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(3).unwrap() },
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"pixel"),
                0,
                opaque.clone(),
            )],
        )
        .unwrap(),
    );
    let DType::Compound(fields) = dtype::classify_datatype(&compound) else {
        panic!("a compound classifies as one");
    };
    assert_eq!(
        fields,
        vec![(DatatypeMemberName::from(c"pixel"), carried.clone())]
    );

    let array = Datatype::Array(hdf5_pure_core::ArrayType::new(opaque, vec![2, 3]).unwrap());
    assert_eq!(
        dtype::classify_datatype(&array),
        DType::Array(Box::new(carried), vec![2, 3])
    );
}

#[test]
fn an_array_shape_is_not_a_debug_slice() {
    let dtype = DType::Array(Box::new(DType::F32), vec![2, 3]);
    assert_eq!(dtype.to_string(), "array<f32, 2x3>");
    assert_eq!(
        DType::Array(Box::new(DType::U8), vec![4]).to_string(),
        "array<u8, 4>"
    );
}

#[test]
fn an_unclassified_type_carries_the_type_and_writes_a_summary() {
    let vax = Datatype::FloatingPoint(
        FloatingPointType::from_layout(
            4,
            DatatypeByteOrder::Vax,
            FloatingPointLayout::IEEE754_BINARY32,
        )
        .unwrap(),
    );
    assert_eq!(
        dtype::classify_datatype(&vax),
        DType::Other(Box::new(vax.clone()))
    );

    let time = Datatype::Time(TimeType::new(4, DatatypeByteOrder::LittleEndian, 32).unwrap());
    let classified = dtype::classify_datatype(&time);
    assert_eq!(classified, DType::Other(Box::new(time.clone())));
    assert_eq!(classified.to_string(), "other(time32)");

    let opaque = Datatype::Opaque(
        hdf5_pure_core::OpaqueType::new(
            const { core::num::NonZeroU32::new(3).unwrap() },
            b"rgb".to_vec(),
        )
        .unwrap(),
    );
    assert_eq!(
        dtype::classify_datatype(&opaque).to_string(),
        "other(opaque[3] \"rgb\")",
        "not `other(Opaque {{ size: 3, tag: [114, 103, 98] }})`"
    );
}

#[test]
fn a_curated_member_name_is_escaped_in_either_variant() {
    let compound =
        DType::Compound(vec![(DatatypeMemberName::from(c"a\nb"), DType::I32)]).to_string();
    assert!(!compound.chars().any(char::is_control), "{compound}");
    assert_eq!(compound, "compound{a\\nb: i32}");

    let enumeration =
        DType::Enum(vec![DatatypeMemberName::new("a\u{1b}[31mb").unwrap()]).to_string();
    assert!(!enumeration.chars().any(char::is_control), "{enumeration}");
    assert_eq!(enumeration, "enum[a\\u{1b}[31mb]");
}

#[test]
fn a_curated_member_list_is_elided_in_either_variant() {
    let over_cap = DISPLAY_MAX_MEMBERS + 2;
    let names: Vec<String> = (0..over_cap).map(|i| format!("m{i}")).collect();

    let compound = DType::Compound(
        names
            .iter()
            .map(|name| (DatatypeMemberName::new(name).unwrap(), DType::I32))
            .collect(),
    );
    let enumeration = DType::Enum(
        names
            .into_iter()
            .map(|name| DatatypeMemberName::new(name).unwrap())
            .collect(),
    );

    for (dtype, close) in [(compound, "}"), (enumeration, "]")] {
        let shown = dtype.to_string();
        assert!(shown.ends_with(&format!(", … 2 more{close}")), "{shown}");
        assert!(
            !shown.contains(&format!("m{DISPLAY_MAX_MEMBERS}")),
            "{shown}"
        );
    }
}

#[test]
fn dtype_and_datatype_agree_on_the_names_they_share() {
    let identical = [
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        ),
        Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                4,
                DatatypeByteOrder::LittleEndian,
                FloatingPointLayout::IEEE754_BINARY32,
            )
            .unwrap(),
        ),
    ];
    for datatype in identical {
        assert_eq!(
            dtype::classify_datatype(&datatype).to_string(),
            datatype.to_string()
        );
    }

    let string = Datatype::String(hdf5_pure_core::StringType::new(
        const { core::num::NonZeroU32::new(8).unwrap() },
        StringPadding::NullPad,
        CharacterSet::Ascii,
    ));
    assert_eq!(dtype::classify_datatype(&string).to_string(), "string");
    assert_eq!(string.to_string(), "string[8] ascii null-pad");
    assert!(
        string
            .to_string()
            .starts_with(&dtype::classify_datatype(&string).to_string()),
        "the longer spelling still opens with the shorter one"
    );
}

#[rstest]
#[case::vax_f32(Datatype::FloatingPoint(FloatingPointType::ieee754_binary32(
    DatatypeByteOrder::Vax,
)))]
#[case::vax_f64(Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
    DatatypeByteOrder::Vax,
)))]
#[case::binary16(Datatype::FloatingPoint(FloatingPointType::ieee754_binary16(
    DatatypeByteOrder::LittleEndian,
)))]
#[case::non_ieee_float(Datatype::FloatingPoint(
    FloatingPointType::builder()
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
        .unwrap(),
))]
#[case::partial_precision_int(Datatype::FixedPoint(
    FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 24).unwrap(),
))]
#[case::shifted_int(Datatype::FixedPoint(
    FixedPointType::new(4, DatatypeByteOrder::LittleEndian, false, 8, 16).unwrap(),
))]
fn classify_datatype_preserves_nonstandard_numerics_as_other(#[case] datatype: Datatype) {
    assert_eq!(
        dtype::classify_datatype(&datatype),
        DType::Other(Box::new(datatype))
    );
}

#[rstest]
#[case::f32(Datatype::f32(), DType::F32)]
#[case::f64(Datatype::f64(), DType::F64)]
#[case::i8(Datatype::i8(), DType::I8)]
#[case::i16(Datatype::i16(), DType::I16)]
#[case::i32(Datatype::i32(), DType::I32)]
#[case::i64(Datatype::i64(), DType::I64)]
#[case::u8(Datatype::u8(), DType::U8)]
#[case::u16(Datatype::u16(), DType::U16)]
#[case::u32(Datatype::u32(), DType::U32)]
#[case::u64(Datatype::u64(), DType::U64)]
fn classify_datatype_maps_standard_numerics(#[case] datatype: Datatype, #[case] expected: DType) {
    assert_eq!(dtype::classify_datatype(&datatype), expected);
}
