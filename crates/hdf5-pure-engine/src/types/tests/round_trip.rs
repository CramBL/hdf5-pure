use alloc::collections::BTreeMap;
use alloc::string::String;

use hdf5_pure_core::AttrValue;

use crate::File;
use crate::writer::FileBuilder;

fn round_trip(cases: &[(&str, AttrValue)]) -> BTreeMap<String, AttrValue> {
    let mut builder = FileBuilder::new();
    for (name, value) in cases {
        builder.set_attr(name, value.clone());
    }
    builder.create_dataset("x").with_data::<f64>(&[1.0]);
    let bytes = builder.finish().unwrap();
    crate::reader::attrs_map(File::from_bytes(bytes).unwrap().root().attrs().unwrap())
}

#[test]
fn every_string_variant_round_trips_to_itself() {
    let cases = vec![
        ("utf8_scalar", AttrValue::String("m/s".into())),
        ("utf8_one", AttrValue::StringArray(vec!["m/s".into()])),
        (
            "utf8_two",
            AttrValue::StringArray(vec!["m/s".into(), "kg".into()]),
        ),
        ("ascii_scalar", AttrValue::AsciiString("double".into())),
        (
            "ascii_one",
            AttrValue::AsciiStringArray(vec!["double".into()]),
        ),
        (
            "ascii_two",
            AttrValue::AsciiStringArray(vec!["double".into(), "int16".into()]),
        ),
        (
            "vlen_one",
            AttrValue::VarLenAsciiCharArray(vec!["x".into()]),
        ),
        (
            "vlen_three",
            AttrValue::VarLenAsciiCharArray(vec!["x".into(), "y".into(), "velocity".into()]),
        ),
        ("vlen_utf8_scalar", AttrValue::VarLenString("mètre".into())),
        (
            "vlen_utf8_one",
            AttrValue::VarLenStringArray(vec!["mètre".into()]),
        ),
        (
            "vlen_ascii_scalar",
            AttrValue::VarLenAsciiString("double".into()),
        ),
        (
            "vlen_ascii_two",
            AttrValue::VarLenAsciiStringArray(vec!["x".into(), "yy".into()]),
        ),
        (
            "ascii_sized",
            AttrValue::ascii_string_sized("ok", 64).unwrap(),
        ),
        (
            "ascii_array_sized",
            AttrValue::ascii_string_array_sized(vec!["north".into(), "s".into()], 16).unwrap(),
        ),
        ("utf8_sized", AttrValue::string_sized("mètre", 32).unwrap()),
        (
            "utf8_array_sized",
            AttrValue::string_array_sized(vec!["m/s".into()], 12).unwrap(),
        ),
    ];
    let read = round_trip(&cases);
    for (name, written) in &cases {
        assert_eq!(read.get(*name), Some(written), "attribute {name}");
    }
}

#[test]
fn a_width_the_content_implies_reads_back_as_the_plain_variant() {
    let cases = vec![
        ("exact", AttrValue::ascii_string_sized("double", 6).unwrap()),
        ("empty", AttrValue::ascii_string_sized("", 1).unwrap()),
        (
            "longest",
            AttrValue::string_array_sized(vec!["m/s".into(), "kg".into()], 3).unwrap(),
        ),
    ];
    let read = round_trip(&cases);
    assert_eq!(
        read.get("exact"),
        Some(&AttrValue::AsciiString("double".into()))
    );
    assert_eq!(
        read.get("empty"),
        Some(&AttrValue::AsciiString(String::new()))
    );
    assert_eq!(
        read.get("longest"),
        Some(&AttrValue::StringArray(vec!["m/s".into(), "kg".into()]))
    );
}

#[test]
fn every_float_variant_round_trips_to_itself() {
    let cases = vec![
        ("f64_scalar", AttrValue::F64(1.5)),
        ("f64_one", AttrValue::F64Array(vec![1.5])),
        ("f64_two", AttrValue::F64Array(vec![1.5, 2.5])),
        ("f32_scalar", AttrValue::F32(1.5)),
        ("f32_one", AttrValue::F32Array(vec![1.5])),
        ("f32_two", AttrValue::F32Array(vec![f32::MIN, f32::MAX])),
        (
            "f32_edges",
            AttrValue::F32Array(vec![
                f32::MIN_POSITIVE,
                f32::from_bits(1),
                f32::EPSILON,
                -0.0,
                f32::INFINITY,
            ]),
        ),
    ];
    let read = round_trip(&cases);
    for (name, written) in &cases {
        assert_eq!(read.get(*name), Some(written), "attribute {name}");
    }
}

#[test]
fn a_full_range_unsigned_value_survives_at_every_length() {
    let read = round_trip(&[
        ("scalar", AttrValue::U64(u64::MAX)),
        ("one", AttrValue::U64Array(vec![u64::MAX])),
        ("two", AttrValue::U64Array(vec![u64::MAX, 1])),
    ]);
    assert_eq!(read.get("scalar"), Some(&AttrValue::U64(u64::MAX)));
    assert_eq!(read.get("one"), Some(&AttrValue::U64Array(vec![u64::MAX])));
    assert_eq!(
        read.get("two"),
        Some(&AttrValue::U64Array(vec![u64::MAX, 1]))
    );
    for (name, expected) in [
        ("scalar", vec![u64::MAX]),
        ("one", vec![u64::MAX]),
        ("two", vec![u64::MAX, 1]),
    ] {
        let value = read.get(name).expect("present");
        assert_eq!(
            value.to_u64s(),
            Ok(Some(expected)),
            "{name} must read unsigned"
        );
        assert_eq!(
            value.to_i64s(),
            Ok(None),
            "{name} does not fit an i64 and must not wrap"
        );
    }
    assert_eq!(read["scalar"].as_u64(), Some(u64::MAX));
    assert_eq!(read["one"].as_u64(), Some(u64::MAX));
    assert_eq!(
        read["two"].as_u64(),
        None,
        "two elements are not a single value"
    );
}

#[test]
fn an_empty_string_attribute_is_not_dropped() {
    let cases = vec![
        ("utf8", AttrValue::String(String::new())),
        ("ascii", AttrValue::AsciiString(String::new())),
    ];
    let read = round_trip(&cases);
    for (name, written) in &cases {
        assert_eq!(
            read.get(*name),
            Some(written),
            "attribute {name} must survive with its empty value"
        );
    }
}

#[test]
fn every_integer_width_round_trips_to_itself() {
    let cases = vec![
        ("i8", AttrValue::I8(-7)),
        ("i8_one", AttrValue::I8Array(vec![-7])),
        ("i8_two", AttrValue::I8Array(vec![i8::MIN, i8::MAX])),
        ("i16", AttrValue::I16(-7)),
        ("i16_one", AttrValue::I16Array(vec![-7])),
        ("i16_two", AttrValue::I16Array(vec![i16::MIN, i16::MAX])),
        ("i32", AttrValue::I32(-7)),
        ("i32_one", AttrValue::I32Array(vec![-7])),
        ("i32_two", AttrValue::I32Array(vec![i32::MIN, i32::MAX])),
        ("u8", AttrValue::U8(7)),
        ("u8_one", AttrValue::U8Array(vec![7])),
        ("u8_two", AttrValue::U8Array(vec![0, u8::MAX])),
        ("u16", AttrValue::U16(7)),
        ("u16_one", AttrValue::U16Array(vec![7])),
        ("u16_two", AttrValue::U16Array(vec![0, u16::MAX])),
        ("u32", AttrValue::U32(7)),
        ("u32_one", AttrValue::U32Array(vec![7])),
        ("u32_two", AttrValue::U32Array(vec![0, u32::MAX])),
        ("i64", AttrValue::I64(-7)),
        ("i64_one", AttrValue::I64Array(vec![-7])),
        ("i64_two", AttrValue::I64Array(vec![i64::MIN, i64::MAX])),
        ("u64", AttrValue::U64(7)),
        ("u64_one", AttrValue::U64Array(vec![7])),
        ("u64_two", AttrValue::U64Array(vec![0, u64::MAX])),
    ];
    let read = round_trip(&cases);
    for (name, written) in &cases {
        assert_eq!(read.get(*name), Some(written), "attribute {name}");
    }
}

#[test]
fn accessors_span_the_shapes_the_reader_now_distinguishes() {
    let read = round_trip(&[
        ("scalar", AttrValue::AsciiString("double".into())),
        ("one", AttrValue::StringArray(vec!["double".into()])),
        (
            "vlen",
            AttrValue::VarLenAsciiCharArray(vec!["double".into()]),
        ),
        ("vlen_std", AttrValue::VarLenAsciiString("double".into())),
        (
            "vlen_std_one",
            AttrValue::VarLenStringArray(vec!["double".into()]),
        ),
    ]);
    for name in ["scalar", "one", "vlen", "vlen_std", "vlen_std_one"] {
        assert_eq!(
            read.get(name).and_then(AttrValue::as_str),
            Some("double"),
            "attribute {name}"
        );
    }
}
