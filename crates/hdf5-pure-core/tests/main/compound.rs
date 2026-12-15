use core::num::NonZeroU32;

use hdf5_pure_core::{
    CompoundMember, CompoundType, Datatype, DatatypeByteOrder, DatatypeMemberName, FixedPointType,
    FloatingPointType, FormatError, H5Compound, H5CompoundField, VlenStringReadOptions,
};

#[test]
fn compound_tuple_encodes_and_decodes_little_and_big_endian_fields() {
    let value: (i16, u32, f64) = (-12, 0x0102_0304, 3.5);
    let datatype = <(i16, u32, f64) as H5Compound>::datatype().unwrap();
    let mut encoded = Vec::new();
    value.encode(&mut encoded);
    assert_eq!(encoded.len(), 14);
    assert_eq!(
        <(i16, u32, f64)>::decode(&datatype, &encoded).unwrap(),
        value
    );

    let big_endian_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(14).unwrap(),
            vec![
                CompoundMember::new(
                    DatatypeMemberName::from(c"0"),
                    0,
                    Datatype::FixedPoint(
                        FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 0, 16).unwrap(),
                    ),
                ),
                CompoundMember::new(
                    DatatypeMemberName::from(c"1"),
                    2,
                    Datatype::FixedPoint(
                        FixedPointType::new(4, DatatypeByteOrder::BigEndian, false, 0, 32).unwrap(),
                    ),
                ),
                CompoundMember::new(
                    DatatypeMemberName::from(c"2"),
                    6,
                    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
                        DatatypeByteOrder::BigEndian,
                    )),
                ),
            ],
        )
        .unwrap(),
    );
    let mut be_bytes = Vec::new();
    be_bytes.extend_from_slice(&value.0.to_be_bytes());
    be_bytes.extend_from_slice(&value.1.to_be_bytes());
    be_bytes.extend_from_slice(&value.2.to_be_bytes());
    assert_eq!(
        <(i16, u32, f64)>::decode(&big_endian_dt, &be_bytes).unwrap(),
        value
    );
}

#[test]
fn compound_tuple_decode_rejects_missing_and_mismatched_fields() {
    let missing_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(4).unwrap(),
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"0"),
                0,
                Datatype::FixedPoint(FixedPointType::i32()),
            )],
        )
        .unwrap(),
    );
    assert_eq!(
        <(i32, i32)>::decode(&missing_dt, &[0; 4]).unwrap_err(),
        FormatError::CompoundFieldMissing(String::from("1"))
    );

    let wrong_type_dt = Datatype::from(
        CompoundType::new(
            NonZeroU32::new(4).unwrap(),
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"0"),
                0,
                Datatype::FixedPoint(FixedPointType::u32()),
            )],
        )
        .unwrap(),
    );
    assert_eq!(
        <(i32,)>::decode(&wrong_type_dt, &[0; 4]).unwrap_err(),
        FormatError::CompoundFieldTypeMismatch(String::from("0"))
    );

    assert_eq!(
        i32::decode_field(&Datatype::FixedPoint(FixedPointType::i32()), &[0; 3]).unwrap_err(),
        FormatError::DataSizeMismatch {
            expected: 4,
            actual: 3,
        }
    );
}

#[test]
fn vlen_string_read_options_defaults_and_limits_round_trip() {
    let default_options = VlenStringReadOptions::default();
    assert_eq!(default_options, VlenStringReadOptions::new());
    assert_eq!(default_options.max_elements(), None);
    assert_eq!(default_options.max_payload_bytes(), None);

    let bounded = VlenStringReadOptions::new()
        .with_max_elements(16)
        .with_max_payload_bytes(1024);
    assert_eq!(bounded.max_elements(), Some(16));
    assert_eq!(bounded.max_payload_bytes(), Some(1024));
}
