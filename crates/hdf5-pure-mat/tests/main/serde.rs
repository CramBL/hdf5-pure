use alloc::collections::BTreeMap;
use core::fmt;

use hdf5_pure_core::{AttrValue, DeflateLevel};
#[cfg(feature = "fs")]
use hdf5_pure_engine::File;
use hdf5_pure_engine::H5Element;
use hdf5_pure_mat::{
    ComplexI16, Compression, EmptyMarkerEncoding, EmptySequencePolicy, InvalidNamePolicy,
    MatCategorical, MatColumn, MatDatetime, MatDuration, MatEnum, MatError, MatTable, MatTimetable,
    Matrix, NullPolicy, Options, UnitVariantEncoding,
};
#[cfg(feature = "std")]
use hdf5_pure_mat::{OneDimensionalMode, StringClass};
use rstest::rstest;
use serde::de::IntoDeserializer;
use serde::de::value::{BytesDeserializer, Error as ValueError, MapDeserializer};
use serde::{Deserialize as _, Serialize};

use crate::support;

#[test]
fn to_bytes_matches_to_bytes_with_default_options() {
    #[derive(Serialize)]
    struct Nested {
        tag: String,
        count: u16,
    }

    #[derive(Serialize)]
    struct AllScalarsAndVectors {
        flag: bool,
        f32_val: f32,
        f64_val: f64,
        i8_val: i8,
        i16_val: i16,
        i32_val: i32,
        i64_val: i64,
        u8_val: u8,
        u16_val: u16,
        u32_val: u32,
        u64_val: u64,
        label: String,
        samples: Vec<f64>,
        nested: Nested,
    }

    let payload = AllScalarsAndVectors {
        flag: true,
        f32_val: -1.25,
        f64_val: 3.5,
        i8_val: -8,
        i16_val: -16,
        i32_val: -32,
        i64_val: -64,
        u8_val: 8,
        u16_val: 16,
        u32_val: 32,
        u64_val: 64,
        label: String::from("run1"),
        samples: vec![1.0, 2.0, 3.0],
        nested: Nested {
            tag: String::from("ok"),
            count: 7,
        },
    };

    let bytes = hdf5_pure_mat::to_bytes(&payload).unwrap();
    let bytes_with_defaults =
        hdf5_pure_mat::to_bytes_with_options(&payload, &Options::default()).unwrap();
    assert_eq!(bytes, bytes_with_defaults);
}

#[test]
fn to_bytes_serializes_bool_scalar_as_logical() {
    #[derive(Serialize)]
    struct Payload {
        flag: bool,
    }

    let file = support::open_verified(hdf5_pure_mat::to_bytes(&Payload { flag: true }).unwrap());
    let flag_ds = file.dataset("flag").unwrap();

    assert_eq!(support::dataset_class(&file, "flag"), "logical");
    assert_eq!(flag_ds.shape().unwrap(), vec![1, 1]);
    assert_eq!(flag_ds.read::<u8>().unwrap(), vec![1]);
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(flag_ds.attrs().unwrap()),
            "MATLAB_int_decode"
        ),
        1
    );
}

#[rstest]
#[case::f32(-1.25_f32, "single")]
#[case::f64(3.5_f64, "double")]
#[case::i8(-8_i8, "int8")]
#[case::i16(-16_i16, "int16")]
#[case::i32(-32_i32, "int32")]
#[case::i64(-64_i64, "int64")]
#[case::u8(8_u8, "uint8")]
#[case::u16(16_u16, "uint16")]
#[case::u32(32_u32, "uint32")]
#[case::u64(64_u64, "uint64")]
fn to_bytes_serializes_numeric_scalar<T>(#[case] value: T, #[case] expected_class: &str)
where
    T: H5Element + Serialize + Copy + PartialEq + fmt::Debug,
{
    #[derive(Serialize)]
    struct Payload<V> {
        value: V,
    }

    let file = support::open_verified(hdf5_pure_mat::to_bytes(&Payload { value }).unwrap());
    let ds = file.dataset("value").unwrap();

    assert_eq!(support::dataset_class(&file, "value"), expected_class);
    assert_eq!(ds.shape().unwrap(), vec![1, 1]);
    assert_eq!(ds.read::<T>().unwrap(), vec![value]);
}

#[test]
fn to_bytes_serializes_string_as_char_array() {
    #[derive(Serialize)]
    struct Payload {
        label: String,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            label: String::from("run1"),
        })
        .unwrap(),
    );
    let label_ds = file.dataset("label").unwrap();

    assert_eq!(support::dataset_class(&file, "label"), "char");
    assert_eq!(label_ds.shape().unwrap(), vec![4, 1]);
    assert_eq!(
        label_ds.read::<u16>().unwrap(),
        vec![
            u16::from(b'r'),
            u16::from(b'u'),
            u16::from(b'n'),
            u16::from(b'1'),
        ]
    );
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(label_ds.attrs().unwrap()),
            "MATLAB_int_decode"
        ),
        2
    );
}

#[test]
fn to_bytes_serializes_f64_vector_as_column_vector() {
    #[derive(Serialize)]
    struct Payload {
        samples: Vec<f64>,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            samples: vec![1.0, 2.0, 3.0],
        })
        .unwrap(),
    );
    let samples_ds = file.dataset("samples").unwrap();

    assert_eq!(support::dataset_class(&file, "samples"), "double");
    assert_eq!(samples_ds.shape().unwrap(), vec![1, 3]);
    assert_eq!(samples_ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn to_bytes_serializes_nested_struct_with_field_order() {
    #[derive(Serialize)]
    struct Nested {
        tag: String,
        count: u16,
    }

    #[derive(Serialize)]
    struct Payload {
        nested: Nested,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            nested: Nested {
                tag: String::from("ok"),
                count: 7,
            },
        })
        .unwrap(),
    );

    assert_eq!(support::group_class(&file, "nested"), "struct");
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("nested").unwrap().attrs().unwrap())
            .get("MATLAB_fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            String::from("tag"),
            String::from("count"),
        ]))
    );
    assert_eq!(
        file.dataset("nested/count").unwrap().read::<u16>().unwrap(),
        vec![7]
    );
}

#[test]
fn matrix_zeros_sets_dimensions_and_zero_elements() {
    let z = Matrix::<i32>::zeros(2, 3);
    assert_eq!(z.rows(), 2);
    assert_eq!(z.cols(), 3);
    assert_eq!(z.data(), &[0, 0, 0, 0, 0, 0]);
    assert_eq!(z.into_data(), vec![0; 6]);
}

#[test]
fn matrix_f64_serializes_in_column_major_order() {
    #[derive(Serialize)]
    struct Payload {
        f64_mat: Matrix<f64>,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            f64_mat: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        })
        .unwrap(),
    );
    let f64_ds = file.dataset("f64_mat").unwrap();

    assert_eq!(support::dataset_class(&file, "f64_mat"), "double");
    assert_eq!(f64_ds.shape().unwrap(), vec![3, 2]);
    assert_eq!(
        f64_ds.read::<f64>().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn matrix_bool_serializes_as_logical_dataset() {
    #[derive(Serialize)]
    struct Payload {
        bool_mat: Matrix<bool>,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            bool_mat: Matrix::from_row_major(2, 2, vec![true, false, false, true]),
        })
        .unwrap(),
    );
    let bool_ds = file.dataset("bool_mat").unwrap();

    assert_eq!(support::dataset_class(&file, "bool_mat"), "logical");
    assert_eq!(bool_ds.shape().unwrap(), vec![2, 2]);
    assert_eq!(bool_ds.read::<u8>().unwrap(), vec![1, 0, 0, 1]);
}

#[test]
fn matrix_complex_i16_serializes_in_column_major_order() {
    #[derive(Serialize)]
    struct Payload {
        complex_mat: Matrix<ComplexI16>,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            complex_mat: Matrix::from_row_major(
                2,
                2,
                vec![
                    ComplexI16::new(1, -1),
                    ComplexI16::new(2, -2),
                    ComplexI16::new(3, -3),
                    ComplexI16::new(4, -4),
                ],
            ),
        })
        .unwrap(),
    );
    let complex_ds = file.dataset("complex_mat").unwrap();

    assert_eq!(support::dataset_class(&file, "complex_mat"), "int16");
    assert_eq!(complex_ds.shape().unwrap(), vec![2, 2]);
    let expected_complex: Vec<u8> = [(1i16, -1i16), (3, -3), (2, -2), (4, -4)]
        .into_iter()
        .flat_map(|(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect();
    assert_eq!(complex_ds.read_raw().unwrap(), expected_complex);
}

#[test]
fn empty_matrices_preserve_shapes_under_cell_empty_sequence_policy() {
    #[derive(Serialize)]
    struct EmptyMatrices {
        empty_f64: Matrix<f64>,
        empty_complex: Matrix<ComplexI16>,
    }

    let value = EmptyMatrices {
        empty_f64: Matrix::from_row_major(0, 3, Vec::new()),
        empty_complex: Matrix::from_row_major(0, 2, Vec::new()),
    };

    let bytes = hdf5_pure_mat::to_bytes(&value).unwrap();
    let options_bytes = hdf5_pure_mat::to_bytes_with_options(
        &value,
        &Options::default().with_empty_sequence_policy(EmptySequencePolicy::Cell),
    )
    .unwrap();
    assert_eq!(bytes, options_bytes);

    let file = support::open_verified(bytes);

    let empty_f64_ds = file.dataset("empty_f64").unwrap();
    assert_eq!(support::dataset_class(&file, "empty_f64"), "double");
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(empty_f64_ds.attrs().unwrap()),
            "MATLAB_empty"
        ),
        1
    );
    assert_eq!(empty_f64_ds.read::<u64>().unwrap(), vec![0, 3]);

    let empty_complex_ds = file.dataset("empty_complex").unwrap();
    assert_eq!(support::dataset_class(&file, "empty_complex"), "int16");
    assert_eq!(empty_complex_ds.shape().unwrap(), vec![2, 0]);
    assert!(empty_complex_ds.read_raw().unwrap().is_empty());
}

#[cfg(feature = "num-complex")]
#[test]
fn num_complex_array_helpers_serialize_via_to_bytes() {
    use num_complex::Complex;

    #[derive(Serialize)]
    struct Capture {
        #[serde(serialize_with = "hdf5_pure_mat::complex::f64_array")]
        double_samples: Vec<Complex<f64>>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i16_array")]
        empty_i16: Vec<Complex<i16>>,
    }

    let bytes = hdf5_pure_mat::to_bytes(&Capture {
        double_samples: vec![Complex::new(1.5, -2.5), Complex::new(3.0, 4.0)],
        empty_i16: Vec::new(),
    })
    .unwrap();

    let file = support::open_verified(bytes);
    assert_eq!(support::dataset_class(&file, "double_samples"), "double");
    assert_eq!(
        file.dataset("double_samples").unwrap().shape().unwrap(),
        vec![1, 2]
    );
    let expected: Vec<u8> = [(1.5f64, -2.5f64), (3.0, 4.0)]
        .into_iter()
        .flat_map(|(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect();
    assert_eq!(
        file.dataset("double_samples").unwrap().read_raw().unwrap(),
        expected
    );

    assert_eq!(support::dataset_class(&file, "empty_i16"), "int16");
    assert_eq!(
        file.dataset("empty_i16").unwrap().shape().unwrap(),
        vec![0, 0]
    );
    assert!(
        file.dataset("empty_i16")
            .unwrap()
            .read_raw()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn complex_i16_roundtrips_through_json() {
    let value = ComplexI16::new(-12, 34);
    let json = serde_json::to_string(&value).unwrap();
    assert_eq!(json, r#"{"real":-12,"imag":34}"#);
    let parsed: ComplexI16 = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, value);
}

#[rstest]
#[case::reversed_strings([("imag", 34), ("real", -12)])]
#[case::strings_with_an_unknown_name([("real", -12), ("phase", 1), ("imag", 34)])]
#[case::bytes([
    (BytesDeserializer::new(b"real"), -12),
    (BytesDeserializer::new(b"imag"), 34),
])]
fn complex_i16_deserializes_from_map_keys<K, const N: usize>(#[case] entries: [(K, i16); N])
where
    K: IntoDeserializer<'static, ValueError>,
{
    assert_eq!(
        ComplexI16::deserialize(MapDeserializer::new(entries.into_iter())).unwrap(),
        ComplexI16::new(-12, 34)
    );
}

#[rstest]
#[case::integer(0_u64, "invalid type: integer `0`, expected a string")]
#[case::invalid_utf8(
    BytesDeserializer::new(b"\xff"),
    "invalid value: byte array, expected a string"
)]
#[case::unknown_string("phase", "missing field `real`")]
fn complex_i16_rejects_a_map_with_key(
    #[case] key: impl IntoDeserializer<'static, ValueError>,
    #[case] expected: &str,
) {
    let error =
        ComplexI16::deserialize(MapDeserializer::new([(key, 1_i16)].into_iter())).unwrap_err();
    assert_eq!(error.to_string(), expected);
}

#[test]
fn to_bytes_with_modern_strings_writes_string_object_and_mcos_subsystem() {
    #[derive(Serialize)]
    struct Payload {
        label: String,
    }

    let options = Options::with_modern_strings();
    let file = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(
            &Payload {
                label: String::from("hello"),
            },
            &options,
        )
        .unwrap(),
    );

    assert_eq!(support::dataset_class(&file, "label"), "string");
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(file.dataset("label").unwrap().attrs().unwrap()),
            "MATLAB_object_decode"
        ),
        3
    );
    assert_eq!(
        file.group("#subsystem#").unwrap().datasets().unwrap(),
        vec!["MCOS"]
    );
}

#[test]
fn to_bytes_default_null_policy_writes_empty_struct_for_none() {
    #[derive(Serialize)]
    struct Payload {
        maybe: Option<u32>,
    }

    let file = support::open_verified(hdf5_pure_mat::to_bytes(&Payload { maybe: None }).unwrap());

    assert_eq!(support::dataset_class(&file, "maybe"), "struct");
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(file.dataset("maybe").unwrap().attrs().unwrap()),
            "MATLAB_empty"
        ),
        1
    );
}

#[test]
fn to_bytes_null_policy_omit_excludes_none_field() {
    #[derive(Serialize)]
    struct Payload {
        maybe: Option<u32>,
    }

    let options = Options::default().with_null_policy(NullPolicy::Omit);
    let file = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(&Payload { maybe: None }, &options).unwrap(),
    );

    let missing_err = file.dataset("maybe").unwrap_err();
    test_util_hdf5::assertion::path_not_found(missing_err, "maybe");
}

#[test]
fn to_bytes_null_policy_error_rejects_none_field_and_root() {
    #[derive(Serialize)]
    struct Payload {
        maybe: Option<u32>,
    }

    let options = Options::default().with_null_policy(NullPolicy::Error);
    let err = hdf5_pure_mat::to_bytes_with_options(&Payload { maybe: None }, &options).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("null value, which the options reject")
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "unsupported for MAT v7.3: null value, which the options reject"
    );

    let root_err = hdf5_pure_mat::to_bytes_with_options(&None::<Payload>, &options).unwrap_err();
    assert!(
        matches!(
            root_err,
            MatError::UnsupportedType("null value, which the options reject")
        ),
        "{root_err:?}"
    );
}

#[test]
fn to_bytes_default_unit_variant_encoding_writes_variant_name() {
    #[derive(Serialize)]
    enum Mode {
        Fast,
    }

    #[derive(Serialize)]
    struct Payload {
        fast_mode: Mode,
    }

    let file = support::open_verified(
        hdf5_pure_mat::to_bytes(&Payload {
            fast_mode: Mode::Fast,
        })
        .unwrap(),
    );

    assert_eq!(support::dataset_class(&file, "fast_mode"), "char");
    assert_eq!(
        file.dataset("fast_mode").unwrap().read::<u16>().unwrap(),
        vec![
            u16::from(b'F'),
            u16::from(b'a'),
            u16::from(b's'),
            u16::from(b't'),
        ]
    );
}

#[test]
fn to_bytes_unit_variant_encoding_index_writes_u32_discriminants() {
    #[derive(Serialize)]
    enum Mode {
        Fast,
        Slow,
    }

    #[derive(Serialize)]
    struct Payload {
        fast_mode: Mode,
        slow_mode: Mode,
    }

    let options = Options::default().with_unit_variant_encoding(UnitVariantEncoding::Index);
    let file = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(
            &Payload {
                fast_mode: Mode::Fast,
                slow_mode: Mode::Slow,
            },
            &options,
        )
        .unwrap(),
    );

    assert_eq!(support::dataset_class(&file, "fast_mode"), "uint32");
    assert_eq!(
        file.dataset("fast_mode").unwrap().read::<u32>().unwrap(),
        vec![0]
    );
    assert_eq!(support::dataset_class(&file, "slow_mode"), "uint32");
    assert_eq!(
        file.dataset("slow_mode").unwrap().read::<u32>().unwrap(),
        vec![1]
    );
}

#[test]
fn to_bytes_empty_sequence_cell_with_zero_element_marker_writes_zero_shape_cell() {
    #[derive(Serialize)]
    struct Payload {
        empty: Vec<f64>,
    }

    let options = Options::default()
        .with_empty_sequence_policy(EmptySequencePolicy::Cell)
        .with_empty_marker_encoding(EmptyMarkerEncoding::ZeroElement);
    let file = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(&Payload { empty: Vec::new() }, &options).unwrap(),
    );

    assert_eq!(support::dataset_class(&file, "empty"), "cell");
    assert_eq!(file.dataset("empty").unwrap().shape().unwrap(), vec![0, 0]);
}

#[test]
fn to_bytes_rejects_invalid_matlab_map_keys_by_default() {
    let bad_names = BTreeMap::from([
        (String::from("1 bad"), 1.0_f64),
        (String::from("end"), 2.0_f64),
    ]);

    let err = hdf5_pure_mat::to_bytes_with_options(&bad_names, &Options::default()).unwrap_err();
    assert!(
        matches!(&err, MatError::Custom(msg) if msg.contains("invalid MATLAB name")),
        "{err:?}"
    );
}

#[test]
fn to_bytes_invalid_name_policy_sanitize_rewrites_invalid_map_keys() {
    let bad_names = BTreeMap::from([
        (String::from("1 bad"), 1.0_f64),
        (String::from("end"), 2.0_f64),
    ]);

    let options = Options::default().with_invalid_name_policy(InvalidNamePolicy::Sanitize);
    let file =
        support::open_verified(hdf5_pure_mat::to_bytes_with_options(&bad_names, &options).unwrap());

    assert_eq!(
        file.dataset("x1_bad").unwrap().read::<f64>().unwrap(),
        vec![1.0]
    );
    assert_eq!(
        file.dataset("end_").unwrap().read::<f64>().unwrap(),
        vec![2.0]
    );
}

#[test]
fn to_bytes_with_options_rejects_compression_on_v18() {
    #[derive(Serialize)]
    struct Data {
        values: Vec<f64>,
    }

    let options = Options::default().with_compression(Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: true,
    });
    let err = hdf5_pure_mat::to_bytes_with_options(
        &Data {
            values: vec![1.0, 2.0],
        },
        &options,
    )
    .unwrap_err();
    assert!(
        matches!(err, MatError::CompressionNeedsNewerFormat),
        "{err:?}"
    );
}

#[test]
fn root_and_unsupported_types_return_expected_errors() {
    #[derive(Serialize)]
    struct WithI128 {
        v: i128,
    }

    #[derive(Serialize)]
    struct WithU128 {
        v: u128,
    }

    #[derive(Serialize)]
    struct WithNonStringMap {
        nested: BTreeMap<i32, f64>,
    }

    #[derive(Serialize)]
    enum ComplexEnum {
        Pair(u32, u32),
    }

    #[derive(Serialize)]
    struct WithEnum {
        e: ComplexEnum,
    }

    let err = hdf5_pure_mat::to_bytes(&42u32).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");
    let err = hdf5_pure_mat::to_bytes(&vec![1.0f64, 2.0]).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");

    let mut bad_root_map = BTreeMap::new();
    bad_root_map.insert(1i32, 2.0f64);
    let err = hdf5_pure_mat::to_bytes(&bad_root_map).unwrap_err();
    assert!(
        matches!(&err, MatError::Custom(msg) if msg == "root map keys must be strings, got scalar"),
        "{err:?}"
    );

    let err = hdf5_pure_mat::to_bytes(&WithI128 { v: 1 }).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("i128 (MATLAB has no 128-bit integer)")
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "unsupported for MAT v7.3: i128 (MATLAB has no 128-bit integer)"
    );

    let err = hdf5_pure_mat::to_bytes(&WithU128 { v: 1 }).unwrap_err();
    assert!(matches!(err, MatError::UnsupportedType("u128")), "{err:?}");
    assert_eq!(err.to_string(), "unsupported for MAT v7.3: u128");

    let mut nested = BTreeMap::new();
    nested.insert(1, 2.0);
    let err = hdf5_pure_mat::to_bytes(&WithNonStringMap { nested }).unwrap_err();
    assert!(
        matches!(err, MatError::UnsupportedType("map with non-string keys")),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "unsupported for MAT v7.3: map with non-string keys"
    );

    let err = hdf5_pure_mat::to_bytes(&WithEnum {
        e: ComplexEnum::Pair(1, 2),
    })
    .unwrap_err();
    assert!(
        matches!(err, MatError::UnsupportedType("tuple enum variant")),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "unsupported for MAT v7.3: tuple enum variant"
    );
}

#[test]
fn opaque_views_deserialize_and_compute_derived_values() {
    let dt: MatDatetime = serde_json::from_str(
        r#"{"millis_utc":[1000.0, 2000.5],"sub_ms":[0.0, 0.25],"tz":"UTC","fmt":"yyyy"}"#,
    )
    .unwrap();
    assert_eq!(dt.tz.as_deref(), Some("UTC"));
    assert_eq!(dt.fmt.as_deref(), Some("yyyy"));
    assert_eq!(dt.nanoseconds(), vec![1_000_000_000.0, 2_000_750_000.0]);

    let dur: MatDuration = serde_json::from_str(r#"{"millis":[500.0, 1500.0],"fmt":"s"}"#).unwrap();
    assert_eq!(dur.seconds(), vec![0.5, 1.5]);

    let cat: MatCategorical = serde_json::from_str(
        r#"{"codes":[1, 0, 2, 9],"categories":["low","high"],"is_ordinal":true}"#,
    )
    .unwrap();
    assert!(cat.is_ordinal);
    assert!(!cat.is_protected);
    assert_eq!(
        cat.labels(),
        vec![
            Some(String::from("low")),
            None,
            Some(String::from("high")),
            None,
        ]
    );

    let enum_val: MatEnum =
        serde_json::from_str(r#"{"class_name":"Pkg.Color","names":["Red","Blue"]}"#).unwrap();
    assert_eq!(enum_val.len(), 2);
    assert!(!enum_val.is_empty());

    let empty_enum: MatEnum =
        serde_json::from_str(r#"{"class_name":"Pkg.Color","names":[]}"#).unwrap();
    assert!(empty_enum.is_empty());
}

#[rstest]
#[case::fraction(2.5, "invalid value: floating point `2.5`, expected a number of rows")]
#[case::negative(-1.0, "invalid value: floating point `-1.0`, expected a number of rows")]
#[case::above_the_largest_usize(
    1e20,
    "invalid value: floating point `1e+20`, expected a number of rows"
)]
fn mat_table_rejects_an_invalid_row_count(#[case] num_rows: f64, #[case] expected: &str) {
    let table = serde_json::json!({ "@__hdf5_pure_table_meta__": { "num_rows": num_rows } });
    let err = serde_json::from_value::<MatTable>(table).unwrap_err();
    assert_eq!(err.to_string(), expected);
}

#[test]
fn mat_table_deserializes_columns_and_metadata() {
    let table_json = r#"{
        "@__hdf5_pure_table_meta__": {
            "row_names": ["r1", "r2"],
            "num_rows": 2.0
        },
        "score": {"kind": "numeric", "value": {"rows": 2, "cols": 1, "data": [10.0, 20.0]}},
        "active": {"kind": "logical", "value": [true, false]},
        "city": {"kind": "text", "value": ["Oslo", "Bergen"]},
        "ts": {"kind": "datetime", "value": {"millis_utc": [1000.0, 2000.0]}},
        "dt": {"kind": "duration", "value": {"millis": [500.0, 1000.0]}},
        "cat": {"kind": "categorical", "value": {"codes": [1, 2], "categories": ["a", "b"]}},
        "extra": {"kind": "cell", "value": [1, 2]}
    }"#;

    let table: MatTable = serde_json::from_str(table_json).unwrap();
    assert_eq!(table.num_rows(), 2);
    assert_eq!(table.num_variables(), 7);
    assert_eq!(table.row_names(), &[String::from("r1"), String::from("r2")]);
    assert_eq!(
        table.variable_names().collect::<Vec<_>>(),
        vec!["score", "active", "city", "ts", "dt", "cat", "extra"]
    );
    assert_eq!(table.columns().count(), 7);

    let score = table.column("score").unwrap();
    assert_eq!(score.kind(), "numeric");
    assert_eq!(score.as_f64(), Some(&[10.0, 20.0][..]));
    assert_eq!(score.as_matrix().unwrap().rows(), 2);
    assert!(score.as_bool().is_none());

    assert_eq!(table.column("active").unwrap().kind(), "logical");
    assert_eq!(
        table.column("active").unwrap().as_bool(),
        Some(&[true, false][..])
    );

    assert_eq!(table.column("city").unwrap().kind(), "text");
    assert_eq!(
        table.column("city").unwrap().as_strings(),
        Some(&[String::from("Oslo"), String::from("Bergen")][..])
    );

    assert_eq!(table.column("ts").unwrap().kind(), "datetime");
    assert_eq!(
        table
            .column("ts")
            .unwrap()
            .as_datetime()
            .unwrap()
            .millis_utc,
        vec![1000.0, 2000.0]
    );

    assert_eq!(table.column("dt").unwrap().kind(), "duration");
    assert_eq!(
        table.column("dt").unwrap().as_duration().unwrap().millis,
        vec![500.0, 1000.0]
    );

    assert_eq!(table.column("cat").unwrap().kind(), "categorical");
    assert_eq!(
        table.column("cat").unwrap().as_categorical().unwrap().codes,
        vec![1, 2]
    );

    assert_eq!(table.column("extra").unwrap().kind(), "other");
    assert_eq!(table.column("extra"), Some(&MatColumn::Other));
    assert!(table.column("missing").is_none());
}

#[test]
fn mat_timetable_deserializes_row_times_and_columns() {
    let timetable_json = r#"{
        "@__hdf5_pure_table_meta__": {
            "row_times": {"kind": "datetime", "value": {"millis_utc": [1000.0, 2000.0]}}
        },
        "temp": {"kind": "numeric", "value": {"rows": 2, "cols": 1, "data": [21.5, 22.0]}}
    }"#;
    let timetable: MatTimetable = serde_json::from_str(timetable_json).unwrap();
    assert_eq!(timetable.num_rows(), 2);
    assert_eq!(timetable.num_variables(), 1);
    assert_eq!(timetable.variable_names().collect::<Vec<_>>(), vec!["temp"]);
    assert_eq!(timetable.columns().count(), 1);
    assert_eq!(
        timetable.column("temp").unwrap().as_f64(),
        Some(&[21.5, 22.0][..])
    );
    assert_eq!(
        timetable
            .row_times()
            .unwrap()
            .as_datetime()
            .unwrap()
            .millis_utc,
        vec![1000.0, 2000.0]
    );
}

#[test]
fn mat_column_rejects_value_before_kind() {
    let err = serde_json::from_str::<MatColumn>(r#"{"value": 1, "kind": "numeric"}"#).unwrap_err();
    assert!(err.to_string().contains("expected `kind` first"), "{err:?}");
}

#[cfg(feature = "std")]
#[test]
fn to_writer_and_to_writer_with_options_match_to_bytes() {
    #[derive(Serialize)]
    struct Sample {
        title: String,
        values: Vec<f64>,
    }

    let sample = Sample {
        title: String::from("stream"),
        values: vec![1.0, 2.0, 3.0],
    };

    let mut default_buf = Vec::new();
    hdf5_pure_mat::to_writer(&sample, &mut default_buf).unwrap();
    assert_eq!(default_buf, hdf5_pure_mat::to_bytes(&sample).unwrap());

    let options = Options::with_modern_strings()
        .with_one_dimensional_mode(OneDimensionalMode::RowVector)
        .with_string_class(StringClass::String);
    let mut options_buf = Vec::new();
    hdf5_pure_mat::to_writer_with_options(&sample, &options, &mut options_buf).unwrap();
    assert_eq!(
        options_buf,
        hdf5_pure_mat::to_bytes_with_options(&sample, &options).unwrap()
    );
}

#[cfg(feature = "fs")]
#[test]
fn to_file_and_to_file_with_options_write_verified_files_and_preserve_existing_on_error() {
    #[derive(Serialize)]
    struct Sample {
        label: String,
        data: Matrix<i32>,
    }

    let sample = Sample {
        label: String::from("disk"),
        data: Matrix::from_row_major(2, 2, vec![1, 2, 3, 4]),
    };

    let dir = tempfile::tempdir().unwrap();
    let default_path = dir.path().join("default.mat");
    hdf5_pure_mat::to_file(&sample, &default_path).unwrap();
    assert_eq!(
        std::fs::read(&default_path).unwrap(),
        hdf5_pure_mat::to_bytes(&sample).unwrap()
    );
    let opened = File::open(&default_path).unwrap();
    assert_eq!(
        opened.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![1, 3, 2, 4]
    );
    drop(opened);

    let options = Options::with_modern_strings();
    let options_path = dir.path().join("options.mat");
    hdf5_pure_mat::to_file_with_options(&sample, &options_path, &options).unwrap();
    assert_eq!(
        std::fs::read(&options_path).unwrap(),
        hdf5_pure_mat::to_bytes_with_options(&sample, &options).unwrap()
    );

    let guarded_path = dir.path().join("existing.mat");
    std::fs::write(&guarded_path, b"original bytes").unwrap();

    let mut non_string_keys = BTreeMap::new();
    non_string_keys.insert(1i32, 2.0f64);
    let err = hdf5_pure_mat::to_file(&non_string_keys, &guarded_path).unwrap_err();
    assert!(
        matches!(&err, MatError::Custom(msg) if msg == "root map keys must be strings, got scalar"),
        "{err:?}"
    );
    assert_eq!(std::fs::read(&guarded_path).unwrap(), b"original bytes");

    let mut invalid_matlab_name = BTreeMap::new();
    invalid_matlab_name.insert(String::from("1 bad"), 2.0f64);
    let err = hdf5_pure_mat::to_file_with_options(
        &invalid_matlab_name,
        &guarded_path,
        &Options::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, MatError::Custom(msg) if msg.contains("invalid MATLAB name")),
        "{err:?}"
    );
    assert_eq!(std::fs::read(&guarded_path).unwrap(), b"original bytes");

    let bad_compression = Options::default().with_compression(Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: false,
    });
    let err =
        hdf5_pure_mat::to_file_with_options(&sample, &guarded_path, &bad_compression).unwrap_err();
    assert!(
        matches!(err, MatError::CompressionNeedsNewerFormat),
        "{err:?}"
    );
    assert_eq!(std::fs::read(&guarded_path).unwrap(), b"original bytes");
}
