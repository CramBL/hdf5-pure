use std::collections::BTreeMap;

use hdf5_pure_core::{AttrValue, DeflateLevel, FormatError};
use hdf5_pure_engine::Error as Hdf5Error;
#[cfg(feature = "fs")]
use hdf5_pure_engine::File;
#[cfg(feature = "deflate")]
use hdf5_pure_engine::LibVer;
#[cfg(feature = "std")]
use hdf5_pure_mat::StringClass;
use hdf5_pure_mat::{
    Complex32, Complex64, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8, ComplexU16,
    ComplexU32, ComplexU64, Compression, EmptyMarkerEncoding, EmptySequencePolicy,
    InvalidNamePolicy, MatCategorical, MatColumn, MatDatetime, MatDuration, MatEnum, MatError,
    MatTable, MatTimetable, Matrix, NullPolicy, OneDimensionalMode, Options, UnitVariantEncoding,
};
use rstest::rstest;
use serde::Serialize;

use crate::support;

#[derive(Debug, PartialEq, Serialize)]
struct Nested {
    tag: String,
    count: u16,
}

#[derive(Debug, PartialEq, Serialize)]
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

#[test]
fn to_bytes_serializes_scalars_vectors_strings_and_nested_structs() {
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

    let file = support::open_verified(bytes);

    assert_eq!(support::dataset_class(&file, "flag"), "logical");
    assert_eq!(file.dataset("flag").unwrap().shape().unwrap(), vec![1, 1]);
    assert_eq!(file.dataset("flag").unwrap().read_u8().unwrap(), vec![1]);
    assert_eq!(
        support::i32_attr(
            &file.dataset("flag").unwrap().attrs().unwrap(),
            "MATLAB_int_decode"
        ),
        1
    );

    assert_eq!(support::dataset_class(&file, "f32_val"), "single");
    assert_eq!(
        file.dataset("f32_val").unwrap().read_f32().unwrap(),
        vec![-1.25]
    );
    assert_eq!(support::dataset_class(&file, "f64_val"), "double");
    assert_eq!(
        file.dataset("f64_val").unwrap().read_f64().unwrap(),
        vec![3.5]
    );
    assert_eq!(support::dataset_class(&file, "i8_val"), "int8");
    assert_eq!(file.dataset("i8_val").unwrap().read_i8().unwrap(), vec![-8]);
    assert_eq!(support::dataset_class(&file, "i16_val"), "int16");
    assert_eq!(
        file.dataset("i16_val").unwrap().read_i16().unwrap(),
        vec![-16]
    );
    assert_eq!(support::dataset_class(&file, "i32_val"), "int32");
    assert_eq!(
        file.dataset("i32_val").unwrap().read_i32().unwrap(),
        vec![-32]
    );
    assert_eq!(support::dataset_class(&file, "i64_val"), "int64");
    assert_eq!(
        file.dataset("i64_val").unwrap().read_i64().unwrap(),
        vec![-64]
    );
    assert_eq!(support::dataset_class(&file, "u8_val"), "uint8");
    assert_eq!(file.dataset("u8_val").unwrap().read_u8().unwrap(), vec![8]);
    assert_eq!(support::dataset_class(&file, "u16_val"), "uint16");
    assert_eq!(
        file.dataset("u16_val").unwrap().read_u16().unwrap(),
        vec![16]
    );
    assert_eq!(support::dataset_class(&file, "u32_val"), "uint32");
    assert_eq!(
        file.dataset("u32_val").unwrap().read_u32().unwrap(),
        vec![32]
    );
    assert_eq!(support::dataset_class(&file, "u64_val"), "uint64");
    assert_eq!(
        file.dataset("u64_val").unwrap().read_u64().unwrap(),
        vec![64]
    );

    assert_eq!(support::dataset_class(&file, "label"), "char");
    assert_eq!(file.dataset("label").unwrap().shape().unwrap(), vec![4, 1]);
    assert_eq!(
        file.dataset("label").unwrap().read_u16().unwrap(),
        vec![
            u16::from(b'r'),
            u16::from(b'u'),
            u16::from(b'n'),
            u16::from(b'1')
        ]
    );
    assert_eq!(
        support::i32_attr(
            &file.dataset("label").unwrap().attrs().unwrap(),
            "MATLAB_int_decode"
        ),
        2
    );

    assert_eq!(support::dataset_class(&file, "samples"), "double");
    assert_eq!(
        file.dataset("samples").unwrap().shape().unwrap(),
        vec![1, 3]
    );
    assert_eq!(
        file.dataset("samples").unwrap().read_f64().unwrap(),
        vec![1.0, 2.0, 3.0]
    );

    assert_eq!(support::group_class(&file, "nested"), "struct");
    assert_eq!(
        file.group("nested")
            .unwrap()
            .attrs()
            .unwrap()
            .get("MATLAB_fields"),
        Some(&AttrValue::VarLenAsciiCharArray(vec![
            String::from("tag"),
            String::from("count"),
        ]))
    );
    assert_eq!(
        file.dataset("nested/count").unwrap().read_u16().unwrap(),
        vec![7]
    );
}

#[test]
fn matrix_serializes_column_major_and_preserves_empty_shapes() {
    #[derive(Serialize)]
    struct Matrices {
        f64_mat: Matrix<f64>,
        bool_mat: Matrix<bool>,
        complex_mat: Matrix<ComplexI16>,
        empty_f64: Matrix<f64>,
        empty_complex: Matrix<ComplexI16>,
    }

    let z = Matrix::<i32>::zeros(2, 3);
    assert_eq!(z.rows(), 2);
    assert_eq!(z.cols(), 3);
    assert_eq!(z.data(), &[0, 0, 0, 0, 0, 0]);
    assert_eq!(z.into_data(), vec![0; 6]);

    let value = Matrices {
        f64_mat: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        bool_mat: Matrix::from_row_major(2, 2, vec![true, false, false, true]),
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

    let f64_ds = file.dataset("f64_mat").unwrap();
    assert_eq!(support::dataset_class(&file, "f64_mat"), "double");
    assert_eq!(f64_ds.shape().unwrap(), vec![3, 2]);
    assert_eq!(
        f64_ds.read_f64().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let bool_ds = file.dataset("bool_mat").unwrap();
    assert_eq!(support::dataset_class(&file, "bool_mat"), "logical");
    assert_eq!(bool_ds.shape().unwrap(), vec![2, 2]);
    assert_eq!(bool_ds.read_u8().unwrap(), vec![1, 0, 0, 1]);

    let complex_ds = file.dataset("complex_mat").unwrap();
    assert_eq!(support::dataset_class(&file, "complex_mat"), "int16");
    assert_eq!(complex_ds.shape().unwrap(), vec![2, 2]);
    let expected_complex: Vec<u8> = [(1i16, -1i16), (3, -3), (2, -2), (4, -4)]
        .into_iter()
        .flat_map(|(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
        .collect();
    assert_eq!(complex_ds.read_raw().unwrap(), expected_complex);

    let empty_f64_ds = file.dataset("empty_f64").unwrap();
    assert_eq!(support::dataset_class(&file, "empty_f64"), "double");
    assert_eq!(
        support::u32_attr(&empty_f64_ds.attrs().unwrap(), "MATLAB_empty"),
        1
    );
    assert_eq!(empty_f64_ds.read_u64().unwrap(), vec![0, 3]);

    let empty_complex_ds = file.dataset("empty_complex").unwrap();
    assert_eq!(support::dataset_class(&file, "empty_complex"), "int16");
    assert_eq!(empty_complex_ds.shape().unwrap(), vec![2, 0]);
    assert!(empty_complex_ds.read_raw().unwrap().is_empty());
}

#[test]
fn complex_array_helpers_match_elementwise_serialization_for_all_classes() {
    #[derive(Serialize)]
    struct Elementwise {
        c64: Vec<Complex64>,
        c32: Vec<Complex32>,
        ci64: Vec<ComplexI64>,
        ci32: Vec<ComplexI32>,
        ci16: Vec<ComplexI16>,
        ci8: Vec<ComplexI8>,
        cu64: Vec<ComplexU64>,
        cu32: Vec<ComplexU32>,
        cu16: Vec<ComplexU16>,
        cu8: Vec<ComplexU8>,
    }

    #[derive(Serialize)]
    struct Bulk {
        #[serde(serialize_with = "hdf5_pure_mat::complex::f64_array")]
        c64: Vec<Complex64>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::f32_array")]
        c32: Vec<Complex32>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i64_array")]
        ci64: Vec<ComplexI64>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i32_array")]
        ci32: Vec<ComplexI32>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i16_array")]
        ci16: Vec<ComplexI16>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i8_array")]
        ci8: Vec<ComplexI8>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::u64_array")]
        cu64: Vec<ComplexU64>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::u32_array")]
        cu32: Vec<ComplexU32>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::u16_array")]
        cu16: Vec<ComplexU16>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::u8_array")]
        cu8: Vec<ComplexU8>,
    }

    let c64 = vec![Complex64::new(1.5, -2.5)];
    let c32 = vec![Complex32::new(0.25, -0.75)];
    let ci64 = vec![ComplexI64::new(i64::MIN, i64::MAX)];
    let ci32 = vec![ComplexI32::new(-100, 200)];
    let ci16 = vec![ComplexI16::new(-10, 20), ComplexI16::new(30, -40)];
    let ci8 = vec![ComplexI8::new(-1, 2)];
    let cu64 = vec![ComplexU64::new(1, u64::MAX)];
    let cu32 = vec![ComplexU32::new(3, 4)];
    let cu16 = vec![ComplexU16::new(5, 6)];
    let cu8 = vec![ComplexU8::new(7, 8)];

    let elementwise_bytes = hdf5_pure_mat::to_bytes(&Elementwise {
        c64: c64.clone(),
        c32: c32.clone(),
        ci64: ci64.clone(),
        ci32: ci32.clone(),
        ci16: ci16.clone(),
        ci8: ci8.clone(),
        cu64: cu64.clone(),
        cu32: cu32.clone(),
        cu16: cu16.clone(),
        cu8: cu8.clone(),
    })
    .unwrap();

    let bulk_bytes = hdf5_pure_mat::to_bytes(&Bulk {
        c64,
        c32,
        ci64,
        ci32,
        ci16,
        ci8,
        cu64,
        cu32,
        cu16,
        cu8,
    })
    .unwrap();

    assert_eq!(bulk_bytes, elementwise_bytes);

    let file = support::open_verified(bulk_bytes);
    for (name, class) in [
        ("c64", "double"),
        ("c32", "single"),
        ("ci64", "int64"),
        ("ci32", "int32"),
        ("ci16", "int16"),
        ("ci8", "int8"),
        ("cu64", "uint64"),
        ("cu32", "uint32"),
        ("cu16", "uint16"),
        ("cu8", "uint8"),
    ] {
        assert_eq!(support::dataset_class(&file, name), class);
    }
    assert_eq!(file.dataset("ci16").unwrap().shape().unwrap(), vec![1, 2]);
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
#[case::column_vector(OneDimensionalMode::ColumnVector, vec![1, 3])]
#[case::row_vector(OneDimensionalMode::RowVector, vec![3, 1])]
fn to_bytes_with_options_honors_one_dimensional_mode(
    #[case] mode: OneDimensionalMode,
    #[case] expected_shape: Vec<u64>,
) {
    #[derive(Serialize)]
    struct Item {
        v: i32,
    }
    #[derive(Serialize)]
    struct Root {
        numbers: Vec<f64>,
        complex: Vec<Complex64>,
        cells: Vec<Item>,
    }

    let payload = Root {
        numbers: vec![1.0, 2.0, 3.0],
        complex: vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
        ],
        cells: vec![Item { v: 1 }, Item { v: 2 }, Item { v: 3 }],
    };

    let options = Options::default().with_one_dimensional_mode(mode);
    let file =
        support::open_verified(hdf5_pure_mat::to_bytes_with_options(&payload, &options).unwrap());

    assert_eq!(
        file.dataset("numbers").unwrap().shape().unwrap(),
        expected_shape
    );
    assert_eq!(
        file.dataset("complex").unwrap().shape().unwrap(),
        expected_shape
    );
    assert_eq!(
        file.dataset("cells").unwrap().shape().unwrap(),
        expected_shape
    );
}

#[test]
fn to_bytes_with_options_honors_string_class_null_variant_empty_and_name_policies() {
    #[derive(Serialize)]
    enum Mode {
        Fast,
        Slow,
    }

    #[derive(Serialize)]
    struct Record {
        label: String,
        maybe: Option<u32>,
        fast_mode: Mode,
        slow_mode: Mode,
        empty: Vec<f64>,
    }

    let record = Record {
        label: String::from("hello"),
        maybe: None,
        fast_mode: Mode::Fast,
        slow_mode: Mode::Slow,
        empty: Vec::new(),
    };

    let options = Options::with_modern_strings()
        .with_null_policy(NullPolicy::Omit)
        .with_unit_variant_encoding(UnitVariantEncoding::Index)
        .with_empty_sequence_policy(EmptySequencePolicy::Cell)
        .with_empty_marker_encoding(EmptyMarkerEncoding::ZeroElement);
    let file =
        support::open_verified(hdf5_pure_mat::to_bytes_with_options(&record, &options).unwrap());

    assert_eq!(support::dataset_class(&file, "label"), "string");
    assert_eq!(
        support::i32_attr(
            &file.dataset("label").unwrap().attrs().unwrap(),
            "MATLAB_object_decode"
        ),
        3
    );
    let missing_err = file.dataset("maybe").unwrap_err();
    assert!(
        matches!(&missing_err, Hdf5Error::Format(FormatError::PathNotFound(path)) if path == "maybe"),
        "{missing_err:?}"
    );
    assert_eq!(support::dataset_class(&file, "fast_mode"), "uint32");
    assert_eq!(
        file.dataset("fast_mode").unwrap().read_u32().unwrap(),
        vec![0]
    );
    assert_eq!(support::dataset_class(&file, "slow_mode"), "uint32");
    assert_eq!(
        file.dataset("slow_mode").unwrap().read_u32().unwrap(),
        vec![1]
    );
    assert_eq!(support::dataset_class(&file, "empty"), "cell");
    assert_eq!(file.dataset("empty").unwrap().shape().unwrap(), vec![0, 0]);
    assert_eq!(
        file.group("#subsystem#").unwrap().datasets().unwrap(),
        vec!["MCOS"]
    );

    let named = support::open_verified(hdf5_pure_mat::to_bytes(&record).unwrap());
    assert_eq!(support::dataset_class(&named, "fast_mode"), "char");
    assert_eq!(
        named.dataset("fast_mode").unwrap().read_u16().unwrap(),
        vec![
            u16::from(b'F'),
            u16::from(b'a'),
            u16::from(b's'),
            u16::from(b't')
        ]
    );
    assert_eq!(support::dataset_class(&named, "maybe"), "struct");
    assert_eq!(
        support::u32_attr(
            &named.dataset("maybe").unwrap().attrs().unwrap(),
            "MATLAB_empty"
        ),
        1
    );

    let error_null = Options::default().with_null_policy(NullPolicy::Error);
    let err = hdf5_pure_mat::to_bytes_with_options(&record, &error_null).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("null value under NullPolicy::Error")
        ),
        "{err:?}"
    );
    let root_err = hdf5_pure_mat::to_bytes_with_options(&None::<Record>, &error_null).unwrap_err();
    assert!(
        matches!(
            root_err,
            MatError::UnsupportedType("null value under NullPolicy::Error")
        ),
        "{root_err:?}"
    );

    let mut bad_names = BTreeMap::new();
    bad_names.insert(String::from("1 bad"), 1.0f64);
    bad_names.insert(String::from("end"), 2.0f64);

    let err = hdf5_pure_mat::to_bytes_with_options(&bad_names, &Options::default()).unwrap_err();
    assert!(
        matches!(&err, MatError::Custom(msg) if msg.contains("invalid MATLAB name")),
        "{err:?}"
    );

    let sanitized_opts = Options::default().with_invalid_name_policy(InvalidNamePolicy::Sanitize);
    let sanitized = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(&bad_names, &sanitized_opts).unwrap(),
    );
    assert_eq!(
        sanitized.dataset("x1_bad").unwrap().read_f64().unwrap(),
        vec![1.0]
    );
    assert_eq!(
        sanitized.dataset("end_").unwrap().read_f64().unwrap(),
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

#[cfg(feature = "deflate")]
#[test]
fn to_bytes_with_options_compresses_with_v110() {
    #[derive(Serialize)]
    struct Data {
        values: Vec<f64>,
    }

    let options = Options::default()
        .with_compression(Compression::Deflate {
            level: DeflateLevel::Six,
            shuffle: true,
        })
        .with_libver(LibVer::V110);
    let file = support::open_verified(
        hdf5_pure_mat::to_bytes_with_options(
            &Data {
                values: vec![1.0; 128],
            },
            &options,
        )
        .unwrap(),
    );
    assert_eq!(
        file.dataset("values").unwrap().read_f64().unwrap(),
        vec![1.0; 128]
    );
}

#[test]
fn cell_arrays_intern_heterogeneous_and_optional_elements_under_refs() {
    #[derive(Serialize)]
    struct Point {
        x: f64,
    }
    #[derive(Serialize)]
    struct Root {
        ragged: Vec<Vec<f64>>,
        optionals: Vec<Option<Point>>,
        grid: Vec<Vec<i16>>,
    }

    let payload = Root {
        ragged: vec![vec![1.0], vec![2.0, 3.0]],
        optionals: vec![Some(Point { x: 4.5 }), None],
        grid: vec![vec![1, 2], vec![3, 4]],
    };

    let file = support::open_verified(hdf5_pure_mat::to_bytes(&payload).unwrap());
    assert_eq!(support::dataset_class(&file, "ragged"), "cell");
    assert_eq!(file.dataset("ragged").unwrap().shape().unwrap(), vec![1, 2]);
    assert_eq!(support::dataset_class(&file, "optionals"), "cell");
    assert_eq!(
        file.dataset("optionals").unwrap().shape().unwrap(),
        vec![1, 2]
    );
    let refs = file.group("#refs#").unwrap();
    assert_eq!(refs.datasets().unwrap().len(), 3);
    assert_eq!(refs.groups().unwrap().len(), 1);

    assert_eq!(support::dataset_class(&file, "grid"), "int16");
    assert_eq!(file.dataset("grid").unwrap().shape().unwrap(), vec![2, 2]);
    assert_eq!(
        file.dataset("grid").unwrap().read_i16().unwrap(),
        vec![1, 3, 2, 4]
    );
}

#[test]
fn root_and_unsupported_types_return_expected_errors() {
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

    #[derive(Serialize)]
    struct WithI128 {
        v: i128,
    }
    let err = hdf5_pure_mat::to_bytes(&WithI128 { v: 1 }).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("i128 (MATLAB has no 128-bit integer)")
        ),
        "{err:?}"
    );

    #[derive(Serialize)]
    enum ComplexEnum {
        Pair(u32, u32),
    }
    #[derive(Serialize)]
    struct WithEnum {
        e: ComplexEnum,
    }
    let err = hdf5_pure_mat::to_bytes(&WithEnum {
        e: ComplexEnum::Pair(1, 2),
    })
    .unwrap_err();
    assert!(
        matches!(err, MatError::UnsupportedType("tuple enum variant")),
        "{err:?}"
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

#[test]
fn mat_table_and_timetable_deserialize_columns_and_metadata() {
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
        opened.dataset("data").unwrap().read_i32().unwrap(),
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
