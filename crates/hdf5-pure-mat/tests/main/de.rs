use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, ErrorKind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hdf5_pure::{AttrValue, CompoundTypeBuilder, Error as Hdf5Error, FileBuilder, FormatError};
use hdf5_pure_mat::{
    Complex32, Complex64, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8, ComplexU16,
    ComplexU32, ComplexU64, EmptySequencePolicy, MatError, Matrix, NullPolicy, OneDimensionalMode,
    Options, StringClass, UnitVariantEncoding, complex, de, ser,
};
use serde::{Deserialize, Serialize};

struct TempMatPath {
    path: PathBuf,
}

impl TempMatPath {
    fn new(label: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("hdf5-pure-mat-de-{label}-{pid}-{id}.mat"));
        Self { path }
    }
}

impl Drop for TempMatPath {
    fn drop(&mut self) {
        fs::remove_file(&self.path).ok();
    }
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct AllScalars {
    flag: bool,
    val_f64: f64,
    val_f32: f32,
    val_i8: i8,
    val_i16: i16,
    val_i32: i32,
    val_i64: i64,
    val_u8: u8,
    val_u16: u16,
    val_u32: u32,
    val_u64: u64,
    letter: char,
    vec_u32: Vec<u32>,
    vec_f64: Vec<f64>,
}

#[test]
fn roundtrips_scalars_and_vectors_through_bytes_and_reader() {
    let original = AllScalars {
        flag: true,
        val_f64: -3.25,
        val_f32: 1.5,
        val_i8: -12,
        val_i16: -1_024,
        val_i32: -100_000,
        val_i64: -9_000_000_000,
        val_u8: 200,
        val_u16: 60_000,
        val_u32: 3_000_000_000,
        val_u64: 12_000_000_000,
        letter: 'Z',
        vec_u32: vec![1, 2, 3, 4],
        vec_f64: vec![0.5, 1.5, 2.5],
    };

    let bytes = ser::to_bytes(&original).unwrap();
    let from_slice: AllScalars = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(from_slice, original);

    let from_stream: AllScalars = hdf5_pure_mat::from_reader(Cursor::new(&bytes)).unwrap();
    assert_eq!(from_stream, original);

    let mut row_opts = Options::default();
    row_opts.one_dimensional_mode = OneDimensionalMode::RowVector;
    let row_bytes = ser::to_bytes_with_options(&original, &row_opts).unwrap();
    let from_row: AllScalars = de::from_bytes(&row_bytes).unwrap();
    assert_eq!(from_row, original);
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct MatrixSample {
    mat_f64: Matrix<f64>,
    mat_bool: Matrix<bool>,
    mat_i32: Matrix<i32>,
    empty_mat: Matrix<f64>,
    rows: Vec<Vec<i32>>,
}

#[test]
fn roundtrips_matrices_and_nested_row_vectors() {
    let original = MatrixSample {
        mat_f64: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        mat_bool: Matrix::from_row_major(2, 2, vec![true, false, false, true]),
        mat_i32: Matrix::from_row_major(3, 1, vec![10, 20, 30]),
        empty_mat: Matrix::from_row_major(0, 0, Vec::new()),
        rows: vec![vec![1, 2, 3], vec![4, 5, 6]],
    };

    let bytes = ser::to_bytes(&original).unwrap();
    let decoded: MatrixSample = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded.mat_f64, original.mat_f64);
    assert_eq!(decoded.mat_bool, original.mat_bool);
    assert_eq!(decoded.mat_i32, original.mat_i32);
    assert_eq!(decoded.rows, original.rows);
    assert_eq!(decoded.empty_mat, Matrix::from_row_major(1, 0, Vec::new()));
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct AllComplex {
    c64: Complex64,
    c32: Complex32,
    ci8: ComplexI8,
    ci16: ComplexI16,
    ci32: ComplexI32,
    ci64: ComplexI64,
    cu8: ComplexU8,
    cu16: ComplexU16,
    cu32: ComplexU32,
    cu64: ComplexU64,
    vec_i16: Vec<ComplexI16>,
    #[serde(serialize_with = "complex::i16_array")]
    bulk_i16: Vec<ComplexI16>,
    #[serde(serialize_with = "complex::i16_array")]
    bulk_empty: Vec<ComplexI16>,
    mat_c32: Matrix<Complex32>,
    empty_mat_c64: Matrix<Complex64>,
}

#[test]
fn roundtrips_complex_scalars_vectors_and_matrices() {
    let original = AllComplex {
        c64: Complex64::new(1.5, -2.5),
        c32: Complex32::new(-3.25, 4.75),
        ci8: ComplexI8::new(-5, 6),
        ci16: ComplexI16::new(-300, 400),
        ci32: ComplexI32::new(-100_000, 200_000),
        ci64: ComplexI64::new(-1_000_000_000, 2_000_000_000),
        cu8: ComplexU8::new(1, 2),
        cu16: ComplexU16::new(300, 400),
        cu32: ComplexU32::new(100_000, 200_000),
        cu64: ComplexU64::new(1_000_000_000, 2_000_000_000),
        vec_i16: vec![ComplexI16::new(-10, 20), ComplexI16::new(30, -40)],
        bulk_i16: vec![ComplexI16::new(7, -8), ComplexI16::new(-9, 10)],
        bulk_empty: Vec::new(),
        mat_c32: Matrix::from_row_major(
            2,
            2,
            vec![
                Complex32::new(1.0, 2.0),
                Complex32::new(3.0, 4.0),
                Complex32::new(5.0, 6.0),
                Complex32::new(7.0, 8.0),
            ],
        ),
        empty_mat_c64: Matrix::from_row_major(0, 0, Vec::new()),
    };

    let bytes = ser::to_bytes(&original).unwrap();
    let decoded: AllComplex = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, original);
}

#[cfg(feature = "num-complex")]
#[test]
fn roundtrips_num_complex_adapters() {
    #[derive(Serialize)]
    struct NumComplexInput {
        #[serde(serialize_with = "complex::f64_array")]
        f64_samples: Vec<num_complex::Complex<f64>>,
        #[serde(serialize_with = "complex::i16_array")]
        i16_samples: Vec<num_complex::Complex<i16>>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct ComplexOutput {
        f64_samples: Vec<Complex64>,
        i16_samples: Vec<ComplexI16>,
    }

    let input = NumComplexInput {
        f64_samples: vec![
            num_complex::Complex::new(1.25, -2.5),
            num_complex::Complex::new(3.75, 4.0),
        ],
        i16_samples: vec![
            num_complex::Complex::new(-12, 34),
            num_complex::Complex::new(56, -78),
        ],
    };

    let bytes = ser::to_bytes(&input).unwrap();
    let decoded: ComplexOutput = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(
        decoded,
        ComplexOutput {
            f64_samples: vec![Complex64::new(1.25, -2.5), Complex64::new(3.75, 4.0)],
            i16_samples: vec![ComplexI16::new(-12, 34), ComplexI16::new(56, -78)],
        }
    );
}

#[test]
fn rejects_mismatched_complex_component_class_for_non_empty_and_empty_datasets() {
    let f64_compound = CompoundTypeBuilder::new()
        .field("real", hdf5_pure::make_f64_type())
        .field("imag", hdf5_pure::make_f64_type())
        .build()
        .unwrap();

    let mut non_empty = FileBuilder::new();
    let mut raw = Vec::new();
    raw.extend_from_slice(&1.0f64.to_le_bytes());
    raw.extend_from_slice(&2.0f64.to_le_bytes());
    non_empty
        .create_dataset("z")
        .with_raw_data(f64_compound.clone(), raw, 1)
        .with_shape(&[1, 1])
        .set_attr("MATLAB_class", AttrValue::AsciiString("int16".into()));
    let non_empty_bytes = non_empty.finish().unwrap();

    #[derive(Debug, Deserialize)]
    struct Holder {
        #[expect(dead_code, reason = "field exists to trigger deserialization")]
        z: Vec<ComplexI16>,
    }

    let err = hdf5_pure_mat::from_bytes::<Holder>(&non_empty_bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "complex int16 dataset stores its real component as f64, \
         which is a different class than MATLAB_class claims"
    );

    let mut empty = FileBuilder::new();
    empty
        .create_dataset("z")
        .with_raw_data(f64_compound, Vec::new(), 0)
        .with_shape(&[0, 0])
        .set_attr("MATLAB_class", AttrValue::AsciiString("int16".into()))
        .set_attr("MATLAB_empty", AttrValue::U8(1));
    let empty_bytes = empty.finish().unwrap();

    let err = hdf5_pure_mat::from_bytes::<Holder>(&empty_bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "complex int16 dataset stores its real component as f64, \
         which is a different class than MATLAB_class claims"
    );
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Nested {
    label: String,
    value: i32,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
enum Mode {
    Fast,
    Accurate,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct StructAndCellSample {
    nested: Nested,
    cell_structs: Vec<Nested>,
    optional_cell: Vec<Option<f64>>,
    ragged: Vec<Vec<f64>>,
    mode: Mode,
}

#[test]
fn roundtrips_structs_nested_structs_cells_and_unit_variants() {
    let original = StructAndCellSample {
        nested: Nested {
            label: "inner".to_owned(),
            value: 42,
        },
        cell_structs: vec![
            Nested {
                label: "a".to_owned(),
                value: 1,
            },
            Nested {
                label: "b".to_owned(),
                value: 2,
            },
        ],
        optional_cell: vec![Some(1.0), None, Some(3.0)],
        ragged: vec![vec![1.0], vec![2.0, 3.0]],
        mode: Mode::Accurate,
    };

    let name_bytes = ser::to_bytes(&original).unwrap();
    let from_name: StructAndCellSample = hdf5_pure_mat::from_bytes(&name_bytes).unwrap();
    assert_eq!(from_name, original);

    let mut idx_opts = Options::default();
    idx_opts.unit_variant_encoding = UnitVariantEncoding::Index;
    let idx_bytes = ser::to_bytes_with_options(&original, &idx_opts).unwrap();
    let from_index: StructAndCellSample = hdf5_pure_mat::from_bytes(&idx_bytes).unwrap();
    assert_eq!(from_index, original);
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct StringSample {
    ascii: String,
    unicode: String,
    empty: String,
}

#[test]
fn roundtrips_char_and_modern_mcos_strings() {
    let original = StringSample {
        ascii: "hello".to_owned(),
        unicode: "αβγ-🦀".to_owned(),
        empty: String::new(),
    };

    let char_bytes = ser::to_bytes(&original).unwrap();
    let from_char: StringSample = hdf5_pure_mat::from_bytes(&char_bytes).unwrap();
    assert_eq!(from_char, original);

    let mut mcos_opts = Options::default();
    mcos_opts.string_class = StringClass::String;
    let mcos_bytes = ser::to_bytes_with_options(&original, &mcos_opts).unwrap();
    let from_mcos: StringSample = hdf5_pure_mat::from_bytes(&mcos_bytes).unwrap();
    assert_eq!(from_mcos, original);
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct EmptyAndNullSample {
    absent: Option<u32>,
    present: Option<u32>,
    empty_vec: Vec<f64>,
    unit_val: (),
}

#[test]
fn roundtrips_empty_and_null_policies() {
    let original = EmptyAndNullSample {
        absent: None,
        present: Some(9),
        empty_vec: Vec::new(),
        unit_val: (),
    };

    let default_bytes = ser::to_bytes(&original).unwrap();
    let decoded: EmptyAndNullSample = hdf5_pure_mat::from_bytes(&default_bytes).unwrap();
    assert_eq!(decoded, original);

    let mut cell_opts = Options::default();
    cell_opts.empty_sequence_policy = EmptySequencePolicy::Cell;
    let cell_bytes = ser::to_bytes_with_options(&original, &cell_opts).unwrap();
    let decoded_cell: EmptyAndNullSample = hdf5_pure_mat::from_bytes(&cell_bytes).unwrap();
    assert_eq!(decoded_cell, original);

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct OmitSample {
        #[serde(default)]
        absent: Option<u32>,
        present: u32,
    }

    let omit_original = OmitSample {
        absent: None,
        present: 5,
    };
    let mut omit_opts = Options::default();
    omit_opts.null_policy = NullPolicy::Omit;
    let omit_bytes = ser::to_bytes_with_options(&omit_original, &omit_opts).unwrap();
    let decoded_omit: OmitSample = hdf5_pure_mat::from_bytes(&omit_bytes).unwrap();
    assert_eq!(decoded_omit, omit_original);

    let json_val: serde_json::Value = hdf5_pure_mat::from_bytes(&default_bytes).unwrap();
    assert_eq!(json_val["absent"], serde_json::Value::Null);
    assert_eq!(json_val["present"], serde_json::json!(9));
}

#[test]
fn roundtrips_through_path_and_file_entry_points() {
    let original = Nested {
        label: "disk".to_owned(),
        value: 123,
    };

    let path_tmp = TempMatPath::new("path");
    ser::to_path(&original, &path_tmp.path).unwrap();
    let from_path: Nested = hdf5_pure_mat::from_path(&path_tmp.path).unwrap();
    assert_eq!(from_path, original);

    let file_tmp = TempMatPath::new("file");
    ser::to_file(&original, &file_tmp.path).unwrap();
    let from_file: Nested = hdf5_pure_mat::from_file(&file_tmp.path).unwrap();
    assert_eq!(from_file, original);

    let missing = TempMatPath::new("missing");
    let err = hdf5_pure_mat::from_path::<Nested, _>(&missing.path).unwrap_err();
    let MatError::Io(io_err) = err else {
        panic!("expected Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::NotFound);
}

#[test]
fn rejects_non_hdf5_bytes() {
    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, f64>>(b"not an hdf5 file").unwrap_err();
    assert!(
        matches!(
            err,
            MatError::Hdf5(Hdf5Error::Format(FormatError::SignatureNotFound))
        ),
        "{err:?}"
    );
}

#[test]
fn rejects_missing_required_struct_field() {
    #[derive(Serialize)]
    struct OnlyLabel {
        label: String,
    }
    let partial_bytes = ser::to_bytes(&OnlyLabel {
        label: "only".to_owned(),
    })
    .unwrap();
    let err = hdf5_pure_mat::from_bytes::<Nested>(&partial_bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom missing-field error, got {err:?}");
    };
    assert!(message.contains("missing field `value`"), "{message}");
}

#[test]
fn rejects_complex_scalar_component_width_mismatch() {
    #[derive(Serialize)]
    struct WithComplexI16 {
        z: ComplexI16,
    }
    #[derive(Debug, Deserialize)]
    struct ExpectComplex64 {
        #[expect(dead_code, reason = "field exists to trigger width mismatch")]
        z: Complex64,
    }
    let ci16_bytes = ser::to_bytes(&WithComplexI16 {
        z: ComplexI16::new(1, 2),
    })
    .unwrap();
    let err = hdf5_pure_mat::from_bytes::<ExpectComplex64>(&ci16_bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom complex width mismatch, got {err:?}");
    };
    assert_eq!(
        message,
        "expected a complex double value, got complex scalar"
    );
}

#[test]
fn rejects_unsupported_matlab_object_decode_class() {
    let mut unsupported_opaque = FileBuilder::new();
    unsupported_opaque
        .create_dataset("fn_handle")
        .with_u32_data(&[1])
        .set_attr(
            "MATLAB_class",
            AttrValue::AsciiString("function_handle".into()),
        )
        .set_attr("MATLAB_object_decode", AttrValue::I32(1));
    let opaque_bytes = unsupported_opaque.finish().unwrap();
    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, f64>>(&opaque_bytes).unwrap_err();
    let MatError::UnsupportedMatlabClass(class) = err else {
        panic!("expected UnsupportedMatlabClass, got {err:?}");
    };
    assert_eq!(class, "function_handle");
}

#[test]
fn rejects_reversed_complex_compound_field_order() {
    #[derive(Debug, Deserialize)]
    struct ExpectComplex64 {
        #[expect(dead_code, reason = "field exists to trigger deserialization")]
        z: Complex64,
    }
    let reversed_compound = CompoundTypeBuilder::new()
        .field("imag", hdf5_pure::make_f64_type())
        .field("real", hdf5_pure::make_f64_type())
        .build()
        .unwrap();
    let mut reversed_file = FileBuilder::new();
    let mut raw = Vec::new();
    raw.extend_from_slice(&1.0f64.to_le_bytes());
    raw.extend_from_slice(&2.0f64.to_le_bytes());
    reversed_file
        .create_dataset("z")
        .with_raw_data(reversed_compound, raw, 1)
        .with_shape(&[1, 1])
        .set_attr("MATLAB_class", AttrValue::AsciiString("double".into()));
    let reversed_bytes = reversed_file.finish().unwrap();
    let err = hdf5_pure_mat::from_bytes::<ExpectComplex64>(&reversed_bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom reversed-compound error, got {err:?}");
    };
    assert_eq!(
        message,
        "complex double compound is ordered {imag, real}, expected {real, imag}"
    );
}
