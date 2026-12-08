use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hdf5_pure::{AttrValue, Error as Hdf5Error, File, FormatError};
use hdf5_pure_mat::{
    Complex32, Complex64, ComplexI16, EmptySequencePolicy, InvalidNamePolicy, MatError, Matrix,
    NullPolicy, OneDimensionalMode, Options, StringClass, UnitVariantEncoding, complex, ser,
    userblock, utf16,
};
use serde::Serialize;

struct TempMatPath {
    path: PathBuf,
}

impl TempMatPath {
    fn new(label: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("hdf5-pure-mat-ser-{label}-{pid}-{id}.mat"));
        Self { path }
    }
}

impl Drop for TempMatPath {
    fn drop(&mut self) {
        fs::remove_file(&self.path).ok();
    }
}

fn read_class(file: &File, path: &str) -> String {
    let attrs = file.dataset(path).unwrap().attrs().unwrap();
    match &attrs["MATLAB_class"] {
        AttrValue::AsciiString(s) => s.clone(),
        other => panic!("expected AsciiString MATLAB_class, got {other:?}"),
    }
}

#[derive(Serialize)]
struct Nested {
    label: String,
    value: i32,
}

#[derive(Serialize)]
enum Mode {
    Fast,
    Accurate,
}

#[derive(Serialize)]
struct FullSample {
    flag: bool,
    scalar_f64: f64,
    scalar_i16: i16,
    vec_u32: Vec<u32>,
    empty_vec: Vec<f64>,
    matrix_f64: Matrix<f64>,
    matrix_bool: Matrix<bool>,
    empty_matrix: Matrix<f64>,
    rows_i32: Vec<Vec<i32>>,
    complex_scalar: Complex64,
    complex_vec: Vec<ComplexI16>,
    #[serde(serialize_with = "complex::i16_array")]
    complex_bulk: Vec<ComplexI16>,
    #[serde(serialize_with = "complex::i16_array")]
    complex_bulk_empty: Vec<ComplexI16>,
    complex_matrix: Matrix<Complex32>,
    text: String,
    empty_text: String,
    nested: Nested,
    absent: Option<u32>,
    cell_structs: Vec<Nested>,
    ragged_cell: Vec<Vec<f64>>,
    optional_cell: Vec<Option<f64>>,
    mode: Mode,
}

fn sample_payload() -> FullSample {
    FullSample {
        flag: true,
        scalar_f64: 2.5,
        scalar_i16: -42,
        vec_u32: vec![10, 20, 30],
        empty_vec: Vec::new(),
        matrix_f64: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        matrix_bool: Matrix::from_row_major(2, 2, vec![true, false, false, true]),
        empty_matrix: Matrix::from_row_major(0, 3, Vec::new()),
        rows_i32: vec![vec![1, 2], vec![3, 4]],
        complex_scalar: Complex64::new(1.5, -2.5),
        complex_vec: vec![ComplexI16::new(-10, 20), ComplexI16::new(30, -40)],
        complex_bulk: vec![ComplexI16::new(-10, 20), ComplexI16::new(30, -40)],
        complex_bulk_empty: Vec::new(),
        complex_matrix: Matrix::from_row_major(
            2,
            2,
            vec![
                Complex32::new(1.0, 2.0),
                Complex32::new(3.0, 4.0),
                Complex32::new(5.0, 6.0),
                Complex32::new(7.0, 8.0),
            ],
        ),
        text: "hello".to_owned(),
        empty_text: String::new(),
        nested: Nested {
            label: "run1".to_owned(),
            value: 7,
        },
        absent: None,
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
        ragged_cell: vec![vec![1.0], vec![2.0, 3.0]],
        optional_cell: vec![Some(4.0), None],
        mode: Mode::Accurate,
    }
}

#[test]
fn default_and_with_options_entry_points_emit_identical_bytes() {
    let payload = sample_payload();
    let default_opts = Options::default();

    let bytes = hdf5_pure_mat::to_bytes(&payload).unwrap();
    userblock::verify_header(&bytes).unwrap();
    let userblock_len = usize::try_from(userblock::USERBLOCK_SIZE).unwrap();
    assert!(hdf5_pure::is_hdf5_bytes(&bytes[userblock_len..]));

    assert_eq!(bytes, ser::to_bytes(&payload).unwrap());

    let mut streamed = Vec::new();
    hdf5_pure_mat::to_writer(&payload, &mut streamed).unwrap();
    assert_eq!(bytes, streamed);

    let file_path = TempMatPath::new("to-file");
    hdf5_pure_mat::to_file(&payload, &file_path.path).unwrap();
    assert_eq!(bytes, fs::read(&file_path.path).unwrap());

    let path_dest = TempMatPath::new("to-path");
    hdf5_pure_mat::to_path(&payload, &path_dest.path).unwrap();
    assert_eq!(bytes, fs::read(&path_dest.path).unwrap());

    let opts_bytes = hdf5_pure_mat::to_bytes_with_options(&payload, &default_opts).unwrap();
    assert_eq!(
        opts_bytes,
        ser::to_bytes_with_options(&payload, &default_opts).unwrap()
    );

    let mut streamed_opts = Vec::new();
    hdf5_pure_mat::to_writer_with_options(&payload, &default_opts, &mut streamed_opts).unwrap();
    assert_eq!(opts_bytes, streamed_opts);

    let file_opts_path = TempMatPath::new("to-file-opts");
    hdf5_pure_mat::to_file_with_options(&payload, &file_opts_path.path, &default_opts).unwrap();
    assert_eq!(opts_bytes, fs::read(&file_opts_path.path).unwrap());

    let path_opts_dest = TempMatPath::new("to-path-opts");
    hdf5_pure_mat::to_path_with_options(&payload, &path_opts_dest.path, &default_opts).unwrap();
    assert_eq!(opts_bytes, fs::read(&path_opts_dest.path).unwrap());

    #[derive(Serialize)]
    struct ByteIdentical {
        flag: bool,
        scalar_f64: f64,
        vec_u32: Vec<u32>,
        matrix_f64: Matrix<f64>,
        empty_matrix: Matrix<f64>,
        complex_scalar: Complex64,
        complex_vec: Vec<ComplexI16>,
        #[serde(serialize_with = "complex::i16_array")]
        complex_bulk_empty: Vec<ComplexI16>,
        complex_matrix: Matrix<Complex32>,
        text: String,
        nested: Nested,
        absent: Option<u32>,
        cell_structs: Vec<Nested>,
    }

    let identical = ByteIdentical {
        flag: true,
        scalar_f64: 2.5,
        vec_u32: vec![10, 20, 30],
        matrix_f64: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        empty_matrix: Matrix::from_row_major(0, 3, Vec::new()),
        complex_scalar: Complex64::new(1.5, -2.5),
        complex_vec: vec![ComplexI16::new(-10, 20), ComplexI16::new(30, -40)],
        complex_bulk_empty: Vec::new(),
        complex_matrix: Matrix::from_row_major(
            2,
            1,
            vec![Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)],
        ),
        text: "hello".to_owned(),
        nested: Nested {
            label: "run1".to_owned(),
            value: 7,
        },
        absent: None,
        cell_structs: vec![Nested {
            label: "a".to_owned(),
            value: 1,
        }],
    };
    assert_eq!(
        hdf5_pure_mat::to_bytes(&identical).unwrap(),
        hdf5_pure_mat::to_bytes_with_options(&identical, &default_opts).unwrap()
    );

    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(read_class(&file, "flag"), "logical");
    assert_eq!(
        file.dataset("scalar_f64").unwrap().read_f64().unwrap(),
        vec![2.5]
    );
    assert_eq!(
        file.dataset("vec_u32").unwrap().shape().unwrap(),
        vec![1, 3]
    );
    assert_eq!(
        file.dataset("matrix_f64").unwrap().shape().unwrap(),
        vec![3, 2]
    );
    assert_eq!(
        file.dataset("matrix_f64").unwrap().read_f64().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(
        file.dataset("empty_matrix").unwrap().read_u64().unwrap(),
        vec![0, 3]
    );
    assert_eq!(
        file.dataset("text").unwrap().read_u16().unwrap(),
        utf16::encode_utf16("hello")
    );
    assert_eq!(
        file.dataset("mode").unwrap().read_u16().unwrap(),
        utf16::encode_utf16("Accurate")
    );
    assert_eq!(read_class(&file, "absent"), "struct");
    assert_eq!(
        file.dataset("absent").unwrap().attrs().unwrap()["MATLAB_empty"],
        AttrValue::U32(1)
    );
    assert_eq!(read_class(&file, "complex_vec"), "int16");
    assert_eq!(read_class(&file, "complex_bulk"), "int16");
    assert_eq!(
        file.dataset("complex_vec").unwrap().read_raw().unwrap(),
        file.dataset("complex_bulk").unwrap().read_raw().unwrap()
    );
    assert_eq!(read_class(&file, "complex_bulk_empty"), "int16");
    assert_eq!(
        file.dataset("complex_bulk_empty").unwrap().shape().unwrap(),
        vec![0, 0]
    );
    assert_eq!(read_class(&file, "cell_structs"), "cell");
    assert_eq!(read_class(&file, "ragged_cell"), "cell");
    assert_eq!(read_class(&file, "optional_cell"), "cell");
    assert_eq!(
        file.group("nested").unwrap().attrs().unwrap()["MATLAB_class"],
        AttrValue::AsciiString("struct".to_owned())
    );
    assert_eq!(
        file.group("nested")
            .unwrap()
            .dataset("value")
            .unwrap()
            .read_i32()
            .unwrap(),
        vec![7]
    );
}

#[test]
fn root_map_serializes_each_entry_as_variable() {
    let mut map = BTreeMap::new();
    map.insert("alpha".to_owned(), 10i32);
    map.insert("beta".to_owned(), 20i32);

    let bytes = hdf5_pure_mat::to_bytes(&map).unwrap();
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.dataset("alpha").unwrap().read_i32().unwrap(), vec![10]);
    assert_eq!(file.dataset("beta").unwrap().read_i32().unwrap(), vec![20]);
}

#[test]
fn options_control_vector_orientation_strings_nulls_empty_sequences_and_enums() {
    #[derive(Serialize)]
    struct Configured {
        samples: Vec<f64>,
        greeting: String,
        missing: Option<u32>,
        empty_seq: Vec<f64>,
        empty_mat: Matrix<f64>,
        mode: Mode,
    }

    let value = Configured {
        samples: vec![1.0, 2.0, 3.0],
        greeting: "hi".to_owned(),
        missing: None,
        empty_seq: Vec::new(),
        empty_mat: Matrix::from_row_major(0, 2, Vec::new()),
        mode: Mode::Accurate,
    };

    let mut options = Options::default();
    options.one_dimensional_mode = OneDimensionalMode::RowVector;
    options.string_class = StringClass::String;
    options.null_policy = NullPolicy::Omit;
    options.empty_sequence_policy = EmptySequencePolicy::Cell;
    options.unit_variant_encoding = UnitVariantEncoding::Index;

    let bytes = hdf5_pure_mat::to_bytes_with_options(&value, &options).unwrap();
    let file = File::from_bytes(bytes).unwrap();

    assert_eq!(
        file.dataset("samples").unwrap().shape().unwrap(),
        vec![3, 1]
    );
    assert_eq!(read_class(&file, "greeting"), "string");
    assert_eq!(
        file.group("#subsystem#").unwrap().datasets().unwrap(),
        vec!["MCOS"]
    );
    let missing_err = file.dataset("missing").unwrap_err();
    let Hdf5Error::Format(FormatError::PathNotFound(path)) = &missing_err else {
        panic!("expected PathNotFound, got {missing_err:?}");
    };
    assert_eq!(path, "missing");
    assert_eq!(read_class(&file, "empty_seq"), "cell");
    assert_eq!(read_class(&file, "empty_mat"), "double");
    assert_eq!(file.dataset("mode").unwrap().read_u32().unwrap(), vec![1]);
}

#[test]
fn root_rejects_non_struct_values() {
    let err = hdf5_pure_mat::to_bytes(&42u32).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");

    let err = hdf5_pure_mat::to_bytes(&vec![1.0f64, 2.0]).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");

    let err = hdf5_pure_mat::to_bytes(&Mode::Fast).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");
}

#[test]
fn serializer_rejects_unsupported_types_and_null_policy_error() {
    #[derive(Serialize)]
    struct WithI128 {
        x: i128,
    }

    #[derive(Serialize)]
    struct WithNone {
        x: Option<u32>,
    }

    #[derive(Serialize)]
    enum NonUnit {
        Tagged(u32),
    }

    #[derive(Serialize)]
    struct WithNonUnit {
        x: NonUnit,
    }

    let err = hdf5_pure_mat::to_bytes(&WithI128 { x: 1 }).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("i128 (MATLAB has no 128-bit integer)")
        ),
        "{err:?}"
    );

    let err = hdf5_pure_mat::to_bytes(&WithNonUnit {
        x: NonUnit::Tagged(1),
    })
    .unwrap_err();
    assert!(
        matches!(err, MatError::UnsupportedType("newtype enum variant")),
        "{err:?}"
    );

    let mut err_opts = Options::default();
    err_opts.null_policy = NullPolicy::Error;
    let err = hdf5_pure_mat::to_bytes_with_options(&WithNone { x: None }, &err_opts).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("null value under NullPolicy::Error")
        ),
        "{err:?}"
    );

    let root_null_err =
        hdf5_pure_mat::to_bytes_with_options(&None::<WithNone>, &err_opts).unwrap_err();
    assert!(
        matches!(
            root_null_err,
            MatError::UnsupportedType("null value under NullPolicy::Error")
        ),
        "{root_null_err:?}"
    );
}

#[test]
fn serializer_rejects_invalid_matlab_name_under_error_policy() {
    let mut bad_map = BTreeMap::new();
    bad_map.insert("1invalid".to_owned(), 1.0f64);
    let mut invalid_opts = Options::default();
    invalid_opts.invalid_name_policy = InvalidNamePolicy::Error;
    let err = hdf5_pure_mat::to_bytes_with_options(&bad_map, &invalid_opts).unwrap_err();
    let MatError::Custom(message) = &err else {
        panic!("expected Custom error, got {err:?}");
    };
    assert_eq!(message, "invalid MATLAB name: 1invalid");
}

#[test]
fn to_file_leaves_existing_destination_untouched_on_serialization_error() {
    let dest = TempMatPath::new("untouched");
    let sentinel = b"existing contents";
    fs::write(&dest.path, sentinel).unwrap();

    let err = hdf5_pure_mat::to_file(&123u32, &dest.path).unwrap_err();
    assert!(matches!(err, MatError::RootMustBeStruct), "{err:?}");
    assert_eq!(fs::read(&dest.path).unwrap(), sentinel);

    let mut opts = Options::default();
    opts.null_policy = NullPolicy::Error;
    let err =
        hdf5_pure_mat::to_file_with_options(&None::<BTreeMap<String, f64>>, &dest.path, &opts)
            .unwrap_err();
    assert!(
        matches!(
            err,
            MatError::UnsupportedType("null value under NullPolicy::Error")
        ),
        "{err:?}"
    );
    assert_eq!(fs::read(&dest.path).unwrap(), sentinel);
}
