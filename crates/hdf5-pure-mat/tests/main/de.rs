use std::collections::BTreeMap;

use hdf5_pure_core::{
    AttrValue, CompoundMember, Datatype, DatatypeMemberName, FormatError, UserblockSize,
};
use hdf5_pure_engine::{Error as Hdf5Error, FileBuilder, GroupBuilder};
use hdf5_pure_mat::{
    Complex32, Complex64, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8, ComplexU16,
    ComplexU32, ComplexU64, MatCategorical, MatColumn, MatDatetime, MatDuration, MatEnum, MatError,
    MatTable, MatTimetable, Matrix, NullPolicy, OneDimensionalMode, Options, UnitVariantEncoding,
    userblock,
};
use rstest::rstest;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Nested {
    tag: String,
    count: u16,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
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
    letter: char,
    label: String,
    non_bmp: String,
    empty_str: String,
    samples: Vec<f64>,
    nested: Nested,
}

#[test]
fn from_bytes_roundtrips_scalars_vectors_strings_and_nested_structs() {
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
        letter: 'Z',
        label: String::from("run1"),
        non_bmp: String::from("tip: 💡"),
        empty_str: String::new(),
        samples: vec![1.0, 2.0, 3.0],
        nested: Nested {
            tag: String::from("ok"),
            count: 7,
        },
    };

    let bytes = hdf5_pure_mat::to_bytes(&payload).unwrap();
    let decoded: AllScalarsAndVectors = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[rstest]
#[case::column_vector(OneDimensionalMode::ColumnVector)]
#[case::row_vector(OneDimensionalMode::RowVector)]
fn from_bytes_roundtrips_modern_strings_and_vector_orientations(#[case] mode: OneDimensionalMode) {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct ModernStrings {
        title: String,
        unicode: String,
        empty: String,
        samples: Vec<f64>,
        tags: Vec<String>,
    }

    let payload = ModernStrings {
        title: String::from("modern"),
        unicode: String::from("αβγ 💡"),
        empty: String::new(),
        samples: vec![1.5, 2.5, 3.5],
        tags: vec![String::from("a"), String::from("b")],
    };

    let options = Options::with_modern_strings().with_one_dimensional_mode(mode);
    let bytes = hdf5_pure_mat::to_bytes_with_options(&payload, &options).unwrap();
    let decoded: ModernStrings = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[test]
fn from_bytes_roundtrips_matrices_and_empty_complex_shapes() {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Matrices {
        f64_mat: Matrix<f64>,
        bool_mat: Matrix<bool>,
        row_vec: Matrix<i32>,
        col_vec: Matrix<i32>,
        rows_of_rows: Vec<Vec<i16>>,
        complex_mat: Matrix<ComplexI16>,
        empty_complex: Matrix<ComplexI16>,
    }

    let payload = Matrices {
        f64_mat: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        bool_mat: Matrix::from_row_major(2, 2, vec![true, false, false, true]),
        row_vec: Matrix::from_row_major(1, 3, vec![10, 20, 30]),
        col_vec: Matrix::from_row_major(3, 1, vec![40, 50, 60]),
        rows_of_rows: vec![vec![1, 2, 3], vec![4, 5, 6]],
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
        empty_complex: Matrix::from_row_major(0, 2, Vec::new()),
    };

    let bytes = hdf5_pure_mat::to_bytes(&payload).unwrap();
    let decoded: Matrices = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[test]
fn from_bytes_roundtrips_all_ten_complex_classes_and_promotes_real_scalar() {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct AllComplex {
        c64: Complex64,
        c32: Complex32,
        ci64: ComplexI64,
        ci32: ComplexI32,
        ci16: ComplexI16,
        ci8: ComplexI8,
        cu64: ComplexU64,
        cu32: ComplexU32,
        cu16: ComplexU16,
        cu8: ComplexU8,
        vec_i16: Vec<ComplexI16>,
        real_promoted: Complex64,
    }

    #[derive(Serialize)]
    struct Written {
        c64: Complex64,
        c32: Complex32,
        ci64: ComplexI64,
        ci32: ComplexI32,
        ci16: ComplexI16,
        ci8: ComplexI8,
        cu64: ComplexU64,
        cu32: ComplexU32,
        cu16: ComplexU16,
        cu8: ComplexU8,
        vec_i16: Vec<ComplexI16>,
        real_promoted: f64,
    }

    let bytes = hdf5_pure_mat::to_bytes(&Written {
        c64: Complex64::new(1.5, -2.5),
        c32: Complex32::new(0.25, -0.75),
        ci64: ComplexI64::new(i64::MIN, i64::MAX),
        ci32: ComplexI32::new(-100, 200),
        ci16: ComplexI16::new(-10, 20),
        ci8: ComplexI8::new(-1, 2),
        cu64: ComplexU64::new(1, u64::MAX),
        cu32: ComplexU32::new(3, 4),
        cu16: ComplexU16::new(5, 6),
        cu8: ComplexU8::new(7, 8),
        vec_i16: vec![ComplexI16::new(1, -2), ComplexI16::new(3, -4)],
        real_promoted: 9.5,
    })
    .unwrap();

    let decoded: AllComplex = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(
        decoded,
        AllComplex {
            c64: Complex64::new(1.5, -2.5),
            c32: Complex32::new(0.25, -0.75),
            ci64: ComplexI64::new(i64::MIN, i64::MAX),
            ci32: ComplexI32::new(-100, 200),
            ci16: ComplexI16::new(-10, 20),
            ci8: ComplexI8::new(-1, 2),
            cu64: ComplexU64::new(1, u64::MAX),
            cu32: ComplexU32::new(3, 4),
            cu16: ComplexU16::new(5, 6),
            cu8: ComplexU8::new(7, 8),
            vec_i16: vec![ComplexI16::new(1, -2), ComplexI16::new(3, -4)],
            real_promoted: Complex64::new(9.5, 0.0),
        }
    );
}

#[test]
fn from_bytes_rejects_complex_component_class_mismatch() {
    #[derive(Serialize)]
    struct Written {
        ci16: ComplexI16,
    }
    #[derive(Debug, Deserialize)]
    struct WrongComplexClass {
        #[serde(rename = "ci16")]
        _ci16: Complex64,
    }

    let bytes = hdf5_pure_mat::to_bytes(&Written {
        ci16: ComplexI16::new(-10, 20),
    })
    .unwrap();
    let err = hdf5_pure_mat::from_bytes::<WrongComplexClass>(&bytes).unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "expected a complex double value, got complex scalar"
    );
}

#[cfg(feature = "num-complex")]
#[test]
fn from_bytes_roundtrips_num_complex_arrays() {
    use num_complex::Complex;

    #[derive(Serialize)]
    struct Capture {
        #[serde(serialize_with = "hdf5_pure_mat::complex::f64_array")]
        doubles: Vec<Complex<f64>>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i16_array")]
        samples: Vec<Complex<i16>>,
        #[serde(serialize_with = "hdf5_pure_mat::complex::i16_array")]
        empty: Vec<Complex<i16>>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Decoded {
        doubles: Vec<Complex64>,
        samples: Vec<ComplexI16>,
        empty: Matrix<ComplexI16>,
    }

    let bytes = hdf5_pure_mat::to_bytes(&Capture {
        doubles: vec![Complex::new(1.5, -2.5), Complex::new(3.0, 4.0)],
        samples: vec![Complex::new(-32768, 32767), Complex::new(0, -1)],
        empty: Vec::new(),
    })
    .unwrap();

    let decoded: Decoded = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(
        decoded,
        Decoded {
            doubles: vec![Complex64::new(1.5, -2.5), Complex64::new(3.0, 4.0)],
            samples: vec![ComplexI16::new(-32768, 32767), ComplexI16::new(0, -1)],
            empty: Matrix::from_row_major(0, 0, Vec::new()),
        }
    );
}

#[test]
fn from_bytes_roundtrips_cells_optionals_and_unit_enums() {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    enum Mode {
        Fast,
        Slow,
    }

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Point {
        x: f64,
        y: f64,
    }

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct CellsAndEnums {
        points: Vec<Point>,
        ragged: Vec<Vec<f64>>,
        optionals: Vec<Option<Point>>,
        missing_field: Option<u32>,
        present_field: Option<u32>,
        mode_a: Mode,
        mode_b: Mode,
    }

    let payload = CellsAndEnums {
        points: vec![Point { x: 1.0, y: 2.0 }, Point { x: 3.0, y: 4.0 }],
        ragged: vec![vec![1.0], vec![2.0, 3.0]],
        optionals: vec![Some(Point { x: 5.0, y: 6.0 }), None],
        missing_field: None,
        present_field: Some(42),
        mode_a: Mode::Fast,
        mode_b: Mode::Slow,
    };

    let bytes = hdf5_pure_mat::to_bytes(&payload).unwrap();
    let decoded: CellsAndEnums = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, payload);

    let indexed_options = Options::default()
        .with_null_policy(NullPolicy::Omit)
        .with_unit_variant_encoding(UnitVariantEncoding::Index);
    let indexed_bytes = hdf5_pure_mat::to_bytes_with_options(&payload, &indexed_options).unwrap();
    let decoded_indexed: CellsAndEnums = hdf5_pure_mat::from_bytes(&indexed_bytes).unwrap();
    assert_eq!(decoded_indexed, payload);
}

#[cfg(feature = "deflate")]
#[test]
fn from_bytes_roundtrips_deflate_compressed_file() {
    use hdf5_pure_core::DeflateLevel;
    use hdf5_pure_engine::LibVer;
    use hdf5_pure_mat::Compression;

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Compressed {
        values: Vec<f64>,
        label: String,
    }

    let payload = Compressed {
        values: (0..128).map(f64::from).collect(),
        label: String::from("compressed"),
    };
    let options = Options::default()
        .with_compression(Compression::Deflate {
            level: DeflateLevel::Six,
            shuffle: true,
        })
        .with_libver(LibVer::V110);

    let bytes = hdf5_pure_mat::to_bytes_with_options(&payload, &options).unwrap();
    let decoded: Compressed = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[cfg(feature = "fs")]
#[test]
fn from_file_roundtrips_and_reports_not_found_io_error() {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Record {
        label: String,
        grid: Matrix<i32>,
        samples: Vec<Complex64>,
    }

    let record = Record {
        label: String::from("disk"),
        grid: Matrix::from_row_major(2, 3, vec![1, 2, 3, 4, 5, 6]),
        samples: vec![Complex64::new(1.0, -1.0), Complex64::new(2.0, 3.0)],
    };

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("record.mat");
    hdf5_pure_mat::to_file(&record, &path).unwrap();

    let decoded: Record = hdf5_pure_mat::from_file(&path).unwrap();
    assert_eq!(decoded, record);

    let missing_path = dir.path().join("does_not_exist.mat");
    let err = hdf5_pure_mat::from_file::<Record, _>(&missing_path).unwrap_err();
    let MatError::Io(io_err) = err else {
        panic!("expected Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn from_bytes_decodes_mcos_datetime() {
    let blob = FileWrapperBuilder::new(&["datetime", "data", "tz", "fmt"])
        .class(0, 1)
        .object(1, 0, 1)
        .normal_block(&[(2, FIELD_HEAP, 0), (3, FIELD_HEAP, 1), (4, FIELD_HEAP, 2)])
        .build();
    let bytes = build_mcos_object_file(
        "ts",
        "datetime",
        &object_metadata(1, 1),
        &[
            ("blob", RefCell::Blob(blob)),
            ("canon", RefCell::Empty),
            (
                "data",
                RefCell::ComplexF64(vec![(1000.0, 0.0), (2000.0, 0.5)]),
            ),
            ("tz", RefCell::Char(String::from("UTC"))),
            ("fmt", RefCell::Char(String::from("uuuu-MM-dd"))),
        ],
        &[],
    );

    #[derive(Deserialize)]
    struct Doc {
        ts: MatDatetime,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(doc.ts.millis_utc, vec![1000.0, 2000.0]);
    assert_eq!(doc.ts.sub_ms, vec![0.0, 0.5]);
    assert_eq!(doc.ts.tz.as_deref(), Some("UTC"));
    assert_eq!(doc.ts.fmt.as_deref(), Some("uuuu-MM-dd"));
    assert_eq!(doc.ts.nanoseconds(), vec![1_000_000_000.0, 2_000_500_000.0]);
}

#[test]
fn from_bytes_decodes_mcos_duration() {
    let blob = FileWrapperBuilder::new(&["duration", "millis", "fmt"])
        .class(0, 1)
        .object(1, 0, 1)
        .normal_block(&[(2, FIELD_HEAP, 0), (3, FIELD_HEAP, 1)])
        .build();
    let bytes = build_mcos_object_file(
        "elapsed",
        "duration",
        &object_metadata(1, 1),
        &[
            ("blob", RefCell::Blob(blob)),
            ("canon", RefCell::Empty),
            ("millis", RefCell::F64(vec![500.0, 1500.0])),
            ("fmt", RefCell::Char(String::from("s"))),
        ],
        &[],
    );

    #[derive(Deserialize)]
    struct Doc {
        elapsed: MatDuration,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(doc.elapsed.millis, vec![500.0, 1500.0]);
    assert_eq!(doc.elapsed.fmt.as_deref(), Some("s"));
    assert_eq!(doc.elapsed.seconds(), vec![0.5, 1.5]);
}

#[test]
fn from_bytes_decodes_mcos_categorical() {
    let blob = FileWrapperBuilder::new(&[
        "categorical",
        "codes",
        "categoryNames",
        "isOrdinal",
        "isProtected",
    ])
    .class(0, 1)
    .object(1, 0, 1)
    .normal_block(&[
        (2, FIELD_HEAP, 0),
        (3, FIELD_HEAP, 1),
        (4, FIELD_INLINE, 1),
        (5, FIELD_INLINE, 0),
    ])
    .build();
    let bytes = build_mcos_object_file(
        "grade",
        "categorical",
        &object_metadata(1, 1),
        &[
            ("blob", RefCell::Blob(blob)),
            ("canon", RefCell::Empty),
            ("codes", RefCell::U8(vec![1, 2, 0])),
            (
                "catnames",
                RefCell::Refs(vec![String::from("#refs#/c0"), String::from("#refs#/c1")]),
            ),
        ],
        &[
            ("c0", RefCell::Char(String::from("Low"))),
            ("c1", RefCell::Char(String::from("High"))),
        ],
    );

    #[derive(Deserialize)]
    struct Doc {
        grade: MatCategorical,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&bytes).unwrap();
    assert_eq!(doc.grade.codes, vec![1, 2, 0]);
    assert_eq!(doc.grade.categories, vec!["Low", "High"]);
    assert!(doc.grade.is_ordinal);
    assert!(!doc.grade.is_protected);
    assert_eq!(
        doc.grade.labels(),
        vec![Some(String::from("Low")), Some(String::from("High")), None]
    );
}

#[test]
fn from_bytes_decodes_mcos_enum() {
    let enum_blob = FileWrapperBuilder::new(&["Pkg", "Color", "Red", "Blue"])
        .class(1, 2)
        .build();
    let mut builder = new_mat_file_builder();
    let mut refs = builder.create_group("#refs#");
    add_ref_cell(&mut refs, "blob", &RefCell::Blob(enum_blob));
    add_ref_cell(&mut refs, "canon", &RefCell::Empty);
    builder.add_group(refs.finish());

    let mut subsystem = builder.create_group("#subsystem#");
    let mcos_ds = subsystem.create_dataset("MCOS");
    mcos_ds
        .with_path_references(&["#refs#/blob", "#refs#/canon"])
        .with_shape(&[1, 2]);
    mcos_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("FileWrapper__")),
    );
    mcos_ds.set_attr("MATLAB_object_decode", AttrValue::I32(3));
    builder.add_group(subsystem.finish());

    let mut enum_group = builder.create_group("palette");
    enum_group.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("Pkg.Color")),
    );
    enum_group.set_attr("MATLAB_object_decode", AttrValue::I32(3));
    enum_group
        .create_dataset("EnumerationInstanceTag")
        .with_u32_data(&[MCOS_MAGIC])
        .with_shape(&[1, 1]);
    enum_group
        .create_dataset("ClassName")
        .with_u32_data(&[1])
        .with_shape(&[1, 1]);
    enum_group
        .create_dataset("ValueNames")
        .with_u32_data(&[3, 4])
        .with_shape(&[2, 1]);
    enum_group
        .create_dataset("ValueIndices")
        .with_u32_data(&[0, 1, 1, 0])
        .with_shape(&[2, 2]);
    builder.add_group(enum_group.finish());

    #[derive(Deserialize)]
    struct Doc {
        palette: MatEnum,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&builder.finish().unwrap()).unwrap();
    assert_eq!(doc.palette.class_name, "Pkg.Color");
    assert_eq!(doc.palette.names, ["Red", "Blue", "Blue", "Red"]);
    assert_eq!(doc.palette.len(), 4);
}

#[test]
fn from_bytes_decodes_mcos_table_and_hides_metadata_from_plain_structs() {
    let table_blob = FileWrapperBuilder::new(&["table", "data", "varnames", "rownames", "nrows"])
        .class(0, 1)
        .object(1, 0, 1)
        .normal_block(&[
            (2, FIELD_HEAP, 0),
            (3, FIELD_HEAP, 1),
            (4, FIELD_HEAP, 2),
            (5, FIELD_HEAP, 3),
        ])
        .build();
    let table_bytes = build_mcos_object_file(
        "tbl",
        "table",
        &object_metadata(1, 1),
        &[
            ("blob", RefCell::Blob(table_blob)),
            ("canon", RefCell::Empty),
            (
                "data",
                RefCell::Refs(vec![
                    String::from("#refs#/col1"),
                    String::from("#refs#/col2"),
                ]),
            ),
            (
                "varnames",
                RefCell::Refs(vec![String::from("#refs#/vn1"), String::from("#refs#/vn2")]),
            ),
            (
                "rownames",
                RefCell::Refs(vec![String::from("#refs#/rn1"), String::from("#refs#/rn2")]),
            ),
            ("nrows", RefCell::F64(vec![2.0])),
        ],
        &[
            ("col1", RefCell::F64(vec![10.0, 20.0])),
            ("col2", RefCell::Bool(vec![true, false])),
            ("vn1", RefCell::Char(String::from("Score"))),
            ("vn2", RefCell::Char(String::from("Active"))),
            ("rn1", RefCell::Char(String::from("r1"))),
            ("rn2", RefCell::Char(String::from("r2"))),
        ],
    );

    #[derive(Deserialize)]
    struct TableDoc {
        tbl: MatTable,
    }
    let table_doc: TableDoc = hdf5_pure_mat::from_bytes(&table_bytes).unwrap();
    assert_eq!(table_doc.tbl.num_rows(), 2);
    assert_eq!(table_doc.tbl.num_variables(), 2);
    assert_eq!(table_doc.tbl.row_names(), ["r1", "r2"]);
    assert_eq!(
        table_doc.tbl.variable_names().collect::<Vec<_>>(),
        ["Score", "Active"]
    );
    assert_eq!(
        table_doc.tbl.column("Score").unwrap().as_f64(),
        Some(&[10.0, 20.0][..])
    );
    assert_eq!(
        table_doc.tbl.column("Active").unwrap().as_bool(),
        Some(&[true, false][..])
    );

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct PlainColumns {
        #[serde(rename = "Score")]
        score: Vec<f64>,
        #[serde(rename = "Active")]
        active: Vec<bool>,
    }
    #[derive(Deserialize)]
    struct PlainTableDoc {
        tbl: PlainColumns,
    }
    let plain: PlainTableDoc = hdf5_pure_mat::from_bytes(&table_bytes).unwrap();
    assert_eq!(plain.tbl.score, vec![10.0, 20.0]);
    assert_eq!(plain.tbl.active, vec![true, false]);
}

#[test]
fn from_bytes_decodes_mcos_timetable_with_duration_row_times() {
    let tt_blob = FileWrapperBuilder::new(&[
        "timetable",
        "duration",
        "data",
        "varNames",
        "rowTimes",
        "numRows",
        "millis",
    ])
    .class(0, 1)
    .class(0, 2)
    .object(1, 0, 1)
    .object(2, 0, 2)
    .normal_block(&[
        (3, FIELD_HEAP, 0),
        (4, FIELD_HEAP, 1),
        (5, FIELD_HEAP, 2),
        (6, FIELD_HEAP, 3),
    ])
    .normal_block(&[(7, FIELD_HEAP, 4)])
    .build();
    let tt_bytes = build_mcos_object_file(
        "tt",
        "timetable",
        &object_metadata(1, 1),
        &[
            ("blob", RefCell::Blob(tt_blob)),
            ("canon", RefCell::Empty),
            ("data", RefCell::Refs(vec![String::from("#refs#/c0")])),
            ("varNames", RefCell::Refs(vec![String::from("#refs#/v0")])),
            ("rowTimes", RefCell::U32(object_metadata(2, 2).to_vec())),
            ("numRows", RefCell::F64(vec![2.0])),
            ("millis", RefCell::F64(vec![1000.0, 2000.0])),
        ],
        &[
            ("c0", RefCell::F64(vec![21.5, 22.0])),
            ("v0", RefCell::Char(String::from("Temp"))),
        ],
    );

    #[derive(Deserialize)]
    struct Doc {
        tt: MatTimetable,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&tt_bytes).unwrap();
    assert_eq!(doc.tt.num_rows(), 2);
    assert_eq!(
        doc.tt.column("Temp").unwrap().as_f64(),
        Some(&[21.5, 22.0][..])
    );
    let Some(MatColumn::Duration(row_times)) = doc.tt.row_times() else {
        panic!("expected Duration row_times, got {:?}", doc.tt.row_times());
    };
    assert_eq!(row_times.millis, vec![1000.0, 2000.0]);
}

#[test]
fn from_bytes_decodes_mcos_containermap() {
    let map_blob = FileWrapperBuilder::new(&["containers", "Map", "serialization"])
        .class(1, 2)
        .object(1, 0, 1)
        .normal_block(&[(3, FIELD_HEAP, 0)])
        .build();
    let mut builder = new_mat_file_builder();
    let mut refs = builder.create_group("#refs#");
    add_ref_cell(&mut refs, "blob", &RefCell::Blob(map_blob));
    add_ref_cell(&mut refs, "canon", &RefCell::Empty);
    add_ref_cell(&mut refs, "k0", &RefCell::Char(String::from("alpha")));
    add_ref_cell(&mut refs, "k1", &RefCell::Char(String::from("beta")));

    let mut ser_group = refs.create_group("ser");
    ser_group.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("struct")),
    );
    let keys_ds = ser_group.create_dataset("keys");
    keys_ds
        .with_path_references(&["#refs#/k0", "#refs#/k1"])
        .with_shape(&[2, 1]);
    keys_ds.set_attr("MATLAB_class", AttrValue::AsciiString(String::from("cell")));
    let values_ds = ser_group.create_dataset("values");
    values_ds.with_f64_data(&[1.5, 2.5]).with_shape(&[2, 1]);
    values_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("double")),
    );
    refs.add_group(ser_group.finish());
    builder.add_group(refs.finish());

    let mut subsystem = builder.create_group("#subsystem#");
    let mcos_ds = subsystem.create_dataset("MCOS");
    mcos_ds
        .with_path_references(&["#refs#/blob", "#refs#/canon", "#refs#/ser"])
        .with_shape(&[1, 3]);
    mcos_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("FileWrapper__")),
    );
    mcos_ds.set_attr("MATLAB_object_decode", AttrValue::I32(3));
    builder.add_group(subsystem.finish());

    let map_ds = builder.create_dataset("lookup");
    map_ds
        .with_u32_data(&object_metadata(1, 1))
        .with_shape(&[1, 6]);
    map_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("containers.Map")),
    );
    map_ds.set_attr("MATLAB_object_decode", AttrValue::I32(3));

    #[derive(Deserialize)]
    struct MapDoc {
        lookup: BTreeMap<String, f64>,
    }
    let map_doc: MapDoc = hdf5_pure_mat::from_bytes(&builder.finish().unwrap()).unwrap();
    assert_eq!(map_doc.lookup.get("alpha"), Some(&1.5));
    assert_eq!(map_doc.lookup.get("beta"), Some(&2.5));
    assert_eq!(map_doc.lookup.len(), 2);
}

#[test]
fn from_bytes_decodes_one_and_two_dimensional_struct_arrays() {
    let mut builder = new_mat_file_builder();
    let mut refs = builder.create_group("#refs#");
    add_ref_cell(&mut refs, "a0", &RefCell::F64(vec![1.0]));
    add_ref_cell(&mut refs, "a1", &RefCell::F64(vec![2.0]));
    add_ref_cell(&mut refs, "a2", &RefCell::F64(vec![3.0]));
    add_ref_cell(&mut refs, "a3", &RefCell::F64(vec![4.0]));
    add_ref_cell(&mut refs, "b0", &RefCell::Char(String::from("r0c0")));
    add_ref_cell(&mut refs, "b1", &RefCell::Char(String::from("r1c0")));
    add_ref_cell(&mut refs, "b2", &RefCell::Char(String::from("r0c1")));
    add_ref_cell(&mut refs, "b3", &RefCell::Char(String::from("r1c1")));
    builder.add_group(refs.finish());

    let mut sa1d = builder.create_group("items");
    sa1d.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("struct")),
    );
    sa1d.create_dataset("x")
        .with_path_references(&["#refs#/a0", "#refs#/a1"])
        .with_shape(&[1, 2]);
    sa1d.create_dataset("label")
        .with_path_references(&["#refs#/b0", "#refs#/b1"])
        .with_shape(&[1, 2]);
    builder.add_group(sa1d.finish());

    let mut sa2d = builder.create_group("grid");
    sa2d.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("struct")),
    );
    sa2d.create_dataset("x")
        .with_path_references(&["#refs#/a0", "#refs#/a1", "#refs#/a2", "#refs#/a3"])
        .with_shape(&[2, 2]);
    sa2d.create_dataset("label")
        .with_path_references(&["#refs#/b0", "#refs#/b1", "#refs#/b2", "#refs#/b3"])
        .with_shape(&[2, 2]);
    builder.add_group(sa2d.finish());

    #[derive(Debug, Deserialize, PartialEq)]
    struct Item {
        x: f64,
        label: String,
    }
    #[derive(Debug, Deserialize, PartialEq)]
    struct Doc {
        items: Vec<Item>,
        grid: Vec<Vec<Item>>,
    }
    let doc: Doc = hdf5_pure_mat::from_bytes(&builder.finish().unwrap()).unwrap();
    assert_eq!(
        doc.items,
        vec![
            Item {
                x: 1.0,
                label: String::from("r0c0"),
            },
            Item {
                x: 2.0,
                label: String::from("r1c0"),
            },
        ]
    );
    assert_eq!(
        doc.grid,
        vec![
            vec![
                Item {
                    x: 1.0,
                    label: String::from("r0c0"),
                },
                Item {
                    x: 3.0,
                    label: String::from("r0c1"),
                },
            ],
            vec![
                Item {
                    x: 2.0,
                    label: String::from("r1c0"),
                },
                Item {
                    x: 4.0,
                    label: String::from("r1c1"),
                },
            ],
        ]
    );
}

#[test]
fn from_bytes_rejects_struct_array_field_shape_mismatch() {
    let mut builder = new_mat_file_builder();
    let mut refs = builder.create_group("#refs#");
    add_ref_cell(&mut refs, "a0", &RefCell::F64(vec![1.0]));
    add_ref_cell(&mut refs, "a1", &RefCell::F64(vec![2.0]));
    builder.add_group(refs.finish());

    let mut sa = builder.create_group("items");
    sa.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("struct")),
    );
    sa.create_dataset("x")
        .with_path_references(&["#refs#/a0", "#refs#/a1"])
        .with_shape(&[1, 2]);
    sa.create_dataset("y")
        .with_path_references(&["#refs#/a0", "#refs#/a1"])
        .with_shape(&[2, 1]);
    builder.add_group(sa.finish());

    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, serde_json::Value>>(
        &builder.finish().unwrap(),
    )
    .unwrap_err();
    let MatError::StructArrayFieldShape {
        field,
        expected,
        actual,
    } = err
    else {
        panic!("expected StructArrayFieldShape, got {err:?}");
    };
    assert_eq!(field, "y");
    assert_eq!(expected, vec![1, 2]);
    assert_eq!(actual, vec![2, 1]);
}

#[rstest]
#[case::function_handle(1, "function_handle")]
#[case::legacy_object(2, "legacy_object")]
fn from_bytes_rejects_unsupported_legacy_matlab_object_decode_classes(
    #[case] decode: i32,
    #[case] class_name: &str,
) {
    let mut builder = new_mat_file_builder();
    let ds = builder.create_dataset("obj");
    ds.with_u32_data(&[0]).with_shape(&[1, 1]);
    ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from(class_name)),
    );
    ds.set_attr("MATLAB_object_decode", AttrValue::I32(decode));

    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, serde_json::Value>>(
        &builder.finish().unwrap(),
    )
    .unwrap_err();
    let MatError::UnsupportedMatlabClass(actual) = err else {
        panic!("expected UnsupportedMatlabClass, got {err:?}");
    };
    assert_eq!(actual, class_name);
}

#[test]
fn from_bytes_rejects_userblock_only_bytes() {
    let header_only = userblock::header_block(userblock::DEFAULT_DESCRIPTION);
    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, f64>>(&header_only).unwrap_err();
    assert!(
        matches!(
            err,
            MatError::Hdf5(Hdf5Error::Format(FormatError::SignatureNotFound))
        ),
        "{err:?}"
    );
}

#[test]
fn userblock_verify_header_rejects_zeroed_buffer() {
    let bad_userblock = vec![0u8; usize::try_from(userblock::USERBLOCK_SIZE).unwrap()];
    let err = userblock::verify_header(&bad_userblock).unwrap_err();
    let MatError::InvalidUserblock(reason) = err else {
        panic!("expected InvalidUserblock, got {err:?}");
    };
    assert_eq!(reason, "missing \"MATLAB\" signature at byte 0");
}

#[test]
fn from_bytes_rejects_unknown_matlab_class() {
    let mut builder = new_mat_file_builder();
    let ds = builder.create_dataset("x");
    ds.with_f64_data(&[1.0]).with_shape(&[1, 1]);
    ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("sparse")),
    );

    let err =
        hdf5_pure_mat::from_bytes::<BTreeMap<String, f64>>(&builder.finish().unwrap()).unwrap_err();
    let MatError::UnknownClass(class_name) = err else {
        panic!("expected UnknownClass, got {err:?}");
    };
    assert_eq!(class_name, "sparse");
}

#[test]
fn from_bytes_rejects_reversed_complex_compound_fields() {
    let mut builder = new_mat_file_builder();
    let reversed_dt = Datatype::Compound {
        size: 16,
        members: vec![
            CompoundMember::new(
                DatatypeMemberName::from(c"imag"),
                0,
                hdf5_pure_engine::make_f64_type(),
            ),
            CompoundMember::new(
                DatatypeMemberName::from(c"real"),
                8,
                hdf5_pure_engine::make_f64_type(),
            ),
        ],
    };
    let ds = builder.create_dataset("z");
    ds.with_compound_data(reversed_dt, vec![0u8; 16], 1)
        .with_shape(&[1, 1]);
    ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("double")),
    );

    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, Complex64>>(&builder.finish().unwrap())
        .unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "complex double compound is ordered {imag, real}, expected {real, imag}"
    );
}

#[test]
fn from_bytes_rejects_mismatched_complex_component_class() {
    let mut builder = new_mat_file_builder();
    let i16_complex_dt = Datatype::Compound {
        size: 4,
        members: vec![
            CompoundMember::new(
                DatatypeMemberName::from(c"real"),
                0,
                hdf5_pure_engine::make_i16_type(),
            ),
            CompoundMember::new(
                DatatypeMemberName::from(c"imag"),
                2,
                hdf5_pure_engine::make_i16_type(),
            ),
        ],
    };
    let ds = builder.create_dataset("z");
    ds.with_compound_data(i16_complex_dt, vec![0u8; 4], 1)
        .with_shape(&[1, 1]);
    ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("double")),
    );

    let err = hdf5_pure_mat::from_bytes::<BTreeMap<String, Complex64>>(&builder.finish().unwrap())
        .unwrap_err();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "complex double dataset stores its real component as i16, which is a different class than MATLAB_class claims"
    );
}

const MCOS_MAGIC: u32 = 0xDD00_0000;
const FIELD_HEAP: u32 = 1;
const FIELD_INLINE: u32 = 2;

fn object_metadata(object_id: u32, class_id: u32) -> [u32; 6] {
    [MCOS_MAGIC, 2, 1, 1, object_id, class_id]
}

fn new_mat_file_builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
    builder
}

enum RefCell {
    Blob(Vec<u8>),
    Bool(Vec<bool>),
    Char(String),
    ComplexF64(Vec<(f64, f64)>),
    Empty,
    F64(Vec<f64>),
    Refs(Vec<String>),
    U8(Vec<u8>),
    U32(Vec<u32>),
}

fn add_ref_cell(refs: &mut GroupBuilder, name: &str, cell: &RefCell) {
    let ds = refs.create_dataset(name);
    match cell {
        RefCell::Blob(bytes) => {
            ds.with_u8_data(bytes).with_shape(&[1, bytes.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("uint8")),
            );
        }
        RefCell::Bool(values) => {
            let bytes: Vec<u8> = values.iter().map(|&b| u8::from(b)).collect();
            ds.with_u8_data(&bytes).with_shape(&[1, bytes.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("logical")),
            );
        }
        RefCell::Char(text) => {
            let units: Vec<u16> = text.encode_utf16().collect();
            ds.with_u16_data(&units)
                .with_shape(&[units.len() as u64, 1]);
            ds.set_attr("MATLAB_class", AttrValue::AsciiString(String::from("char")));
        }
        RefCell::ComplexF64(pairs) => {
            let dt = Datatype::Compound {
                size: 16,
                members: vec![
                    CompoundMember::new(
                        DatatypeMemberName::from(c"real"),
                        0,
                        hdf5_pure_engine::make_f64_type(),
                    ),
                    CompoundMember::new(
                        DatatypeMemberName::from(c"imag"),
                        8,
                        hdf5_pure_engine::make_f64_type(),
                    ),
                ],
            };
            let raw: Vec<u8> = pairs
                .iter()
                .flat_map(|&(re, im)| re.to_le_bytes().into_iter().chain(im.to_le_bytes()))
                .collect();
            ds.with_compound_data(dt, raw, pairs.len() as u64)
                .with_shape(&[1, pairs.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("double")),
            );
        }
        RefCell::Empty => {
            ds.with_u64_data(&[0, 0]).with_shape(&[2]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("double")),
            );
            ds.set_attr("MATLAB_empty", AttrValue::U32(1));
        }
        RefCell::F64(values) => {
            ds.with_f64_data(values)
                .with_shape(&[1, values.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("double")),
            );
        }
        RefCell::Refs(paths) => {
            let refs_slice: Vec<&str> = paths.iter().map(String::as_str).collect();
            ds.with_path_references(&refs_slice)
                .with_shape(&[1, paths.len() as u64]);
            ds.set_attr("MATLAB_class", AttrValue::AsciiString(String::from("cell")));
        }
        RefCell::U8(values) => {
            ds.with_u8_data(values)
                .with_shape(&[1, values.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("uint8")),
            );
        }
        RefCell::U32(values) => {
            ds.with_u32_data(values)
                .with_shape(&[1, values.len() as u64]);
            ds.set_attr(
                "MATLAB_class",
                AttrValue::AsciiString(String::from("uint32")),
            );
        }
    }
}

fn build_mcos_object_file(
    var_name: &str,
    class_name: &str,
    meta: &[u32],
    mcos_cells: &[(&str, RefCell)],
    extra_refs: &[(&str, RefCell)],
) -> Vec<u8> {
    let mut builder = new_mat_file_builder();
    let mut refs = builder.create_group("#refs#");
    let mut mcos_paths = Vec::with_capacity(mcos_cells.len());
    for (name, cell) in mcos_cells {
        add_ref_cell(&mut refs, name, cell);
        mcos_paths.push(format!("#refs#/{name}"));
    }
    for (name, cell) in extra_refs {
        add_ref_cell(&mut refs, name, cell);
    }
    builder.add_group(refs.finish());

    let mut subsystem = builder.create_group("#subsystem#");
    let path_slices: Vec<&str> = mcos_paths.iter().map(String::as_str).collect();
    let mcos_ds = subsystem.create_dataset("MCOS");
    mcos_ds
        .with_path_references(&path_slices)
        .with_shape(&[1, mcos_paths.len() as u64]);
    mcos_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("FileWrapper__")),
    );
    mcos_ds.set_attr("MATLAB_object_decode", AttrValue::I32(3));
    builder.add_group(subsystem.finish());

    let var_ds = builder.create_dataset(var_name);
    var_ds
        .with_u32_data(meta)
        .with_shape(&[1, meta.len() as u64]);
    var_ds.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from(class_name)),
    );
    var_ds.set_attr("MATLAB_object_decode", AttrValue::I32(3));
    builder.finish().unwrap()
}

struct FileWrapperBuilder {
    names: Vec<String>,
    classes: Vec<[u32; 4]>,
    objects: Vec<[u32; 6]>,
    normal_blocks: Vec<Vec<(u32, u32, u32)>>,
}

impl FileWrapperBuilder {
    fn new(names: &[&str]) -> Self {
        Self {
            names: names.iter().map(|&n| String::from(n)).collect(),
            classes: vec![[0; 4]],
            objects: vec![[0; 6]],
            normal_blocks: vec![Vec::new()],
        }
    }

    fn class(mut self, namespace: u32, name: u32) -> Self {
        self.classes.push([namespace, name, 0, 0]);
        self
    }

    fn object(mut self, class_id: u32, saveobj_id: u32, normalobj_id: u32) -> Self {
        self.objects
            .push([class_id, 0, 0, saveobj_id, normalobj_id, 0]);
        self
    }

    fn normal_block(mut self, triples: &[(u32, u32, u32)]) -> Self {
        self.normal_blocks.push(triples.to_vec());
        self
    }

    fn build(self) -> Vec<u8> {
        let mut names_bytes = Vec::new();
        for name in &self.names {
            names_bytes.extend_from_slice(name.as_bytes());
            names_bytes.push(0);
        }
        pad8(&mut names_bytes);

        let mut class_bytes = Vec::new();
        for entry in &self.classes {
            for word in entry {
                class_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        pad8(&mut class_bytes);

        let saveobj_bytes = [0u8; 8];

        let mut object_bytes = Vec::new();
        for entry in &self.objects {
            for word in entry {
                object_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        pad8(&mut object_bytes);

        let mut normal_bytes = Vec::new();
        for block in &self.normal_blocks {
            normal_bytes.extend_from_slice(&(block.len() as u32).to_le_bytes());
            for &(name_idx, field_type, value) in block {
                normal_bytes.extend_from_slice(&name_idx.to_le_bytes());
                normal_bytes.extend_from_slice(&field_type.to_le_bytes());
                normal_bytes.extend_from_slice(&value.to_le_bytes());
            }
            pad8(&mut normal_bytes);
        }

        let r0 = 40u32 + names_bytes.len() as u32;
        let r1 = r0 + class_bytes.len() as u32;
        let r2 = r1 + saveobj_bytes.len() as u32;
        let r3 = r2 + object_bytes.len() as u32;
        let r4 = r3 + normal_bytes.len() as u32;
        let offsets = [r0, r1, r2, r3, r4, r4, r4, r4];

        let mut out = Vec::new();
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(self.names.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&names_bytes);
        out.extend_from_slice(&class_bytes);
        out.extend_from_slice(&saveobj_bytes);
        out.extend_from_slice(&object_bytes);
        out.extend_from_slice(&normal_bytes);
        out
    }
}

fn pad8(bytes: &mut Vec<u8>) {
    let rem = bytes.len() % 8;
    if rem != 0 {
        bytes.resize(bytes.len() + (8 - rem), 0);
    }
}
