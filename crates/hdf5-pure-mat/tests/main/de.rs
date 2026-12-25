use alloc::collections::BTreeMap;
use core::fmt;

use hdf5_pure_core::{
    AttrValue, CompoundMember, Datatype, DatatypeMemberName, FormatError, UserblockSize,
};
#[cfg(feature = "fs")]
use hdf5_pure_engine::File;
use hdf5_pure_engine::{Error as Hdf5Error, FileBuilder};
#[cfg(feature = "num-complex")]
use hdf5_pure_mat::ComplexI16;
#[cfg(any(feature = "fs", feature = "num-complex"))]
use hdf5_pure_mat::Matrix;
use hdf5_pure_mat::{Complex64, MatError, OneDimensionalMode, Options, userblock};
use rstest::rstest;
use serde::de::{Deserializer, MapAccess, Visitor};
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

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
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

#[cfg(feature = "fs")]
#[test]
fn from_file_rejects_a_file_open_for_editing_and_reads_beside_a_reader() {
    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Record {
        gain: f64,
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("record.mat");
    hdf5_pure_mat::to_file(&Record { gain: 2.5 }, &path).unwrap();

    let editor = File::open_rw(&path).unwrap();
    let error = hdf5_pure_mat::from_file::<Record, _>(&path).unwrap_err();
    let MatError::Hdf5(error) = error else {
        panic!("expected Hdf5, got {error:?}");
    };
    test_util_hdf5::assertion::file_locked(error, &path);
    editor.close().unwrap();

    let _reader = File::open(&path).unwrap();
    assert_eq!(
        hdf5_pure_mat::from_file::<Record, _>(&path).unwrap(),
        Record { gain: 2.5 }
    );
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
    ds.with_data::<u32>(&[0]).with_shape(&[1, 1]);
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
    ds.with_data::<f64>(&[1.0]).with_shape(&[1, 1]);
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
    let reversed_dt = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(16).unwrap() },
            vec![
                CompoundMember::new(DatatypeMemberName::from(c"imag"), 0, Datatype::f64()),
                CompoundMember::new(DatatypeMemberName::from(c"real"), 8, Datatype::f64()),
            ],
        )
        .unwrap(),
    );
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
fn from_bytes_rejects_complex_field_names_as_enum_keys() {
    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Component {
        Imag,
        Real,
    }

    #[derive(Debug)]
    struct FirstComponent;

    impl<'de> Deserialize<'de> for FirstComponent {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct FirstComponentVisitor;

            impl<'de> Visitor<'de> for FirstComponentVisitor {
                type Value = FirstComponent;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a complex value")
                }

                fn visit_map<A: MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<FirstComponent, A::Error> {
                    map.next_key::<Component>()?;
                    Ok(FirstComponent)
                }
            }

            deserializer.deserialize_any(FirstComponentVisitor)
        }
    }

    let bytes =
        hdf5_pure_mat::to_bytes(&BTreeMap::from([("z", Complex64::new(1.0, 2.0))])).unwrap();
    let error = hdf5_pure_mat::from_bytes::<BTreeMap<String, FirstComponent>>(&bytes).unwrap_err();
    let MatError::Custom(reason) = &error else {
        panic!("expected Custom, got {error:?}");
    };
    assert_eq!(
        reason,
        "invalid type: string \"real\", expected enum Component"
    );
}

fn new_mat_file_builder() -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    builder.with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
    builder
}

#[rstest]
#[case::empty("", "expected single char, got empty string")]
#[case::several_characters("ab", "expected single char, got multi-char string")]
fn from_bytes_rejects_strings_without_exactly_one_character(
    #[case] letter: &str,
    #[case] expected: &str,
) {
    #[derive(Debug, Deserialize)]
    struct Letter {
        #[allow(dead_code)]
        letter: char,
    }

    let bytes = hdf5_pure_mat::to_bytes(&BTreeMap::from([("letter", letter)])).unwrap();
    let error = hdf5_pure_mat::from_bytes::<Letter>(&bytes).unwrap_err();
    let MatError::Custom(reason) = &error else {
        panic!("expected Custom, got {error:?}");
    };
    assert_eq!(reason, expected);
}

#[rstest]
#[case::fraction(1.5, "invalid value: 1.5, expected enum State")]
#[case::negative(-1.0, "invalid value: -1.0, expected enum State")]
#[case::logical(true, "invalid value: true, expected enum State")]
fn from_bytes_rejects_enum_values_from_invalid_indexes(
    #[case] state: impl Serialize,
    #[case] expected: &str,
) {
    #[derive(Debug, Deserialize)]
    enum State {
        On,
    }
    #[derive(Debug, Deserialize)]
    struct Machine {
        #[allow(dead_code)]
        state: State,
    }

    let bytes = hdf5_pure_mat::to_bytes(&BTreeMap::from([("state", state)])).unwrap();
    let error = hdf5_pure_mat::from_bytes::<Machine>(&bytes).unwrap_err();
    let MatError::Custom(reason) = &error else {
        panic!("expected Custom, got {error:?}");
    };
    assert_eq!(reason, expected);
}
