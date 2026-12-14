use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::{DeflateLevel, FormatError};
#[cfg(feature = "fs")]
use hdf5_pure_engine::File;
use hdf5_pure_engine::{Error as Hdf5Error, LibVer, Object};
use hdf5_pure_mat::{
    Compression, EmptyMarkerEncoding, InvalidNamePolicy, MatBuilder, MatClass, MatError,
    OneDimensionalMode, Options, StringClass, userblock,
};
use rstest::rstest;

use crate::support;

#[derive(Debug, Eq, PartialEq)]
struct CallerError(u32);

impl fmt::Display for CallerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "caller failed with code {}", self.0)
    }
}

impl CoreError for CallerError {}

#[test]
fn scalar_writers_emit_expected_classes_shapes_and_values() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_scalar_logical("flag", true).unwrap();
    mb.write_scalar_f64("d", 1.5).unwrap();
    mb.write_scalar_f32("s", -2.25).unwrap();
    mb.write_scalar_i8("i8_v", -8).unwrap();
    mb.write_scalar_i16("i16_v", -16).unwrap();
    mb.write_scalar_i32("i32_v", -32).unwrap();
    mb.write_scalar_i64("i64_v", -64).unwrap();
    mb.write_scalar_u8("u8_v", 8).unwrap();
    mb.write_scalar_u16("u16_v", 16).unwrap();
    mb.write_scalar_u32("u32_v", 32).unwrap();
    mb.write_scalar_u64("u64_v", 64).unwrap();

    let file = support::open_verified(mb.finish().unwrap());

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

    assert_eq!(support::dataset_class(&file, "d"), "double");
    assert_eq!(file.dataset("d").unwrap().read_f64().unwrap(), vec![1.5]);

    assert_eq!(support::dataset_class(&file, "s"), "single");
    assert_eq!(file.dataset("s").unwrap().read_f32().unwrap(), vec![-2.25]);

    assert_eq!(support::dataset_class(&file, "i8_v"), "int8");
    assert_eq!(file.dataset("i8_v").unwrap().read_i8().unwrap(), vec![-8]);

    assert_eq!(support::dataset_class(&file, "i16_v"), "int16");
    assert_eq!(
        file.dataset("i16_v").unwrap().read_i16().unwrap(),
        vec![-16]
    );

    assert_eq!(support::dataset_class(&file, "i32_v"), "int32");
    assert_eq!(
        file.dataset("i32_v").unwrap().read_i32().unwrap(),
        vec![-32]
    );

    assert_eq!(support::dataset_class(&file, "i64_v"), "int64");
    assert_eq!(
        file.dataset("i64_v").unwrap().read_i64().unwrap(),
        vec![-64]
    );

    assert_eq!(support::dataset_class(&file, "u8_v"), "uint8");
    assert_eq!(file.dataset("u8_v").unwrap().read_u8().unwrap(), vec![8]);

    assert_eq!(support::dataset_class(&file, "u16_v"), "uint16");
    assert_eq!(file.dataset("u16_v").unwrap().read_u16().unwrap(), vec![16]);

    assert_eq!(support::dataset_class(&file, "u32_v"), "uint32");
    assert_eq!(file.dataset("u32_v").unwrap().read_u32().unwrap(), vec![32]);

    assert_eq!(support::dataset_class(&file, "u64_v"), "uint64");
    assert_eq!(file.dataset("u64_v").unwrap().read_u64().unwrap(), vec![64]);
}

#[rstest]
#[case::column_vector(OneDimensionalMode::ColumnVector, [4, 1], vec![1, 4])]
#[case::row_vector(OneDimensionalMode::RowVector, [1, 4], vec![4, 1])]
fn array_writers_transpose_dimensions_and_respect_vector_mode(
    #[case] mode: OneDimensionalMode,
    #[case] expected_matlab_dims: [usize; 2],
    #[case] expected_storage_shape: Vec<u64>,
) {
    let options = Options::new().with_one_dimensional_mode(mode);
    let mut mb = MatBuilder::new(options);
    assert_eq!(mb.vector_dims(4), expected_matlab_dims);
    assert_eq!(mb.matrix_dims(&[4]), expected_matlab_dims.to_vec());

    let dims = mb.vector_dims(4);
    mb.write_f64("v", &dims, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    mb.write_i32("m", &[2, 3], &[1, 2, 3, 4, 5, 6]).unwrap();
    mb.write_logical("mask", &[2, 2], &[1, 0, 1, 1]).unwrap();
    mb.write_u16("high_rank", &[1, 1, 1, 1, 1, 1, 1, 1, 2], &[7, 9])
        .unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let vec_ds = file.dataset("v").unwrap();
    assert_eq!(vec_ds.shape().unwrap(), expected_storage_shape);
    assert_eq!(vec_ds.read_f64().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(support::dataset_class(&file, "v"), "double");

    let mat_ds = file.dataset("m").unwrap();
    assert_eq!(mat_ds.shape().unwrap(), vec![3, 2]);
    assert_eq!(mat_ds.read_i32().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(support::dataset_class(&file, "m"), "int32");

    let mask_ds = file.dataset("mask").unwrap();
    assert_eq!(support::dataset_class(&file, "mask"), "logical");
    assert_eq!(
        support::i32_attr(&mask_ds.attrs().unwrap(), "MATLAB_int_decode"),
        1
    );
    assert_eq!(mask_ds.read_u8().unwrap(), vec![1, 0, 1, 1]);

    let high_ds = file.dataset("high_rank").unwrap();
    assert_eq!(high_ds.shape().unwrap(), vec![2, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(high_ds.read_u16().unwrap(), vec![7, 9]);
}

#[test]
fn char_and_string_object_writers_emit_expected_metadata() {
    let options = Options::with_modern_strings();
    let mut mb = MatBuilder::new(options);
    mb.write_char("legacy", "hi 💡").unwrap();
    mb.write_char("empty_char", "").unwrap();
    mb.write_string_object(
        "modern",
        &[String::from("alpha"), String::from("beta")],
        &[2, 1],
    )
    .unwrap();
    mb.struct_("holder", |s| {
        assert_eq!(s.string_class(), StringClass::String);
        s.write_char("tag", "ok")?;
        s.write_string_object("label", &[String::from("gamma")], &[1, 1])?;
        Ok(())
    })
    .unwrap();

    let file = support::open_verified(mb.finish().unwrap());

    let legacy_ds = file.dataset("legacy").unwrap();
    assert_eq!(support::dataset_class(&file, "legacy"), "char");
    assert_eq!(
        support::i32_attr(&legacy_ds.attrs().unwrap(), "MATLAB_int_decode"),
        2
    );
    let expected_units: Vec<u16> = "hi 💡".encode_utf16().collect();
    assert_eq!(
        legacy_ds.shape().unwrap(),
        vec![expected_units.len() as u64, 1]
    );
    assert_eq!(legacy_ds.read_u16().unwrap(), expected_units);

    let empty_char_ds = file.dataset("empty_char").unwrap();
    assert_eq!(support::dataset_class(&file, "empty_char"), "char");
    let empty_char_attrs = empty_char_ds.attrs().unwrap();
    assert_eq!(support::u32_attr(&empty_char_attrs, "MATLAB_empty"), 1);
    assert!(!empty_char_attrs.contains_key("MATLAB_int_decode"));

    let modern_ds = file.dataset("modern").unwrap();
    assert_eq!(support::dataset_class(&file, "modern"), "string");
    assert_eq!(
        support::i32_attr(&modern_ds.attrs().unwrap(), "MATLAB_object_decode"),
        3
    );
    assert_eq!(modern_ds.read_u32().unwrap()[4], 1);

    let holder_label_ds = file.dataset("holder/label").unwrap();
    assert_eq!(support::dataset_class(&file, "holder/label"), "string");
    assert_eq!(holder_label_ds.read_u32().unwrap()[4], 2);

    let mcos_ds = file.dataset("#subsystem#/MCOS").unwrap();
    assert_eq!(
        support::dataset_class(&file, "#subsystem#/MCOS"),
        "FileWrapper__"
    );
    assert_eq!(
        support::i32_attr(&mcos_ds.attrs().unwrap(), "MATLAB_object_decode"),
        3
    );
    assert_eq!(mcos_ds.shape().unwrap(), vec![1, 7]);
    assert!(!mcos_ds.attrs().unwrap().contains_key("H5PATH"));

    let refs = file.group("#refs#").unwrap();
    let mut canonical_empty_count = 0usize;
    for name in refs.datasets().unwrap() {
        let ds = refs.dataset(&name).unwrap();
        let attrs = ds.attrs().unwrap();
        if support::string_attr(&attrs, "MATLAB_class") == "canonical empty" {
            canonical_empty_count += 1;
            assert!(!attrs.contains_key("H5PATH"));
        } else {
            assert_eq!(
                support::string_attr(&attrs, "H5PATH"),
                format!("/#refs#/{name}")
            );
        }
    }
    assert_eq!(canonical_empty_count, 1);
}

#[test]
fn complex_writers_emit_compound_datasets_with_component_classes() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_complex_f64("c_f64", &[2, 1], &[(1.0, -2.0), (3.5, 4.5)])
        .unwrap();
    mb.write_complex_f32("c_f32", &[1, 1], &[(1.0, -0.5)])
        .unwrap();
    mb.write_complex_i64("c_i64", &[1, 1], &[(-1, 2)]).unwrap();
    mb.write_complex_i32("c_i32", &[1, 1], &[(-3, 4)]).unwrap();
    mb.write_complex_i16("c_i16", &[1, 1], &[(-5, 6)]).unwrap();
    mb.write_complex_i8("c_i8", &[1, 1], &[(-7, 8)]).unwrap();
    mb.write_complex_u64("c_u64", &[1, 1], &[(9, 10)]).unwrap();
    mb.write_complex_u32("c_u32", &[1, 1], &[(11, 12)]).unwrap();
    mb.write_complex_u16("c_u16", &[1, 1], &[(13, 14)]).unwrap();
    mb.write_complex_u8("c_u8", &[1, 1], &[(15, 16)]).unwrap();
    mb.write_complex_f64("c_empty", &[0, 0], &[]).unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let expected_classes = [
        ("c_f64", "double"),
        ("c_f32", "single"),
        ("c_i64", "int64"),
        ("c_i32", "int32"),
        ("c_i16", "int16"),
        ("c_i8", "int8"),
        ("c_u64", "uint64"),
        ("c_u32", "uint32"),
        ("c_u16", "uint16"),
        ("c_u8", "uint8"),
    ];
    for (name, expected_class) in expected_classes {
        assert_eq!(support::dataset_class(&file, name), expected_class);
    }

    let c_f64 = file.dataset("c_f64").unwrap();
    assert_eq!(c_f64.shape().unwrap(), vec![1, 2]);
    let mut expected_bytes = Vec::new();
    for (re, im) in [(1.0f64, -2.0f64), (3.5, 4.5)] {
        expected_bytes.extend_from_slice(&re.to_le_bytes());
        expected_bytes.extend_from_slice(&im.to_le_bytes());
    }
    assert_eq!(c_f64.read_raw().unwrap(), expected_bytes);

    let c_empty = file.dataset("c_empty").unwrap();
    assert_eq!(support::dataset_class(&file, "c_empty"), "double");
    assert_eq!(c_empty.shape().unwrap(), vec![0, 0]);
    assert!(!c_empty.attrs().unwrap().contains_key("MATLAB_empty"));
}

#[test]
fn structs_and_cells_write_nested_groups_fields_and_references() {
    let mut mb = MatBuilder::new(Options::default());
    mb.struct_("root_struct", |s| {
        s.write_scalar_u32("count", 3)?;
        s.struct_("inner", |inner| {
            inner.write_f32("vals", &[2, 1], &[1.0, 2.0])?;
            inner.write_complex_i16("iq", &[1, 1], &[(3, -4)])?;
            Ok(())
        })?;
        s.cell("items", &[3, 1], |c| {
            c.push_scalar_f64(2.5)?;
            c.push_struct(|elem| {
                elem.write_scalar_u8("id", 9)?;
                Ok(())
            })?;
            c.push_cell(&[1, 1], |nested| {
                nested.push_char("leaf")?;
                Ok(())
            })?;
            Ok(())
        })?;
        s.cell("empty_cell", &[0, 0], |_| Ok(()))?;
        Ok(())
    })
    .unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(support::group_class(&file, "root_struct"), "struct");
    let root_attrs = file.group("root_struct").unwrap().attrs().unwrap();
    assert_eq!(
        root_attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["count", "inner", "items", "empty_cell"]
    );
    assert_eq!(support::group_class(&file, "root_struct/inner"), "struct");
    assert_eq!(
        support::dataset_class(&file, "root_struct/inner/iq"),
        "int16"
    );
    assert_eq!(support::dataset_class(&file, "root_struct/items"), "cell");
    assert_eq!(
        file.dataset("root_struct/items").unwrap().shape().unwrap(),
        vec![1, 3]
    );

    assert_eq!(
        support::dataset_class(&file, "#refs#/ref_0000000000000000"),
        "double"
    );
    assert_eq!(
        support::string_attr(
            &file
                .dataset("#refs#/ref_0000000000000000")
                .unwrap()
                .attrs()
                .unwrap(),
            "H5PATH"
        ),
        "/#refs#/ref_0000000000000000"
    );

    let struct_ref = file.group("#refs#/ref_0000000000000001").unwrap();
    let struct_ref_attrs = struct_ref.attrs().unwrap();
    assert_eq!(
        support::string_attr(&struct_ref_attrs, "H5PATH"),
        "/#refs#/ref_0000000000000001"
    );
    assert_eq!(
        support::string_attr(&struct_ref_attrs, "MATLAB_class"),
        "struct"
    );
    assert_eq!(
        struct_ref_attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["id"]
    );
    assert!(
        !file
            .dataset("#refs#/ref_0000000000000001/id")
            .unwrap()
            .attrs()
            .unwrap()
            .contains_key("H5PATH")
    );

    let empty_cell = file.dataset("root_struct/empty_cell").unwrap();
    assert_eq!(
        support::dataset_class(&file, "root_struct/empty_cell"),
        "cell"
    );
    assert_eq!(
        support::u32_attr(&empty_cell.attrs().unwrap(), "MATLAB_empty"),
        1
    );
    assert_eq!(empty_cell.read_u64().unwrap(), vec![0, 0]);
}

#[test]
fn empty_marker_encodings_write_expected_storage() {
    let mut data_as_dims = MatBuilder::new(Options::default());
    data_as_dims
        .write_empty("empty_double", MatClass::Double, &[0, 3])
        .unwrap();
    data_as_dims
        .write_empty_struct_array("empty_struct")
        .unwrap();
    let file_default = support::open_verified(data_as_dims.finish().unwrap());

    let ds_double = file_default.dataset("empty_double").unwrap();
    assert_eq!(ds_double.shape().unwrap(), vec![2]);
    assert_eq!(ds_double.read_u64().unwrap(), vec![0, 3]);
    assert_eq!(
        support::dataset_class(&file_default, "empty_double"),
        "double"
    );
    assert_eq!(
        support::u32_attr(&ds_double.attrs().unwrap(), "MATLAB_empty"),
        1
    );

    let ds_struct = file_default.dataset("empty_struct").unwrap();
    assert_eq!(ds_struct.read_u64().unwrap(), vec![0, 0]);
    assert_eq!(
        support::dataset_class(&file_default, "empty_struct"),
        "struct"
    );

    let zero_options = Options::new().with_empty_marker_encoding(EmptyMarkerEncoding::ZeroElement);
    let mut zero_mb = MatBuilder::new(zero_options);
    zero_mb
        .write_empty("empty_i16", MatClass::Int16, &[0, 3])
        .unwrap();
    zero_mb.cell("empty_cell", &[0, 2], |_| Ok(())).unwrap();
    let file_zero = support::open_verified(zero_mb.finish().unwrap());

    let ds_i16 = file_zero.dataset("empty_i16").unwrap();
    assert_eq!(ds_i16.shape().unwrap(), vec![3, 0]);
    assert_eq!(ds_i16.read_i16().unwrap(), Vec::<i16>::new());
    assert_eq!(support::dataset_class(&file_zero, "empty_i16"), "int16");
    assert_eq!(
        support::u32_attr(&ds_i16.attrs().unwrap(), "MATLAB_empty"),
        1
    );

    let ds_cell = file_zero.dataset("empty_cell").unwrap();
    assert_eq!(ds_cell.shape().unwrap(), vec![2, 0]);
    assert_eq!(support::dataset_class(&file_zero, "empty_cell"), "cell");
    assert_eq!(
        support::u32_attr(&ds_cell.attrs().unwrap(), "MATLAB_empty"),
        1
    );
}

#[test]
fn identifier_policies_enforce_validation_or_sanitize_and_dedupe() {
    let mut strict = MatBuilder::new(Options::default());
    let err = strict.write_scalar_u32("end", 1).err().unwrap();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(message, "invalid MATLAB name: \"end\"");

    let sanitize_options = Options::new().with_invalid_name_policy(InvalidNamePolicy::Sanitize);
    let mut sanitized = MatBuilder::new(sanitize_options);
    sanitized
        .struct_("1 bad", |s| {
            s.write_scalar_u32("end", 1)?;
            s.write_scalar_u32("end", 2)?;
            s.write_scalar_u32("foo-bar", 3)?;
            s.write_scalar_u32("foo bar", 4)?;
            Ok(())
        })
        .unwrap();

    let file = support::open_verified(sanitized.finish().unwrap());
    let attrs = file.group("x1_bad").unwrap().attrs().unwrap();
    assert_eq!(
        attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["end_", "end__1", "foo_bar", "foo_bar_1"]
    );
    assert_eq!(
        file.dataset("x1_bad/end_").unwrap().read_u32().unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("x1_bad/end__1").unwrap().read_u32().unwrap(),
        vec![2]
    );
    assert_eq!(
        file.dataset("x1_bad/foo_bar").unwrap().read_u32().unwrap(),
        vec![3]
    );
    assert_eq!(
        file.dataset("x1_bad/foo_bar_1")
            .unwrap()
            .read_u32()
            .unwrap(),
        vec![4]
    );
}

#[test]
fn libver_selects_superblock_version_and_guards_compression() {
    let mut default_mb = MatBuilder::new(Options::default());
    default_mb
        .write_f64("values", &[3, 1], &[1.0, 2.0, 3.0])
        .unwrap();
    let default_bytes = default_mb.finish().unwrap();
    userblock::verify_header(&default_bytes).unwrap();
    assert_eq!(&default_bytes[512..520], b"\x89HDF\r\n\x1a\n");
    assert_eq!(default_bytes[520], 2);

    let mut v110_mb = MatBuilder::new(Options::new().with_libver(LibVer::V110));
    v110_mb
        .write_f64("values", &[3, 1], &[1.0, 2.0, 3.0])
        .unwrap();
    let v110_bytes = v110_mb.finish().unwrap();
    userblock::verify_header(&v110_bytes).unwrap();
    assert_eq!(&v110_bytes[512..520], b"\x89HDF\r\n\x1a\n");
    assert_eq!(v110_bytes[520], 3);

    let bad_options = Options::new().with_compression(Compression::Deflate {
        level: DeflateLevel::Four,
        shuffle: false,
    });
    let mut bad_mb = MatBuilder::new(bad_options);
    bad_mb
        .write_f64("values", &[3, 1], &[1.0, 2.0, 3.0])
        .unwrap();
    let err = bad_mb.finish().unwrap_err();
    assert!(
        matches!(err, MatError::CompressionNeedsNewerFormat),
        "{err:?}"
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::without_shuffle(false)]
#[case::with_shuffle(true)]
fn compression_with_v110_roundtrips_numeric_and_complex_datasets(#[case] shuffle: bool) {
    let options = Options::new()
        .with_libver(LibVer::V110)
        .with_compression(Compression::Deflate {
            level: DeflateLevel::Six,
            shuffle,
        });
    let mut mb = MatBuilder::new(options);
    let values: Vec<f64> = (0..128).map(|i| f64::from(i) * 0.25).collect();
    let complex: Vec<(i16, i16)> = (0..64).map(|i| (i, -i)).collect();
    mb.write_f64("values", &[128, 1], &values).unwrap();
    mb.write_complex_i16("iq", &[64, 1], &complex).unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(file.dataset("values").unwrap().read_f64().unwrap(), values);
    let mut expected_complex = Vec::new();
    for (re, im) in complex {
        expected_complex.extend_from_slice(&re.to_le_bytes());
        expected_complex.extend_from_slice(&im.to_le_bytes());
    }
    assert_eq!(
        file.dataset("iq").unwrap().read_raw().unwrap(),
        expected_complex
    );
}

#[test]
fn failed_writes_preserve_builder_state_and_caller_error_sources() {
    let mut mb = MatBuilder::new(Options::default());

    let err = mb
        .write_string_object("bad", &[String::from("one")], &[2, 1])
        .err()
        .unwrap();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(
        message,
        "string payload length 1 does not match product of dims 2"
    );

    let err = mb
        .write_string_object("end", &[String::from("one")], &[1, 1])
        .err()
        .unwrap();
    let MatError::Custom(message) = err else {
        panic!("expected Custom, got {err:?}");
    };
    assert_eq!(message, "invalid MATLAB name: \"end\"");

    let err = mb
        .cell("c", &[1, 1], |cw| {
            cw.push_with(|_| Err(MatError::from_source(CallerError(7))))?;
            Ok(())
        })
        .err()
        .unwrap();
    assert_eq!(err.to_string(), "caller failed with code 7");
    assert_eq!(
        err.source()
            .and_then(|source| source.downcast_ref::<CallerError>()),
        Some(&CallerError(7))
    );

    let err = mb
        .struct_("failing_struct", |_| {
            Err(MatError::from_source(CallerError(9)))
        })
        .err()
        .unwrap();
    assert_eq!(
        err.source()
            .and_then(|source| source.downcast_ref::<CallerError>()),
        Some(&CallerError(9))
    );

    mb.write_scalar_f64("after", 42.0).unwrap();
    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(
        file.dataset("after").unwrap().read_f64().unwrap(),
        vec![42.0]
    );
    let err = file.group("#subsystem#").unwrap_err();
    assert!(
        matches!(
            &err,
            Hdf5Error::Format(FormatError::PathNotFound(path)) if path == "#subsystem#"
        ),
        "{err:?}"
    );
    let err = file.group("#refs#").unwrap_err();
    assert!(
        matches!(
            &err,
            Hdf5Error::Format(FormatError::PathNotFound(path)) if path == "#refs#"
        ),
        "{err:?}"
    );
}

#[test]
fn cell_writer_failure_clears_pending_target_for_subsequent_pushes() {
    let mut mb = MatBuilder::new(Options::default());
    mb.cell("items", &[1, 1], |cw| {
        let err = cw
            .push_string_object(&[String::from("a")], &[2, 1])
            .err()
            .unwrap();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "string payload length 1 does not match product of dims 2"
        );
        cw.push_scalar_u32(11)?;
        Ok(())
    })
    .unwrap();
    mb.write_scalar_u32("root_value", 22).unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    assert_eq!(
        file.dataset("root_value").unwrap().read_u32().unwrap(),
        vec![22]
    );
    let items = file.dataset("items").unwrap();
    assert_eq!(items.shape().unwrap(), vec![1, 1]);
    let deref = items.dereference().unwrap();
    assert_eq!(deref.len(), 1);
    let Object::Dataset(ref_ds) = &deref[0] else {
        panic!("expected dataset reference");
    };
    assert_eq!(ref_ds.read_u32().unwrap(), vec![11]);
}

#[cfg(feature = "std")]
#[test]
fn finish_to_produces_bytes_identical_to_finish() {
    let build = || {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_f64("plain", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        mb.write_char("text", "hello").unwrap();
        mb.write_string_object("modern", &[String::from("a"), String::from("b")], &[2, 1])
            .unwrap();
        mb.struct_("nested", |s| {
            s.write_scalar_i32("n", 7)?;
            s.cell("items", &[2, 1], |c| {
                c.push_scalar_f64(1.5)?;
                c.push_string("two")?;
                Ok(())
            })?;
            Ok(())
        })
        .unwrap();
        mb
    };

    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(buffered, streamed);
    userblock::verify_header(&streamed).unwrap();
}

#[cfg(feature = "fs")]
#[test]
fn write_produces_file_identical_to_finish() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("builder.mat");

    let build = || {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_f64("plain", &[2, 2], &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        mb.write_string_object("modern", &[String::from("ok")], &[1, 1])
            .unwrap();
        mb
    };

    let buffered = build().finish().unwrap();
    build().write(&path).unwrap();

    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(buffered, on_disk);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("plain").unwrap().read_f64().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    drop(file);
}

#[test]
fn cell_writer_push_path_records_explicit_ref() {
    let mut mb = MatBuilder::new(Options::default());
    let explicit_ref = mb.alloc_ref_name();
    assert_eq!(explicit_ref, "ref_0000000000000000");

    mb.struct_("holder", |s| {
        s.write_scalar_u32("target", 99)?;
        Ok(())
    })
    .unwrap();
    mb.cell("refs", &[1, 1], |c| {
        c.push_path(String::from("holder/target"));
        Ok(())
    })
    .unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let deref = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Dataset(target) = &deref[0] else {
        panic!("expected dataset reference");
    };
    assert_eq!(target.read_u32().unwrap(), vec![99]);
}
