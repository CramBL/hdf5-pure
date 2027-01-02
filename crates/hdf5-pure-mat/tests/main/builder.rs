use core::error::Error as CoreError;
use core::fmt;

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
#[cfg(feature = "fs")]
use hdf5_pure_engine::File;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_engine::LibVer;
use hdf5_pure_engine::{H5Element, Object};
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_mat::Compression;
use hdf5_pure_mat::{
    EmptyMarkerEncoding, InvalidNamePolicy, MatBuilder, MatClass, MatError, OneDimensionalMode,
    Options, StringClass,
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
fn logical_scalar_writer_emits_logical_class_shape_value_and_int_decode() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_scalar_logical("flag", true).unwrap();

    let file = support::open_verified(mb.finish().unwrap());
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
#[case::f64(MatBuilder::write_scalar_f64, "d", 1.5_f64, "double")]
#[case::f32(MatBuilder::write_scalar_f32, "s", -2.25_f32, "single")]
#[case::i8(MatBuilder::write_scalar_i8, "i8_v", -8_i8, "int8")]
#[case::i16(MatBuilder::write_scalar_i16, "i16_v", -16_i16, "int16")]
#[case::i32(MatBuilder::write_scalar_i32, "i32_v", -32_i32, "int32")]
#[case::i64(MatBuilder::write_scalar_i64, "i64_v", -64_i64, "int64")]
#[case::u8(MatBuilder::write_scalar_u8, "u8_v", 8_u8, "uint8")]
#[case::u16(MatBuilder::write_scalar_u16, "u16_v", 16_u16, "uint16")]
#[case::u32(MatBuilder::write_scalar_u32, "u32_v", 32_u32, "uint32")]
#[case::u64(MatBuilder::write_scalar_u64, "u64_v", 64_u64, "uint64")]
fn numeric_scalar_writer_emits_class_shape_and_value<T>(
    #[case] write_scalar: for<'a> fn(
        &'a mut MatBuilder,
        &str,
        T,
    ) -> Result<&'a mut MatBuilder, MatError>,
    #[case] dataset_name: &str,
    #[case] value: T,
    #[case] expected_class: &str,
) where
    T: H5Element + Copy + PartialEq + fmt::Debug,
{
    let mut mb = MatBuilder::new(Options::default());
    write_scalar(&mut mb, dataset_name, value).unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let ds = file.dataset(dataset_name).unwrap();

    assert_eq!(support::dataset_class(&file, dataset_name), expected_class);
    assert_eq!(ds.shape().unwrap(), vec![1, 1]);
    assert_eq!(ds.read::<T>().unwrap(), vec![value]);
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
    assert_eq!(vec_ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(support::dataset_class(&file, "v"), "double");

    let mat_ds = file.dataset("m").unwrap();
    assert_eq!(mat_ds.shape().unwrap(), vec![3, 2]);
    assert_eq!(mat_ds.read::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(support::dataset_class(&file, "m"), "int32");

    let mask_ds = file.dataset("mask").unwrap();
    assert_eq!(support::dataset_class(&file, "mask"), "logical");
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(mask_ds.attrs().unwrap()),
            "MATLAB_int_decode"
        ),
        1
    );
    assert_eq!(mask_ds.read::<u8>().unwrap(), vec![1, 0, 1, 1]);

    let high_ds = file.dataset("high_rank").unwrap();
    assert_eq!(high_ds.shape().unwrap(), vec![2, 1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(high_ds.read::<u16>().unwrap(), vec![7, 9]);
}

#[test]
fn char_writer_emits_utf16_units_shape_and_int_decode() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_char("legacy", "hi 💡").unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let legacy_ds = file.dataset("legacy").unwrap();

    assert_eq!(support::dataset_class(&file, "legacy"), "char");
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(legacy_ds.attrs().unwrap()),
            "MATLAB_int_decode"
        ),
        2
    );
    let expected_units: Vec<u16> = "hi 💡".encode_utf16().collect();
    assert_eq!(
        legacy_ds.shape().unwrap(),
        vec![expected_units.len() as u64, 1]
    );
    assert_eq!(legacy_ds.read::<u16>().unwrap(), expected_units);
}

#[test]
fn empty_char_writer_emits_empty_marker_without_int_decode() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_char("empty_char", "").unwrap();

    let file = support::open_verified(mb.finish().unwrap());
    let empty_char_ds = file.dataset("empty_char").unwrap();

    assert_eq!(support::dataset_class(&file, "empty_char"), "char");
    let empty_char_attrs = test_util_hdf5::attr::attrs_map(empty_char_ds.attrs().unwrap());
    assert_eq!(support::u32_attr(&empty_char_attrs, "MATLAB_empty"), 1);
    assert!(!empty_char_attrs.contains_key("MATLAB_int_decode"));
}

#[test]
fn string_object_writer_emits_mcos_subsystem_object_ids_and_refs() {
    let options = Options::with_modern_strings();
    let mut mb = MatBuilder::new(options);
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

    let modern_ds = file.dataset("modern").unwrap();
    assert_eq!(support::dataset_class(&file, "modern"), "string");
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(modern_ds.attrs().unwrap()),
            "MATLAB_object_decode"
        ),
        3
    );
    assert_eq!(modern_ds.read::<u32>().unwrap()[4], 1);

    let holder_label_ds = file.dataset("holder/label").unwrap();
    assert_eq!(support::dataset_class(&file, "holder/label"), "string");
    assert_eq!(holder_label_ds.read::<u32>().unwrap()[4], 2);

    let mcos_ds = file.dataset("#subsystem#/MCOS").unwrap();
    assert_eq!(
        support::dataset_class(&file, "#subsystem#/MCOS"),
        "FileWrapper__"
    );
    assert_eq!(
        support::i32_attr(
            &test_util_hdf5::attr::attrs_map(mcos_ds.attrs().unwrap()),
            "MATLAB_object_decode"
        ),
        3
    );
    assert_eq!(mcos_ds.shape().unwrap(), vec![1, 7]);
    assert!(!test_util_hdf5::attr::attrs_map(mcos_ds.attrs().unwrap()).contains_key("H5PATH"));

    let refs = file.group("#refs#").unwrap();
    let mut canonical_empty_count = 0usize;
    for dataset_name in refs.datasets().unwrap() {
        let ds = refs.dataset(&dataset_name).unwrap();
        let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
        if support::string_attr(&attrs, "MATLAB_class") == "canonical empty" {
            canonical_empty_count += 1;
            assert!(!attrs.contains_key("H5PATH"));
        } else {
            assert_eq!(
                support::string_attr(&attrs, "H5PATH"),
                format!("/#refs#/{dataset_name}")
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
    assert!(
        !test_util_hdf5::attr::attrs_map(c_empty.attrs().unwrap()).contains_key("MATLAB_empty")
    );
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
    let root_attrs =
        test_util_hdf5::attr::attrs_map(file.group("root_struct").unwrap().attrs().unwrap());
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
            &test_util_hdf5::attr::attrs_map(
                file.dataset("#refs#/ref_0000000000000000")
                    .unwrap()
                    .attrs()
                    .unwrap()
            ),
            "H5PATH"
        ),
        "/#refs#/ref_0000000000000000"
    );

    let struct_ref = file.group("#refs#/ref_0000000000000001").unwrap();
    let struct_ref_attrs = test_util_hdf5::attr::attrs_map(struct_ref.attrs().unwrap());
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
        !test_util_hdf5::attr::attrs_map(
            file.dataset("#refs#/ref_0000000000000001/id")
                .unwrap()
                .attrs()
                .unwrap()
        )
        .contains_key("H5PATH")
    );

    let empty_cell = file.dataset("root_struct/empty_cell").unwrap();
    assert_eq!(
        support::dataset_class(&file, "root_struct/empty_cell"),
        "cell"
    );
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(empty_cell.attrs().unwrap()),
            "MATLAB_empty"
        ),
        1
    );
    assert_eq!(empty_cell.read::<u64>().unwrap(), vec![0, 0]);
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
    assert_eq!(ds_double.read::<u64>().unwrap(), vec![0, 3]);
    assert_eq!(
        support::dataset_class(&file_default, "empty_double"),
        "double"
    );
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(ds_double.attrs().unwrap()),
            "MATLAB_empty"
        ),
        1
    );

    let ds_struct = file_default.dataset("empty_struct").unwrap();
    assert_eq!(ds_struct.read::<u64>().unwrap(), vec![0, 0]);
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
    assert_eq!(ds_i16.read::<i16>().unwrap(), Vec::<i16>::new());
    assert_eq!(support::dataset_class(&file_zero, "empty_i16"), "int16");
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(ds_i16.attrs().unwrap()),
            "MATLAB_empty"
        ),
        1
    );

    let ds_cell = file_zero.dataset("empty_cell").unwrap();
    assert_eq!(ds_cell.shape().unwrap(), vec![2, 0]);
    assert_eq!(support::dataset_class(&file_zero, "empty_cell"), "cell");
    assert_eq!(
        support::u32_attr(
            &test_util_hdf5::attr::attrs_map(ds_cell.attrs().unwrap()),
            "MATLAB_empty"
        ),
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
    let attrs = test_util_hdf5::attr::attrs_map(file.group("x1_bad").unwrap().attrs().unwrap());
    assert_eq!(
        attrs["MATLAB_fields"].as_strings().unwrap(),
        vec!["end_", "end__1", "foo_bar", "foo_bar_1"]
    );
    assert_eq!(
        file.dataset("x1_bad/end_").unwrap().read::<u32>().unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("x1_bad/end__1")
            .unwrap()
            .read::<u32>()
            .unwrap(),
        vec![2]
    );
    assert_eq!(
        file.dataset("x1_bad/foo_bar")
            .unwrap()
            .read::<u32>()
            .unwrap(),
        vec![3]
    );
    assert_eq!(
        file.dataset("x1_bad/foo_bar_1")
            .unwrap()
            .read::<u32>()
            .unwrap(),
        vec![4]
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
    assert_eq!(
        file.dataset("values").unwrap().read::<f64>().unwrap(),
        values
    );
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
        file.dataset("after").unwrap().read::<f64>().unwrap(),
        vec![42.0]
    );
    let err = file.group("#subsystem#").unwrap_err();
    test_util_hdf5::assertion::path_not_found(err, "#subsystem#");
    let err = file.group("#refs#").unwrap_err();
    test_util_hdf5::assertion::path_not_found(err, "#refs#");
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
        file.dataset("root_value").unwrap().read::<u32>().unwrap(),
        vec![22]
    );
    let items = file.dataset("items").unwrap();
    assert_eq!(items.shape().unwrap(), vec![1, 1]);
    let deref = items.dereference().unwrap();
    assert_eq!(deref.len(), 1);
    let Object::Dataset(ref_ds) = &deref[0] else {
        panic!("expected dataset reference");
    };
    assert_eq!(ref_ds.read::<u32>().unwrap(), vec![11]);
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
        file.dataset("plain").unwrap().read::<f64>().unwrap(),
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
    assert_eq!(target.read::<u32>().unwrap(), vec![99]);
}
