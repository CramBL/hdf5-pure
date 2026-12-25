//! Tests for `hdf5_pure_mat::MatBuilder`.

use hdf5_pure_core::{AttrValue, DeflateLevel};
use hdf5_pure_engine::{File, LibVer};
use hdf5_pure_mat::{
    Compression, InvalidNamePolicy, MatBuilder, MatClass, MatError, Options, StringClass,
};
use rstest::rstest;
use test_util::bytes;
use test_util::superblock;
use test_util_hdf5::mat_file;

#[test]
fn scalar_numeric_classes() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_scalar_f64("d", 1.0).unwrap();
    mb.write_scalar_f32("s", 2.0).unwrap();
    mb.write_scalar_i32("i", -3).unwrap();
    mb.write_scalar_u8("b", 7).unwrap();
    mb.write_scalar_logical("flag", true).unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    assert_eq!(mat_file::class(&f, "d").as_deref(), Some("double"));
    assert_eq!(mat_file::class(&f, "s").as_deref(), Some("single"));
    assert_eq!(mat_file::class(&f, "i").as_deref(), Some("int32"));
    assert_eq!(mat_file::class(&f, "b").as_deref(), Some("uint8"));
    assert_eq!(mat_file::class(&f, "flag").as_deref(), Some("logical"));
}

#[test]
fn vector_round_trips_with_class() {
    let mut mb = MatBuilder::new(Options::default());
    let dims = mb.vector_dims(4);
    mb.write_f64("v", &dims, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    let ds = f.dataset("v").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(mat_file::class(&f, "v").as_deref(), Some("double"));
}

#[test]
fn struct_with_fields() {
    let mut mb = MatBuilder::new(Options::default());
    mb.struct_("payload", |s| {
        s.write_scalar_u32("answer", 7)?;
        s.write_char("label", "ready")?;
        Ok(())
    })
    .unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    assert_eq!(
        mat_file::group_class(&f, "payload").as_deref(),
        Some("struct")
    );
    let attrs = f.group("payload").unwrap().attrs().unwrap();
    let fields = attrs["MATLAB_fields"]
        .as_strings()
        .expect("MATLAB_fields must hold strings");
    assert_eq!(fields, vec!["answer", "label"]);
    assert_eq!(
        mat_file::class(&f, "payload/answer").as_deref(),
        Some("uint32")
    );
    assert_eq!(
        mat_file::class(&f, "payload/label").as_deref(),
        Some("char")
    );
}

#[test]
fn cell_with_mixed_elements() {
    let mut mb = MatBuilder::new(Options::default());
    mb.cell("c", &[3, 1], |cw| {
        cw.push_scalar_u8(1)?;
        cw.push_scalar_f64(3.14)?;
        cw.push_char("hi")?;
        Ok(())
    })
    .unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    assert_eq!(mat_file::class(&f, "c").as_deref(), Some("cell"));
    assert_eq!(
        mat_file::class(&f, "#refs#/ref_0000000000000000").as_deref(),
        Some("uint8")
    );
    assert_eq!(
        mat_file::class(&f, "#refs#/ref_0000000000000001").as_deref(),
        Some("double")
    );
    assert_eq!(
        mat_file::class(&f, "#refs#/ref_0000000000000002").as_deref(),
        Some("char")
    );
}

#[test]
fn nested_struct_and_cell() {
    let mut mb = MatBuilder::new(Options::default());
    mb.struct_("root", |s| {
        s.cell("entries", &[2, 1], |cw| {
            cw.push_struct(|inner| {
                inner.write_scalar_u32("x", 1)?;
                Ok(())
            })?;
            cw.push_scalar_u32(2)?;
            Ok(())
        })?;
        Ok(())
    })
    .unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    assert_eq!(mat_file::class(&f, "root/entries").as_deref(), Some("cell"));
    // First ref is the inner struct (ref_0).
    assert_eq!(
        mat_file::group_class(&f, "#refs#/ref_0000000000000000").as_deref(),
        Some("struct")
    );
    assert_eq!(
        mat_file::class(&f, "#refs#/ref_0000000000000000/x").as_deref(),
        Some("uint32")
    );
    // Second ref is the scalar.
    assert_eq!(
        mat_file::class(&f, "#refs#/ref_0000000000000001").as_deref(),
        Some("uint32")
    );
}

#[test]
fn string_object_emits_subsystem() {
    let options = Options::new().with_string_class(StringClass::String);
    let mut mb = MatBuilder::new(options);
    mb.write_string_object("greeting", &["hello".to_owned()], &[1, 1])
        .unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    assert_eq!(mat_file::class(&f, "greeting").as_deref(), Some("string"));
    let ds = f.dataset("greeting").unwrap();
    let attrs = ds.attrs().unwrap();
    let decode = match &attrs["MATLAB_object_decode"] {
        AttrValue::I64(v) => *v,
        AttrValue::I32(v) => i64::from(*v),
        other => panic!("unexpected: {other:?}"),
    };
    assert_eq!(decode, 3);
    // Subsystem must be present.
    let sub = f.dataset("#subsystem#/MCOS").unwrap();
    assert_eq!(
        mat_file::class(&f, "#subsystem#/MCOS").as_deref(),
        Some("FileWrapper__")
    );
    // 5 helpers + 1 string payload = 6 entries total.
    assert_eq!(sub.shape().unwrap(), vec![1, 6]);
}

#[test]
fn name_sanitization_handles_keyword() {
    let options = Options::new().with_invalid_name_policy(InvalidNamePolicy::Sanitize);
    let mut mb = MatBuilder::new(options);
    mb.struct_("payload", |s| {
        // `end` is a MATLAB keyword and must be sanitized.
        s.write_scalar_u32("end", 1)?;
        Ok(())
    })
    .unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    // Sanitize appends `_` to keyword.
    assert_eq!(
        mat_file::class(&f, "payload/end_").as_deref(),
        Some("uint32")
    );
}

#[test]
fn invalid_name_errors_by_default() {
    let mut mb = MatBuilder::new(Options::default());
    let err = mb.struct_("payload", |s| {
        s.write_scalar_u32("end", 1)?;
        Ok(())
    });
    let error = err.err().unwrap();
    assert!(
        matches!(&error, MatError::Custom(reason) if reason == "invalid MATLAB name: \"end\""),
        "{error:?}"
    );
}

/// The default empty marker is the one MATLAB itself writes: a two-element
/// `uint64` dataset whose *payload* is the dimension vector, not a zero-element
/// dataset of that shape. Every empty in `tests/data/matlab` takes this
/// form, including the `[1 1]` and `[1 0]` ones that a zero-element encoding
/// cannot express at all.
#[test]
fn empty_marker_data_as_dims_default() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_empty("empty", MatClass::Double, &[0, 0]).unwrap();
    let bytes = mb.finish().unwrap();

    let f = File::from_bytes(bytes).unwrap();
    let ds = f.dataset("empty").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2]);
    assert_eq!(ds.read::<u64>().unwrap(), vec![0, 0]);
    let attrs = ds.attrs().unwrap();
    let empty = match &attrs["MATLAB_empty"] {
        AttrValue::U32(v) => u64::from(*v),
        AttrValue::U64(v) => *v,
        AttrValue::I32(v) => *v as u64,
        other => panic!("unexpected: {other:?}"),
    };
    assert_eq!(empty, 1);
}

/// A `.mat` file's whole purpose is to be read by MATLAB, and MATLAB reads MAT
/// v7.3 with HDF5 1.8.12 before R2021b — a library predating superblock 3.
/// So the MAT default is the 1.8 format, which is checked here against the raw
/// bytes rather than through a library that would read either version happily.
#[test]
fn the_default_mat_file_is_in_the_1_8_format() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_f64("values", &[3, 1], &[1.0, 2.0, 3.0]).unwrap();
    let bytes = mb.finish().unwrap();

    let sig = bytes::find_signature(&bytes, superblock::SIGNATURE)
        .expect("the file carries an HDF5 signature");
    assert_eq!(sig, 512, "the MAT userblock precedes the superblock");
    assert_eq!(
        superblock::version_at(&bytes, sig),
        2,
        "a version 3 superblock is a 1.10 addition MATLAB's loader cannot read"
    );

    // Opting into 1.10 is what a caller does to get compression, and it must
    // actually change the file.
    let options = Options::new().with_libver(LibVer::V110);
    let mut mb = MatBuilder::new(options);
    mb.write_f64("values", &[3, 1], &[1.0, 2.0, 3.0]).unwrap();
    let bytes = mb.finish().unwrap();
    assert_eq!(
        superblock::version_at(&bytes, bytes::sole_signature(&bytes, superblock::SIGNATURE)),
        3,
        "opting into 1.10 must raise the superblock version"
    );
}

#[rstest]
#[case::v18(LibVer::V18, 2)]
#[case::v110(LibVer::V110, 3)]
#[case::v112(LibVer::V112, 3)]
#[case::v114(LibVer::V114, 3)]
#[case::v200(LibVer::V200, 3)]
fn the_libver_option_selects_the_superblock_version(#[case] libver: LibVer, #[case] version: u8) {
    let mut mb = MatBuilder::new(Options::new().with_libver(libver));
    mb.write_f64("values", &[3, 1], &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(superblock::version_at(&mb.finish().unwrap(), 512), version);
}

/// Compression needs chunked storage, whose chunk indices need 1.10, so it
/// cannot be combined with the 1.8 default. Refused rather than resolved either
/// way: silently dropping compression loses what was asked for, and silently
/// raising the format produces a file MATLAB cannot load.
#[test]
fn compression_under_the_1_8_default_is_refused_by_name() {
    let options = Options::new().with_compression(Compression::Deflate {
        level: DeflateLevel::Four,
        shuffle: false,
    });
    let mut mb = MatBuilder::new(options);
    mb.write_f64("values", &[3, 1], &[1.0, 2.0, 3.0]).unwrap();
    assert!(matches!(
        mb.finish().unwrap_err(),
        MatError::CompressionNeedsNewerFormat
    ));

    // Raising the format is the documented way through, and it works.
    #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
    {
        let options = Options::new()
            .with_compression(Compression::Deflate {
                level: DeflateLevel::Four,
                shuffle: false,
            })
            .with_libver(LibVer::V110);
        let mut mb = MatBuilder::new(options);
        mb.write_f64("values", &[3, 1], &[1.0, 2.0, 3.0]).unwrap();
        let file = File::from_bytes(mb.finish().unwrap()).unwrap();
        assert_eq!(
            file.dataset("values").unwrap().read::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0]
        );
    }
}

#[test]
fn builder_debug_excludes_element_data() {
    let mut builder = MatBuilder::new(Options::default());
    builder.write_f64("values", &[1, 64], &[1.5; 64]).unwrap();

    assert_eq!(
        format!("{builder:?}"),
        format!(
            "MatBuilder {{ file: FileBuilder {{ datasets: 1, groups: 0, named_datatypes: 0, \
             attributes: 0, userblock_size: UserblockSize(512), \
             libver_bounds: Some((V18, V18)), file_space_settings: None, .. }}, \
             options: {:?}, open_structs: 0, .. }}",
            Options::default()
        )
    );
}

#[test]
fn struct_writer_debug_shows_builder() {
    let mut builder = MatBuilder::new(Options::default());
    let mut output = String::new();
    let mut expected = String::new();
    builder
        .struct_("fields", |writer| {
            output = format!("{writer:?}");
            expected = format!("StructWriter {{ mb: {:?} }}", writer.builder());
            Ok(())
        })
        .unwrap();

    assert_eq!(output, expected);
}

#[test]
fn cell_writer_debug_counts_elements() {
    let mut builder = MatBuilder::new(Options::default());
    let expected = format!("CellWriter {{ mb: {builder:?}, elements: 2 }}");
    let mut output = String::new();
    builder
        .cell("values", &[1, 2], |cell| {
            cell.push_scalar_f64(1.5)?.push_scalar_f64(2.5)?;
            output = format!("{cell:?}");
            Ok(())
        })
        .unwrap();

    assert_eq!(output, expected);
}
