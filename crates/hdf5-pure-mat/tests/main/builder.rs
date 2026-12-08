use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hdf5_pure::{AttrValue, DeflateLevel, File, LibVer};
use hdf5_pure_mat::{
    Compression, EmptyMarkerEncoding, InvalidNamePolicy, MatBuilder, MatClass, MatError,
    OneDimensionalMode, Options, userblock, utf16,
};

struct TempMatPath {
    path: PathBuf,
}

impl TempMatPath {
    fn new(label: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("hdf5-pure-mat-{label}-{pid}-{id}.mat"));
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

#[test]
fn finish_finish_to_and_write_emit_identical_bytes_with_valid_userblock() {
    let build = || {
        let mut mb = MatBuilder::new(Options::default());
        mb.write_f64("signal", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        mb
    };

    let bytes = build().finish().unwrap();
    userblock::verify_header(&bytes).unwrap();
    let userblock_len = usize::try_from(userblock::USERBLOCK_SIZE).unwrap();
    assert!(hdf5_pure::is_hdf5_bytes(&bytes[userblock_len..]));

    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(bytes, streamed);

    let temp = TempMatPath::new("write-identical");
    build().write(&temp.path).unwrap();
    let on_disk = fs::read(&temp.path).unwrap();
    assert_eq!(bytes, on_disk);

    let file = File::open(&temp.path).unwrap();
    let ds = file.dataset("signal").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![3, 2]);
    assert_eq!(ds.read_f64().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(read_class(&file, "signal"), "double");
    drop(ds);
    drop(file);
}

#[test]
fn mat_builder_writes_numeric_logical_char_complex_empty_and_string_objects() {
    let mut mb = MatBuilder::new(Options::default());
    mb.write_scalar_logical("flag", true)
        .unwrap()
        .write_logical("mask", &[2, 1], &[1, 0])
        .unwrap()
        .write_char("greeting", "hi")
        .unwrap()
        .write_complex_f64("zf", &[2, 1], &[(1.0, -2.0), (3.5, 4.5)])
        .unwrap()
        .write_complex_i16("zi", &[1, 2], &[(-10, 20), (30, -40)])
        .unwrap()
        .write_complex_i16("zi_empty", &[0, 0], &[])
        .unwrap()
        .write_empty("empty_double", MatClass::Double, &[0, 3])
        .unwrap()
        .write_empty_struct_array("empty_struct")
        .unwrap()
        .write_string_object("modern", &["alpha".to_owned(), "beta".to_owned()], &[2, 1])
        .unwrap();

    let bytes = mb.finish().unwrap();
    let file = File::from_bytes(bytes).unwrap();

    assert_eq!(read_class(&file, "flag"), "logical");
    assert_eq!(
        file.dataset("flag").unwrap().attrs().unwrap()["MATLAB_int_decode"],
        AttrValue::I32(1)
    );
    assert_eq!(file.dataset("flag").unwrap().read_u8().unwrap(), vec![1]);

    assert_eq!(read_class(&file, "mask"), "logical");
    assert_eq!(file.dataset("mask").unwrap().shape().unwrap(), vec![1, 2]);
    assert_eq!(file.dataset("mask").unwrap().read_u8().unwrap(), vec![1, 0]);

    assert_eq!(read_class(&file, "greeting"), "char");
    let greeting_units = file.dataset("greeting").unwrap().read_u16().unwrap();
    assert_eq!(utf16::decode_utf16(&greeting_units).unwrap(), "hi");
    assert_eq!(
        file.dataset("greeting").unwrap().attrs().unwrap()["MATLAB_int_decode"],
        AttrValue::I32(2)
    );

    assert_eq!(read_class(&file, "zf"), "double");
    assert_eq!(file.dataset("zf").unwrap().shape().unwrap(), vec![1, 2]);
    let expected_zf: Vec<u8> = [1.0f64, -2.0, 3.5, 4.5]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert_eq!(file.dataset("zf").unwrap().read_raw().unwrap(), expected_zf);

    assert_eq!(read_class(&file, "zi"), "int16");
    assert_eq!(file.dataset("zi").unwrap().shape().unwrap(), vec![2, 1]);
    let zi_raw = file.dataset("zi").unwrap().read_raw().unwrap();
    let expected_zi: Vec<u8> = [-10i16, 20, 30, -40]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    assert_eq!(zi_raw, expected_zi);

    assert_eq!(read_class(&file, "zi_empty"), "int16");
    assert_eq!(
        file.dataset("zi_empty").unwrap().shape().unwrap(),
        vec![0, 0]
    );
    assert!(
        !file
            .dataset("zi_empty")
            .unwrap()
            .attrs()
            .unwrap()
            .contains_key("MATLAB_empty")
    );

    assert_eq!(read_class(&file, "empty_double"), "double");
    assert_eq!(
        file.dataset("empty_double").unwrap().attrs().unwrap()["MATLAB_empty"],
        AttrValue::U32(1)
    );
    assert_eq!(
        file.dataset("empty_double").unwrap().read_u64().unwrap(),
        vec![0, 3]
    );

    assert_eq!(read_class(&file, "empty_struct"), "struct");
    assert_eq!(
        file.dataset("empty_struct").unwrap().read_u64().unwrap(),
        vec![0, 0]
    );

    assert_eq!(read_class(&file, "modern"), "string");
    assert_eq!(
        file.dataset("modern").unwrap().attrs().unwrap()["MATLAB_object_decode"],
        AttrValue::I32(3)
    );
    assert_eq!(read_class(&file, "#subsystem#/MCOS"), "FileWrapper__");
}

#[test]
fn empty_marker_zero_element_encoding_writes_typed_zero_element_dataset() {
    let mut opts = Options::default();
    opts.empty_marker_encoding = EmptyMarkerEncoding::ZeroElement;

    let mut mb = MatBuilder::new(opts);
    mb.write_f32("empty_single", &[0, 2], &[]).unwrap();
    let file = File::from_bytes(mb.finish().unwrap()).unwrap();

    let ds = file.dataset("empty_single").unwrap();
    assert_eq!(read_class(&file, "empty_single"), "single");
    assert_eq!(ds.shape().unwrap(), vec![2, 0]);
    assert_eq!(ds.read_f32().unwrap(), Vec::<f32>::new());
    assert_eq!(ds.attrs().unwrap()["MATLAB_empty"], AttrValue::U32(1));
}

#[test]
fn struct_writer_nests_fields_sanitizes_names_and_records_matlab_fields() {
    let mut opts = Options::default();
    opts.invalid_name_policy = InvalidNamePolicy::Sanitize;
    opts.one_dimensional_mode = OneDimensionalMode::RowVector;

    let mut mb = MatBuilder::new(opts);
    mb.struct_("outer", |s| {
        assert_eq!(s.vector_dims(4), [1, 4]);
        s.write_scalar_i32("1bad", 10)?
            .write_scalar_i32("1bad", 20)?
            .write_complex_f32("pair", &[1, 1], &[(1.0, 2.0)])?
            .struct_("inner", |inner| {
                inner.builder().write_scalar_u16("count", 9)?;
                Ok(())
            })?;
        Ok(())
    })
    .unwrap();

    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    let outer = file.group("outer").unwrap();
    let attrs = outer.attrs().unwrap();
    assert_eq!(
        attrs["MATLAB_class"],
        AttrValue::AsciiString("struct".into())
    );
    assert_eq!(
        attrs["MATLAB_fields"],
        AttrValue::VarLenAsciiCharArray(vec![
            "x1bad".into(),
            "x1bad_1".into(),
            "pair".into(),
            "inner".into(),
        ])
    );
    assert_eq!(
        file.dataset("outer/x1bad").unwrap().read_i32().unwrap(),
        vec![10]
    );
    assert_eq!(
        file.dataset("outer/x1bad_1").unwrap().read_i32().unwrap(),
        vec![20]
    );
    let expected_pair: Vec<u8> = [1.0f32, 2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(
        file.dataset("outer/pair").unwrap().read_raw().unwrap(),
        expected_pair
    );
    assert_eq!(
        file.dataset("outer/inner/count")
            .unwrap()
            .read_u16()
            .unwrap(),
        vec![9]
    );
}

#[test]
fn struct_writer_rejects_invalid_name_under_error_policy() {
    let mut mb = MatBuilder::new(Options::default());
    let err = mb
        .struct_("valid", |s| {
            s.write_scalar_f64("9invalid", 1.0)?;
            Ok(())
        })
        .err()
        .expect("invalid MATLAB identifier should fail");
    let MatError::Custom(message) = err else {
        panic!("expected MatError::Custom, got {err:?}");
    };
    assert!(message.contains("9invalid"), "{message}");
}

#[test]
fn cell_writer_writes_nested_structs_cells_complex_and_empty_cells() {
    let mut mb = MatBuilder::new(Options::default());
    mb.cell("items", &[4, 1], |c| {
        c.push_scalar_f64(3.25)?
            .push_char("abc")?
            .push_complex_f64(&[1, 1], &[(2.0, -3.0)])?
            .push_struct(|s| {
                s.write_scalar_i64("id", 42)?;
                Ok(())
            })?;
        Ok(())
    })
    .unwrap()
    .cell("empty_cell", &[0, 0], |_| Ok(()))
    .unwrap();

    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    assert_eq!(read_class(&file, "items"), "cell");
    assert_eq!(file.dataset("items").unwrap().shape().unwrap(), vec![1, 4]);

    assert_eq!(
        file.dataset("#refs#/ref_0000000000000000")
            .unwrap()
            .attrs()
            .unwrap()["H5PATH"],
        AttrValue::AsciiString("/#refs#/ref_0000000000000000".into())
    );
    assert_eq!(
        file.dataset("#refs#/ref_0000000000000000")
            .unwrap()
            .read_f64()
            .unwrap(),
        vec![3.25]
    );
    let expected_cell_complex: Vec<u8> = [2.0f64, -3.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert_eq!(
        file.dataset("#refs#/ref_0000000000000002")
            .unwrap()
            .read_raw()
            .unwrap(),
        expected_cell_complex
    );
    let ref_struct = file.group("#refs#/ref_0000000000000003").unwrap();
    assert_eq!(
        ref_struct.attrs().unwrap()["H5PATH"],
        AttrValue::AsciiString("/#refs#/ref_0000000000000003".into())
    );
    assert_eq!(
        file.dataset("#refs#/ref_0000000000000003/id")
            .unwrap()
            .read_i64()
            .unwrap(),
        vec![42]
    );

    assert_eq!(read_class(&file, "empty_cell"), "cell");
    assert_eq!(
        file.dataset("empty_cell").unwrap().attrs().unwrap()["MATLAB_empty"],
        AttrValue::U32(1)
    );
}

#[test]
fn compression_with_v18_libver_is_rejected() {
    let mut opts = Options::default();
    opts.compression = Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: true,
    };
    opts.libver = LibVer::V18;

    let mut mb = MatBuilder::new(opts);
    mb.write_f64("v", &[1, 3], &[1.0, 2.0, 3.0]).unwrap();
    let err = mb.finish().unwrap_err();
    assert!(
        matches!(err, MatError::CompressionNeedsNewerFormat),
        "{err:?}"
    );
}

#[cfg(feature = "deflate")]
#[test]
fn compression_with_v110_libver_roundtrips() {
    let mut opts = Options::default();
    opts.compression = Compression::Deflate {
        level: DeflateLevel::Six,
        shuffle: true,
    };
    opts.libver = LibVer::V110;

    let mut mb = MatBuilder::new(opts);
    mb.write_f64("v", &[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let file = File::from_bytes(mb.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("v").unwrap().read_f64().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}
