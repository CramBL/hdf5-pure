#![cfg(all(feature = "serde", feature = "libhdf5"))]
//! The format boundary against the linked release of the C library, in both
//! directions.
//!
//! This crate writes one file per format bound and the C library reads each
//! back. A 1.8 library must reject the 1.10 format, whose version 3 superblock
//! it does not know, and open the 1.8 format. Every later release must open
//! both. The other way, the C library writes the same content under the oldest
//! and the newest format it has, and this crate reads each back.
//!
//! A file written under a lower bound of `LibVer::V18` and an upper bound that admits newer
//! content keeps its version 2 superblock. Every release must open it and read the 1.8 objects,
//! and only a chunked or native complex dataset is out of reach in a release that predates its
//! format. Under a lower bound of `LibVer::V18` or newer, the superblock version also matches the
//! one the C library writes under the same bounds.
//!
//! This is the one crosscheck that compiles against every release, 1.8
//! included, and a test whose expected result differs before 1.10 is gated on
//! the `__libhdf5-1.10` feature.

use std::path::Path;

use hdf5_pure::{
    AttrValue, ComplexType, DatasetBuilder, Datatype, DatatypeByteOrder, File,
    FileAccessProperties, FileBuilder, FileSpaceSettings, FloatingPointType, LibVer, MaxExtent,
};
use hdf5_pure_mat::{Complex64, Options};
use libhdf5::file::LibraryVersion;
use libhdf5::types::{FixedAscii, VarLenArray};
use libhdf5::{H5Type, ObjectReference as _, ObjectReference1, ReferencedObject};
#[cfg(not(feature = "__libhdf5-1.10"))]
use libhdf5::{MajorErrorCode, MinorErrorCode};
use rstest::rstest;
use serde::Serialize;

use test_util::superblock;

#[cfg(not(feature = "__libhdf5-1.10"))]
#[derive(Clone, Copy)]
enum V110Fixture {
    Mat,
    Plain,
}

#[derive(Serialize)]
struct Inner {
    count: u32,
    flag: bool,
}

/// The `.mat` content. The ragged member interns objects under `#refs#`, the
/// struct sequence interns a group per element, the `None` interns an empty
/// marker, and the complex member is a compound datatype.
#[derive(Serialize)]
struct Demo {
    values: Vec<f64>,
    label: String,
    nested: Inner,
    empty: Vec<f64>,
    ragged: Vec<Vec<i32>>,
    records: Vec<Inner>,
    optional: Vec<Option<f64>>,
    #[serde(serialize_with = "hdf5_pure_mat::complex::f64_array")]
    signal: Vec<Complex64>,
}

fn demo() -> Demo {
    Demo {
        values: vec![1.0, 2.0, 3.0],
        label: "demo".to_owned(),
        nested: Inner {
            count: 7,
            flag: true,
        },
        empty: Vec::new(),
        ragged: vec![vec![1], vec![2, 3]],
        records: vec![
            Inner {
                count: 11,
                flag: false,
            },
            Inner {
                count: 13,
                flag: true,
            },
        ],
        optional: vec![Some(1.5), None],
        signal: vec![Complex64::new(1.0, -2.0), Complex64::new(0.5, 0.25)],
    }
}

fn write_plain(path: &Path, libver: LibVer) {
    let mut b = plain_builder();
    b.with_libver_bounds(libver, libver);
    b.write(path).expect("write the plain fixture");
}

/// A plain `.h5`: attributes on all three kinds of object, a committed
/// datatype, a rank-3 dataspace, dense attributes and a group of many links.
/// The last three have 1.8 encodings that differ from the 1.10 ones.
fn plain_builder() -> FileBuilder {
    let mut b = FileBuilder::new();
    b.set_attr("root_attr", AttrValue::AsciiString("r".into()));
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0])
        .set_attr("units", AttrValue::AsciiString("m/s".into()));
    b.commit_datatype("reading_t", Datatype::i32());
    b.create_dataset("typed")
        .with_data::<i32>(&[3, 1, 4])
        .with_committed_datatype("reading_t")
        .set_attr_committed("baseline", AttrValue::I32(9), "reading_t");
    b.create_dataset("cube")
        .with_data::<i32>(&(0..24).collect::<Vec<_>>())
        .with_shape(&[2, 3, 4]);
    let dense = b.create_dataset("dense_attrs");
    dense.with_data::<i32>(&[1, 2]);
    for i in 0..12 {
        dense.set_attr(&format!("a{i:02}"), AttrValue::I32(i));
    }
    let wide = b.create_group("wide");
    for i in 0..64 {
        wide.create_dataset(&format!("m{i:03}"))
            .with_data::<i32>(&[i]);
    }
    let g = b.create_group("grp");
    g.set_attr("tag", AttrValue::I64(7));
    g.create_dataset("inner").with_data::<i32>(&[7, 8]);
    b
}

/// A dataset's numbers as `f64`, read with the type the file declares.
fn numbers(dataset: &libhdf5::Dataset) -> Vec<f64> {
    use libhdf5::types::{FloatSize, IntSize, TypeDescriptor};
    match dataset.dtype().unwrap().to_descriptor().unwrap() {
        TypeDescriptor::Float(FloatSize::U8) => dataset.read_raw::<f64>().unwrap(),
        TypeDescriptor::Float(FloatSize::U4) => dataset
            .read_raw::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect(),
        TypeDescriptor::Integer(IntSize::U4) => dataset
            .read_raw::<i32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect(),
        TypeDescriptor::Integer(IntSize::U8) => dataset
            .read_raw::<i64>()
            .unwrap()
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        TypeDescriptor::Unsigned(IntSize::U4) => dataset
            .read_raw::<u32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect(),
        TypeDescriptor::Unsigned(IntSize::U8) => dataset
            .read_raw::<u64>()
            .unwrap()
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        TypeDescriptor::Unsigned(IntSize::U1) => dataset
            .read_raw::<u8>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect(),
        other @ (TypeDescriptor::Integer(_)
        | TypeDescriptor::Unsigned(_)
        | TypeDescriptor::Boolean
        | TypeDescriptor::Enum(_)
        | TypeDescriptor::Compound(_)
        | TypeDescriptor::FixedArray(..)
        | TypeDescriptor::FixedAscii(_)
        | TypeDescriptor::FixedUnicode(_)
        | TypeDescriptor::VarLenArray(_)
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::VarLenUnicode
        | TypeDescriptor::Reference(_)) => {
            panic!("{}: unexpected element type {other:?}", dataset.name())
        }
    }
}

fn assert_numbers(file: &libhdf5::File, path: &str, want: &[f64]) {
    let dataset = file
        .dataset(path)
        .unwrap_or_else(|e| panic!("the C library opens {path}: {e}"));
    assert_eq!(numbers(&dataset), want, "{path}");
}

fn fixed_string(location: &libhdf5::Location, attr: &str) -> String {
    location
        .attr(attr)
        .unwrap_or_else(|e| panic!("the C library opens attribute {attr}: {e}"))
        .read_scalar::<FixedAscii<64>>()
        .unwrap_or_else(|e| panic!("the C library reads attribute {attr}: {e}"))
        .as_str()
        .to_owned()
}

/// The paths the object references in `path` resolve to.
fn targets(file: &libhdf5::File, path: &str) -> Vec<String> {
    file.dataset(path)
        .unwrap_or_else(|e| panic!("the C library opens {path}: {e}"))
        .read_raw::<ObjectReference1>()
        .unwrap_or_else(|e| panic!("the C library reads the references in {path}: {e}"))
        .iter()
        .map(|r| match r.dereference(file).unwrap() {
            ReferencedObject::Group(g) => g.name(),
            ReferencedObject::Dataset(d) => d.name(),
            ReferencedObject::Datatype(_) => panic!("{path} references a datatype"),
        })
        .collect()
}

/// What the C library must find in a plain fixture.
fn check_plain(c: &libhdf5::File) {
    assert_numbers(c, "values", &[1.0, 2.0, 3.0]);
    assert_eq!(fixed_string(&c.dataset("values").unwrap(), "units"), "m/s");
    assert_eq!(fixed_string(c, "root_attr"), "r");
    let grp = c.group("grp").unwrap();
    assert_eq!(grp.attr("tag").unwrap().read_scalar::<i64>().unwrap(), 7);
    assert_numbers(c, "grp/inner", &[7.0, 8.0]);

    c.committed_datatype("reading_t")
        .expect("the C library opens the committed datatype");
    let typed = c.dataset("typed").unwrap();
    assert!(
        typed.dtype().unwrap().is_committed(),
        "typed names the committed type"
    );
    assert_numbers(c, "typed", &[3.0, 1.0, 4.0]);
    assert_eq!(
        typed
            .attr("baseline")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        9
    );

    let cube = c.dataset("cube").unwrap();
    assert_eq!(cube.shape(), vec![2, 3, 4]);
    assert_eq!(numbers(&cube), (0..24).map(f64::from).collect::<Vec<_>>());

    let dense = c.dataset("dense_attrs").unwrap();
    assert_eq!(dense.attr_names().unwrap().len(), 12);
    assert_eq!(dense.attr("a00").unwrap().read_scalar::<i32>().unwrap(), 0);
    assert_eq!(dense.attr("a11").unwrap().read_scalar::<i32>().unwrap(), 11);

    assert_eq!(c.group("wide").unwrap().member_names().unwrap().len(), 64);
    assert_numbers(c, "wide/m000", &[0.0]);
    assert_numbers(c, "wide/m063", &[63.0]);
}

/// A `#refs#` path as the `.mat` writer names them.
fn r(n: u64) -> String {
    format!("/#refs#/ref_{n:016x}")
}

/// What the C library must find in the `.mat` written from `demo()`.
fn check_mat(c: &libhdf5::File) {
    assert_numbers(c, "values", &[1.0, 2.0, 3.0]);
    assert_numbers(c, "nested/count", &[7.0]);
    assert_numbers(c, "empty", &[0.0, 0.0]);

    assert_eq!(targets(c, "ragged"), [r(0), r(1)]);
    assert_eq!(targets(c, "records"), [r(2), r(3)]);
    assert_eq!(targets(c, "optional"), [r(4), r(5)]);
    assert_numbers(c, &r(0), &[1.0]);
    assert_numbers(c, &r(1), &[2.0, 3.0]);
    assert_numbers(c, &format!("{}/count", r(2)), &[11.0]);
    assert_numbers(c, &format!("{}/count", r(3)), &[13.0]);
    assert_numbers(c, &r(4), &[1.5]);
    assert_numbers(c, &r(5), &[0.0, 0.0]);
    for n in 0..6 {
        let object = c.group(&r(n)).map(|g| (*g).clone());
        let object = object.unwrap_or_else(|_| (**c.dataset(&r(n)).unwrap()).clone());
        assert_eq!(fixed_string(&object, "H5PATH"), r(n), "H5PATH of {}", r(n));
    }

    // `MATLAB_fields` is one variable-length array of single characters per
    // field name.
    let fields: Vec<String> = c
        .group(&r(2))
        .unwrap()
        .attr("MATLAB_fields")
        .unwrap()
        .read_raw::<VarLenArray<FixedAscii<1>>>()
        .expect("the C library reads MATLAB_fields")
        .iter()
        .map(|chars| chars.iter().map(|ch| ch.as_str().to_owned()).collect())
        .collect();
    assert_eq!(fields, ["count", "flag"]);

    let signal = c.dataset("signal").unwrap();
    let descriptor = signal.dtype().unwrap().to_descriptor().unwrap();
    let libhdf5::types::TypeDescriptor::Compound(compound) = descriptor else {
        panic!("signal is not a compound datatype: {descriptor:?}");
    };
    assert_eq!(compound.fields.len(), 2);
    let values: Vec<f64> = signal
        .read_raw::<Complex>()
        .unwrap()
        .into_iter()
        .flat_map(|z| [z.real, z.imag])
        .collect();
    assert_eq!(values, [1.0, -2.0, 0.5, 0.25]);
}

/// The compound the `.mat` writer uses for complex values.
#[derive(H5Type, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Complex {
    real: f64,
    imag: f64,
}

/// What the C library must find in the `.mat` written with the `string`
/// class: the MCOS subsystem, and one `#refs#` object without an `H5PATH`.
fn check_mat_string(c: &libhdf5::File) {
    assert_numbers(c, "label", &[3707764736.0, 2.0, 1.0, 1.0, 1.0, 1.0]);
    assert_numbers(c, &r(12), &[0.0, 0.0]);
    assert_eq!(targets(c, &r(15)), [r(13), r(14)]);
    let canonical = c.dataset(&r(8)).unwrap();
    assert_eq!(fixed_string(&canonical, "MATLAB_class"), "canonical empty");
    assert!(
        !canonical
            .attr_names()
            .unwrap()
            .iter()
            .any(|a| a == "H5PATH"),
        "{} carries no H5PATH",
        r(8)
    );
}

#[test]
fn the_1_8_format_this_crate_writes_opens_in_every_release() {
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("plain_v18.h5");
    write_plain(&plain, LibVer::V18);
    let mat = dir.path().join("mat_v18.mat");
    hdf5_pure_mat::to_file(&demo(), &mat).unwrap();
    let string = dir.path().join("mat_string_v18.mat");
    let options = Options::with_modern_strings();
    hdf5_pure_mat::to_file_with_options(&demo(), &string, &options).unwrap();

    for path in [&plain, &mat, &string] {
        assert_eq!(superblock::version(path), 2, "{}", path.display());
    }
    check_plain(&libhdf5::File::open(&plain).expect("libhdf5 opens the 1.8 plain file"));
    check_mat(&libhdf5::File::open(&mat).expect("libhdf5 opens the 1.8 mat file"));
    check_mat_string(
        &libhdf5::File::open(&string).expect("libhdf5 opens the 1.8 string-class file"),
    );
}

#[derive(Clone, Copy, Debug)]
enum NewerContent {
    Chunked,
    Complex,
    FsmPersistent,
    Paged,
    PagedPersistent,
    Resizable,
}

impl NewerContent {
    fn stage(self, builder: &mut FileBuilder) {
        match self {
            Self::Chunked => {
                stage_chunked(builder.create_dataset("newer"));
            }
            Self::Complex => {
                let component =
                    FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian);
                let datatype = Datatype::Complex(ComplexType::new(component).unwrap());
                builder
                    .create_dataset("newer")
                    .with_unallocated_storage(datatype, &[1]);
            }
            Self::FsmPersistent => {
                builder
                    .with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
            }
            Self::Paged => {
                builder.with_file_space_settings(FileSpaceSettings::page());
            }
            Self::PagedPersistent => {
                builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
            }
            Self::Resizable => {
                stage_chunked(builder.create_dataset("newer"))
                    .with_maxshape(&[MaxExtent::unlimited()]);
            }
        }
    }
}

fn stage_chunked(dataset: &mut DatasetBuilder) -> &mut DatasetBuilder {
    dataset.with_data::<i32>(&[1, 2, 3]).with_chunks(&[2])
}

fn write_newer(path: &Path, content: NewerContent) {
    let mut builder = plain_builder();
    builder.with_libver_bounds(LibVer::V18, LibVer::LATEST);
    content.stage(&mut builder);
    builder.write(path).unwrap();
    assert_eq!(superblock::version(path), 2);
}

#[rstest]
#[case::chunked(NewerContent::Chunked)]
#[case::complex(NewerContent::Complex)]
#[case::fsm_persistent(NewerContent::FsmPersistent)]
#[case::paged(NewerContent::Paged)]
#[case::paged_persistent(NewerContent::PagedPersistent)]
#[case::resizable(NewerContent::Resizable)]
fn every_release_reads_the_1_8_objects_beside_newer_content(#[case] content: NewerContent) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newer.h5");
    write_newer(&path, content);
    check_plain(&libhdf5::File::open(&path).unwrap());
}

#[test]
fn every_release_reads_the_1_8_objects_after_a_chunked_dataset_is_added() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edited.h5");
    write_plain(&path, LibVer::V18);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_libver_bounds(LibVer::V18, LibVer::LATEST),
    )
    .unwrap();
    file.root()
        .create_dataset("newer", |dataset| {
            stage_chunked(dataset);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    assert_eq!(superblock::version(&path), 2);
    let file = libhdf5::File::open(&path).unwrap();
    check_plain(&file);
    #[cfg(feature = "__libhdf5-1.10")]
    assert_numbers(&file, "newer", &[1.0, 2.0, 3.0]);
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::chunked(NewerContent::Chunked)]
#[case::resizable(NewerContent::Resizable)]
fn releases_from_1_10_on_read_and_write_a_chunked_dataset_under_a_version_2_superblock(
    #[case] content: NewerContent,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newer.h5");
    write_newer(&path, content);
    let file = libhdf5::File::open_rw(&path).unwrap();
    assert_numbers(&file, "newer", &[1.0, 2.0, 3.0]);
    file.dataset("newer").unwrap().write(&[4, 5, 6]).unwrap();
    file.close().unwrap();
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("newer")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [4, 5, 6]
    );
}

#[cfg(feature = "__libhdf5-2")]
#[test]
fn releases_from_2_0_on_open_a_complex_dataset_under_a_version_2_superblock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newer.h5");
    write_newer(&path, NewerContent::Complex);
    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(file.dataset("newer").unwrap().shape(), [1]);
}

// H5O_layout_decode in H5Olayout.c, HDF5 1.8.23, and H5O__dtype_decode_helper in H5Odtype.c,
// HDF5 1.14.6, reject a message version they do not know with these descriptions.
#[cfg(not(feature = "__libhdf5-2"))]
#[rstest]
#[cfg_attr(
    not(feature = "__libhdf5-1.10"),
    case::chunked(NewerContent::Chunked, "bad version number for layout message")
)]
#[case::complex(NewerContent::Complex, "bad version number for datatype message")]
fn earlier_releases_reject_only_the_newer_dataset(
    #[case] content: NewerContent,
    #[case] description: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newer.h5");
    write_newer(&path, content);
    let file = libhdf5::File::open(&path).unwrap();
    let error = file.dataset("newer").unwrap_err();
    let Some(stack) = error.stack() else {
        panic!("expected a native HDF5 error stack, got {error:?}");
    };
    assert!(
        stack.iter().any(|frame| frame.desc() == description),
        "{error:?}"
    );
    check_plain(&file);
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest]
#[case::v18_only(
    (LibVer::V18, LibVer::V18),
    (LibraryVersion::V18, LibraryVersion::V18),
)]
#[case::v18_to_latest(
    (LibVer::V18, LibVer::LATEST),
    (LibraryVersion::V18, LibraryVersion::latest()),
)]
#[case::v110_to_latest(
    (LibVer::V110, LibVer::LATEST),
    (LibraryVersion::V110, LibraryVersion::latest()),
)]
#[case::latest_only(
    (LibVer::LATEST, LibVer::LATEST),
    (LibraryVersion::latest(), LibraryVersion::latest()),
)]
fn the_superblock_version_matches_libhdf5_under_the_same_bounds(
    #[case] (low, high): (LibVer, LibVer),
    #[case] (native_low, native_high): (LibraryVersion, LibraryVersion),
) {
    let dir = tempfile::tempdir().unwrap();
    let native = dir.path().join("native.h5");
    libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_bounds(native_low, native_high))
        .create(&native)
        .unwrap()
        .close()
        .unwrap();
    let pure = dir.path().join("pure.h5");
    let mut builder = plain_builder();
    builder.with_libver_bounds(low, high);
    builder.write(&pure).unwrap();
    assert_eq!(superblock::version(&pure), superblock::version(&native));
}

/// The plain and `.mat` fixtures in the 1.10 format, both with a version 3
/// superblock.
fn write_v110(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let plain = dir.join("plain_v110.h5");
    write_plain(&plain, LibVer::V110);
    let mat = dir.join("mat_v110.mat");
    let options = Options::new().with_libver(LibVer::V110);
    hdf5_pure_mat::to_file_with_options(&demo(), &mat, &options).unwrap();
    for path in [&plain, &mat] {
        assert_eq!(superblock::version(path), 3, "{}", path.display());
    }
    (plain, mat)
}

#[cfg(feature = "__libhdf5-1.10")]
#[test]
fn the_1_10_format_this_crate_writes_opens_from_1_10_on() {
    let dir = tempfile::tempdir().unwrap();
    let (plain, mat) = write_v110(dir.path());
    check_plain(&libhdf5::File::open(&plain).expect("libhdf5 opens the 1.10 plain file"));
    check_mat(&libhdf5::File::open(&mat).expect("libhdf5 opens the 1.10 mat file"));
}

// H5F_sblock_load in H5Fsuper_cache.c, HDF5 1.8.23, reports an unknown superblock
// version as File/BadValue with the version diagnostic.
#[cfg(not(feature = "__libhdf5-1.10"))]
#[rstest]
#[case::plain(V110Fixture::Plain)]
#[case::mat(V110Fixture::Mat)]
fn the_1_10_format_this_crate_writes_is_rejected_before_1_10(#[case] fixture: V110Fixture) {
    let dir = tempfile::tempdir().unwrap();
    let (plain, mat) = write_v110(dir.path());
    let path = match fixture {
        V110Fixture::Mat => &mat,
        V110Fixture::Plain => &plain,
    };
    let error = libhdf5::File::open(path).unwrap_err();
    let Some(stack) = error.stack() else {
        panic!("expected a native HDF5 error stack, got {error:?}");
    };
    let frame = stack.last().expect("native rejection has no error frames");
    assert_eq!(
        (
            frame.major_code(),
            frame.minor_code(),
            frame.func(),
            frame.desc()
        ),
        (
            MajorErrorCode::File,
            MinorErrorCode::BadValue,
            "H5F_sblock_load",
            "bad superblock version number"
        ),
        "libhdf5 {:?}: {error:?}",
        libhdf5::library_version()
    );
}

/// libhdf5's version of the plain fixture, plus a reference dataset and
/// a compound dataset, which this crate's whole-file writer covers through
/// `.mat` output instead.
fn c_write(path: &Path, low: LibraryVersion, high: LibraryVersion) {
    let file = libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(low, high))
        .create(path)
        .unwrap_or_else(|e| panic!("the C library creates {}: {e}", path.display()));
    file.new_attr::<FixedAscii<1>>()
        .shape(())
        .create("root_attr")
        .unwrap()
        .write_scalar(&FixedAscii::<1>::from_ascii("r").unwrap())
        .unwrap();
    let values = file
        .new_dataset::<f64>()
        .shape([3])
        .create("values")
        .unwrap();
    values.write(&[1.0, 2.0, 3.0]).unwrap();
    values
        .new_attr::<FixedAscii<3>>()
        .shape(())
        .create("units")
        .unwrap()
        .write_scalar(&FixedAscii::<3>::from_ascii("m/s").unwrap())
        .unwrap();

    let reading_t = libhdf5::Datatype::from_type::<i32>().unwrap();
    file.commit_datatype("reading_t", &reading_t).unwrap();
    let typed = file
        .new_dataset_builder()
        .empty_as(&reading_t)
        .shape([3])
        .create("typed")
        .unwrap();
    typed.write(&[3i32, 1, 4]).unwrap();
    typed
        .new_attr::<i32>()
        .shape(())
        .create("baseline")
        .unwrap()
        .write_scalar(&9i32)
        .unwrap();

    file.new_dataset::<i32>()
        .shape([2, 3, 4])
        .create("cube")
        .unwrap()
        .write_raw(&(0..24).collect::<Vec<i32>>())
        .unwrap();

    let dense = file
        .new_dataset::<i32>()
        .shape([2])
        .create("dense_attrs")
        .unwrap();
    dense.write(&[1i32, 2]).unwrap();
    for i in 0..12i32 {
        dense
            .new_attr::<i32>()
            .shape(())
            .create(format!("a{i:02}").as_str())
            .unwrap()
            .write_scalar(&i)
            .unwrap();
    }

    let wide = file.create_group("wide").unwrap();
    for i in 0..64i32 {
        wide.new_dataset::<i32>()
            .shape([1])
            .create(format!("m{i:03}").as_str())
            .unwrap()
            .write(&[i])
            .unwrap();
    }

    let grp = file.create_group("grp").unwrap();
    grp.new_attr::<i64>()
        .shape(())
        .create("tag")
        .unwrap()
        .write_scalar(&7i64)
        .unwrap();
    grp.new_dataset::<i32>()
        .shape([2])
        .create("inner")
        .unwrap()
        .write(&[7i32, 8])
        .unwrap();

    let refs = [
        ObjectReference1::create(&file, "grp").unwrap(),
        ObjectReference1::create(&file, "values").unwrap(),
    ];
    file.new_dataset::<ObjectReference1>()
        .shape([2])
        .create("refs")
        .unwrap()
        .write(&refs)
        .unwrap();

    file.new_dataset::<Complex>()
        .shape([2])
        .create("signal")
        .unwrap()
        .write(&[
            Complex {
                real: 1.0,
                imag: -2.0,
            },
            Complex {
                real: 0.5,
                imag: 0.25,
            },
        ])
        .unwrap();
    file.close().unwrap();
}

/// What this crate must find in the C library's file, the compound aside.
fn check_c_written(path: &Path) {
    let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e:?}", path.display()));
    assert_eq!(
        f.dataset("values").unwrap().read::<f64>().unwrap(),
        [1.0, 2.0, 3.0]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(f.dataset("values").unwrap().attrs().unwrap()).get("units"),
        Some(&AttrValue::AsciiString("m/s".into()))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(f.root().attrs().unwrap()).get("root_attr"),
        Some(&AttrValue::AsciiString("r".into()))
    );
    let grp = f.group("grp").unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(grp.attrs().unwrap()).get("tag"),
        Some(&AttrValue::I64(7))
    );
    assert_eq!(
        f.dataset("grp/inner").unwrap().read::<i32>().unwrap(),
        [7, 8]
    );

    assert_eq!(f.root().named_datatypes().unwrap(), ["reading_t"]);
    let typed = f.dataset("typed").unwrap();
    assert_eq!(typed.read::<i32>().unwrap(), [3, 1, 4]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(typed.attrs().unwrap()).get("baseline"),
        Some(&AttrValue::I32(9))
    );

    let cube = f.dataset("cube").unwrap();
    assert_eq!(cube.shape().unwrap(), [2, 3, 4]);
    assert_eq!(cube.read::<i32>().unwrap(), (0..24).collect::<Vec<_>>());

    let dense = test_util_hdf5::attr::attrs_map(f.dataset("dense_attrs").unwrap().attrs().unwrap());
    assert_eq!(dense.len(), 12);
    assert_eq!(dense.get("a00"), Some(&AttrValue::I32(0)));
    assert_eq!(dense.get("a11"), Some(&AttrValue::I32(11)));

    let wide = f.group("wide").unwrap();
    assert_eq!(wide.datasets().unwrap().len(), 64);
    assert_eq!(f.dataset("wide/m063").unwrap().read::<i32>().unwrap(), [63]);

    let refs = f.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(refs.len(), 2);
    assert!(
        matches!(refs[0], hdf5_pure::Object::Group(_)),
        "refs[0] is the group"
    );
    let hdf5_pure::Object::Dataset(d) = &refs[1] else {
        panic!("refs[1] is {:?}, not the values dataset", refs[1]);
    };
    assert_eq!(d.read::<f64>().unwrap(), [1.0, 2.0, 3.0]);
}

/// The compound in the C library's file, read through its declared members.
fn check_compound(path: &Path) {
    let f = File::open(path).unwrap();
    let signal = f.dataset("signal").unwrap();
    let Datatype::Compound(compound) = signal.datatype().unwrap() else {
        panic!("signal is not a compound datatype");
    };
    assert_eq!(compound.members().len(), 2);
    let bytes = signal.read_raw().unwrap();
    let (pairs, rest) = bytes.as_chunks::<8>();
    assert!(rest.is_empty(), "signal holds whole f64 values");
    let values: Vec<f64> = pairs
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect();
    assert_eq!(values, [1.0, -2.0, 0.5, 0.25]);
}

#[test]
#[cfg(target_endian = "little")]
fn this_crate_reads_the_oldest_format_the_release_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("oldest.h5");
    c_write(&path, LibraryVersion::Earliest, LibraryVersion::latest());
    assert_eq!(superblock::version(&path), 0);
    check_c_written(&path);
    check_compound(&path);
}

#[cfg(not(feature = "__libhdf5-1.10"))]
#[test]
#[cfg(target_endian = "little")]
fn this_crate_reads_the_newest_format_the_release_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newest.h5");
    c_write(&path, LibraryVersion::latest(), LibraryVersion::latest());
    assert_eq!(superblock::version(&path), 2);
    check_c_written(&path);
    check_compound(&path);
}

#[cfg(feature = "__libhdf5-1.10")]
#[test]
#[cfg(target_endian = "little")]
fn this_crate_reads_the_newest_format_the_release_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("newest.h5");
    c_write(&path, LibraryVersion::latest(), LibraryVersion::latest());
    assert_eq!(superblock::version(&path), 3);
    check_c_written(&path);
    check_compound(&path);
}
