#![cfg(feature = "libhdf5")]
//! Reference-C-library interop for the HDF5 1.8 output format
//! (`FileBuilder::with_libver_bounds` with a lower bound of `LibVer::V18` or older).
//!
//! The 1.8 format exists because a reader older than 1.10 cannot open what this
//! crate writes by default: MATLAB linked HDF5 1.8.12 before R2021b, and a
//! version 3 superblock is a 1.10 addition it does not understand. What this
//! module checks is that the *older encoding is still a correct file* — the
//! version 2 superblock and version 3 data-layout messages carry the same
//! content, and the current C library reads and writes every part of it.
//!
//! It cannot check the boundary itself. The `hdf5-metno` dev-dependency builds a
//! current libhdf5, which reads both formats without complaint, so nothing here
//! would fail if the bound stopped working. `crates/crosscheck/tests/main/libver_matrix.rs`
//! covers that half against every release the interop workflow builds, 1.8.23
//! included.
//!
//! Measured there when this landed, so the boundary is observed rather than
//! inferred from the format specification:
//!
//! ```text
//! superblock 3 (the default through 0.33.0)  h5dump: unable to open file, exit 1
//! superblock 2 (the 1.8 format)              h5dump: reads data, groups, attributes
//! ```
//!
//! Note what the first line is not: 1.8 does not degrade, warn, or read part of
//! the file. It cannot open it at all — which is exactly the reported symptom of
//! `h5disp` working while `load` fails, since those reach different HDF5
//! versions inside MATLAB.
//!
//! Two groups of tests cover other bounds. Under a *lower* bound of
//! `LibVer::LATEST` the writer writes the same 1.10 format it emits by default, and the C library
//! must read the file. An overwrite under an upper bound of `LibVer::V18` must not replace a
//! version 1 chunk B-tree with a 1.10 chunk index.

#[cfg(feature = "__libhdf5-1.10")]
use std::path::Path;

use hdf5_pure::UserblockSize;
use hdf5_pure::{AttrValue, File, FileBuilder, LibVer};
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure::{
    ChunkIndex, Datatype, Error, FileAccessProperties, FileCreateProperties, FormatError,
};
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::file::LibraryVersion;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::types::VarLenUnicode;

use test_util::bytes;
use test_util::superblock;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::dataset;
#[cfg(feature = "__libhdf5-1.10")]
use test_util_hdf5::numeric::ByteOrder;

/// A file exercising everything the 1.8 format still carries: contiguous
/// datasets of two types, compact attributes on all three kinds of object, a
/// subgroup, and a userblock (the MAT v7.3 shape).
fn write_v18(path: &std::path::Path) {
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.with_userblock(UserblockSize::MIN);
    b.set_attr("root_attr", AttrValue::AsciiString("r".into()));
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0])
        .set_attr("MATLAB_class", AttrValue::AsciiString("double".into()));
    let mut g = b.create_group("grp");
    g.set_attr("tag", AttrValue::I64(7));
    g.create_dataset("inner").with_data::<i32>(&[7, 8]);
    let g = g.finish();
    b.add_group(g);
    b.write(path).unwrap();
}

#[test]
fn c_reads_every_part_of_a_1_8_format_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18.h5");
    write_v18(&path);

    // The superblock version is the whole point, so read it out of the bytes
    // rather than trusting a library to report it.
    let bytes = std::fs::read(&path).unwrap();
    let sig = bytes::find_signature(&bytes, superblock::SIGNATURE)
        .expect("the file carries an HDF5 signature");
    assert_eq!(sig, 512, "the userblock precedes the superblock");
    assert_eq!(
        superblock::version_at(&bytes, sig),
        2,
        "version 2 superblock"
    );

    let f = libhdf5::File::open(&path).unwrap();
    let d = f.dataset("values").unwrap();
    assert_eq!(d.read_raw::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(d.attr_names().unwrap(), vec!["MATLAB_class".to_string()]);
    assert_eq!(d.loc_info().unwrap().num_attrs, 1);

    let g = f.group("grp").unwrap();
    assert_eq!(g.attr_names().unwrap(), vec!["tag".to_string()]);
    assert_eq!(g.loc_info().unwrap().num_attrs, 1);
    assert_eq!(
        g.dataset("inner").unwrap().read_raw::<i32>().unwrap(),
        vec![7, 8]
    );

    assert_eq!(f.attr_names().unwrap(), vec!["root_attr".to_string()]);
    assert_eq!(f.loc_info().unwrap().num_attrs, 1);
}

/// libhdf5 must also be able to *modify* the file. This is
/// the check that caught the missing Group Info message in earlier releases.
///
/// Written without a userblock, unlike the read test above. A userblock file the
/// C library has modified is unreadable here for reasons that have nothing to do
/// with the format version (it reproduces identically on a version 3 superblock,
/// so it predates this bound), and pinning that failure into this module would
/// make a 1.8-format test fail for an unrelated repair.
#[test]
fn c_writes_into_a_1_8_format_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18_rw.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    let mut g = b.create_group("grp");
    g.create_dataset("inner").with_data::<i32>(&[7, 8]);
    let g = g.finish();
    b.add_group(g);
    b.write(&path).unwrap();

    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.new_dataset::<i32>()
            .shape([3])
            .create("added")
            .unwrap()
            .write(&[4, 5, 6])
            .unwrap();
        f.group("grp")
            .unwrap()
            .new_dataset::<f64>()
            .shape([2])
            .create("added_inner")
            .unwrap()
            .write(&[1.5, 2.5])
            .unwrap();
    }

    // libhdf5's additions land in a file this crate still reads whole.
    let f = File::open(&path).unwrap();
    assert_eq!(f.libver_bound(), LibVer::V18);
    assert_eq!(
        f.dataset("added").unwrap().read::<i32>().unwrap(),
        vec![4, 5, 6]
    );
    assert_eq!(
        f.dataset("values").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("grp/added_inner").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5]
    );
}

/// An edit session preserves the superblock version it opened, and writes its
/// contiguous additions in that file's own format rather than the writer's
/// default. So a `.mat` file that gains a variable through `open_rw` is still
/// the 1.8 file it was, which is the thing the MAT default would otherwise lose
/// on the first edit.
///
/// Chunked additions are the documented exception and are *not* refused: a
/// chunked dataset needs a 1.10 chunk index whatever the superblock says, and
/// refusing would take away in-place editing of every file the C library wrote
/// under its own default bounds (issue #101, `crates/crosscheck/tests/main/edit.rs`).
#[test]
fn an_edit_session_keeps_a_1_8_file_in_the_1_8_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v18_edit.h5");
    write_v18(&path);

    {
        let s = File::open_rw(&path).unwrap();
        s.root()
            .create_dataset("flat", |d| {
                d.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        s.dataset("values")
            .unwrap()
            .set_attr("added", AttrValue::I64(5))
            .unwrap();
        s.commit().unwrap();
    }

    let bytes = std::fs::read(&path).unwrap();
    let sig = bytes::find_signature(&bytes, superblock::SIGNATURE)
        .expect("the file carries an HDF5 signature");
    assert_eq!(
        superblock::version_at(&bytes, sig),
        2,
        "the commit kept the version 2 superblock"
    );

    let f = File::open(&path).unwrap();
    assert_eq!(f.libver_bound(), LibVer::V18, "the file stayed 1.8");
    assert_eq!(
        f.dataset("flat").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    drop(f);

    // libhdf5 reads the edited file whole, including the attribute the
    // edit added — which it can only count because the rewritten header carries
    // an Attribute Info message.
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("flat").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    let d = f.dataset("values").unwrap();
    assert_eq!(d.read_raw::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(d.loc_info().unwrap().num_attrs, 2);
}

/// Under a *lower* bound of `LibVer::LATEST` both entry points write the newest
/// format the writer emits, the 1.10 one.
/// libhdf5 reading the result is what says the file is a real one and not
/// merely one this crate accepted.
#[cfg(feature = "__libhdf5-1.10")]
#[test]
fn c_reads_a_file_written_at_a_lower_bound_of_latest() {
    let dir = tempfile::tempdir().unwrap();

    let via_builder = dir.path().join("latest_builder.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::LATEST, LibVer::LATEST);
    b.set_attr("root_attr", AttrValue::AsciiString("r".into()));
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    b.write(&via_builder).unwrap();

    let via_properties = dir.path().join("latest_created.h5");
    {
        let f = File::create_with_options(
            &via_properties,
            FileCreateProperties::new().with_libver_bounds(LibVer::LATEST, LibVer::LATEST),
            FileAccessProperties::new(),
        )
        .expect("a lower bound of LATEST is satisfied by the 1.10 format");
        f.root()
            .create_dataset("values", |d| {
                d.with_data::<f64>(&[1.0, 2.0, 3.0]);
            })
            .unwrap();
        f.root()
            .set_attr("root_attr", AttrValue::AsciiString("r".into()))
            .unwrap();
        f.commit().unwrap();
    }

    for path in [via_builder, via_properties] {
        let bytes = std::fs::read(&path).unwrap();
        let sig = bytes::find_signature(&bytes, superblock::SIGNATURE)
            .expect("the file carries an HDF5 signature");
        assert_eq!(
            superblock::version_at(&bytes, sig),
            3,
            "{}: the 1.10 format, not one 1.12 or 1.14 would have named",
            path.display()
        );

        // Released before the C library opens the same file: Windows OS locks
        // are mandatory.
        let f = File::open(&path).unwrap();
        assert_eq!(f.libver_bound(), LibVer::V110);
        assert_eq!(f.libver_bound(), LibVer::WRITER_DEFAULT);
        drop(f);

        let f = libhdf5::File::open(&path).unwrap();
        assert_eq!(
            f.dataset("values").unwrap().read_raw::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0],
            "{}",
            path.display()
        );
        assert_eq!(f.attr_names().unwrap(), vec!["root_attr".to_string()]);
    }
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest::rstest]
#[case::fixed_size(OverwrittenValues::Integer)]
#[case::variable_length(OverwrittenValues::VariableLengthString)]
fn an_overwrite_rejects_replacing_a_version_1_b_tree_above_the_upper_bound(
    #[case] values: OverwrittenValues,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("version_1_b_tree.h5");
    values.write_version_1_b_tree(&path);
    let original = std::fs::read(&path).unwrap();
    let error = values.overwrite(&path, LibVer::V18).unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content: "a chunked, filtered, or resizable dataset",
            needs: "v1.10",
            writing: "v1.8",
        }
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[cfg(feature = "__libhdf5-1.10")]
#[rstest::rstest]
#[case::fixed_size(OverwrittenValues::Integer)]
#[case::variable_length(OverwrittenValues::VariableLengthString)]
fn an_overwrite_replaces_a_version_1_b_tree_within_the_bounds(#[case] values: OverwrittenValues) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("version_1_b_tree.h5");
    values.write_version_1_b_tree(&path);
    values.overwrite(&path, LibVer::V110).unwrap();
    assert_eq!(superblock::version(&path), 2);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("data").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    drop(file);
    values.assert_overwritten(&path);
}

#[cfg(feature = "__libhdf5-1.10")]
#[derive(Clone, Copy, Debug)]
enum OverwrittenValues {
    Integer,
    VariableLengthString,
}

#[cfg(feature = "__libhdf5-1.10")]
impl OverwrittenValues {
    const STRINGS: [&str; 3] = ["replacement", "", "mètre"];

    fn write_version_1_b_tree(self, path: &Path) {
        let file = libhdf5::File::with_options()
            .with_fapl(|properties| {
                properties.libver_bounds(LibraryVersion::V18, LibraryVersion::V18)
            })
            .create(path)
            .unwrap();
        match self {
            // libhdf5's `new_dataset::<i32>()` stores the host's native byte order, while
            // hdf5-pure's `with_i32_data` stages little-endian `Datatype::i32()` and the
            // staged overwrite requires the on-disk datatype to match it, so the fixture
            // declares its datatype explicitly little-endian.
            Self::Integer => file
                .new_dataset_builder()
                .empty_as(ByteOrder::LittleEndian.i32_datatype())
                .shape([100])
                .chunk([20])
                .deflate(6)
                .create("data")
                .unwrap()
                .write(&[0i32; 100])
                .unwrap(),
            Self::VariableLengthString => file
                .new_dataset::<VarLenUnicode>()
                .shape([3])
                .chunk([2])
                .create("data")
                .unwrap()
                .write(&["a", "b", "c"].map(|value| value.parse::<VarLenUnicode>().unwrap()))
                .unwrap(),
        }
        file.close().unwrap();
        let file = File::open(path).unwrap();
        let dataset = file.dataset("data").unwrap();
        assert_eq!(dataset.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));
        if matches!(self, Self::Integer) {
            assert_eq!(dataset.datatype().unwrap(), Datatype::i32());
        }
    }

    fn overwrite(self, path: &Path, high: LibVer) -> Result<(), Error> {
        let file = File::open_rw_with_options(
            path,
            FileAccessProperties::new().with_libver_bounds(LibVer::V18, high),
        )
        .unwrap();
        file.dataset("data")
            .unwrap()
            .write_staged(|dataset| {
                match self {
                    Self::Integer => dataset.with_data::<i32>(&Self::integers()),
                    Self::VariableLengthString => dataset.with_vlen_strings(&Self::STRINGS),
                };
            })
            .unwrap();
        file.commit()
    }

    fn assert_overwritten(self, path: &Path) {
        match self {
            Self::Integer => {
                assert_eq!(dataset::read_libhdf5::<i32>(path, "data"), Self::integers());
            }
            Self::VariableLengthString => {
                assert_eq!(dataset::read_libhdf5_strings(path, "data"), Self::STRINGS);
            }
        }
    }

    fn integers() -> Vec<i32> {
        (0..100)
            .map(|value| value * 1_000_003 - 50_000_000)
            .collect()
    }
}

#[rstest::rstest]
#[case::no_userblock(0)]
#[case::minimum_userblock(512)]
#[case::one_kibibyte(1024)]
#[case::two_kibibytes(2048)]
fn userblock_sizes_roundtrip_through_both_libraries(#[case] raw_size: u64) {
    let directory = tempfile::tempdir().unwrap();
    let pure_path = directory.path().join("pure.h5");
    let size = UserblockSize::try_from(raw_size).unwrap();
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    builder.with_userblock(size);
    if size != UserblockSize::NONE {
        builder.with_userblock_content(b"wrapper");
    }
    builder.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
    builder.write(&pure_path).unwrap();
    let c_file = libhdf5::File::open(&pure_path).unwrap();
    assert_eq!(c_file.userblock(), size.get());
    assert_eq!(
        c_file.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    c_file.close().unwrap();
    let pure_bytes = std::fs::read(&pure_path).unwrap();
    if size != UserblockSize::NONE {
        assert_eq!(&pure_bytes[..7], b"wrapper");
    }

    let c_path = directory.path().join("c.h5");
    let c_file = libhdf5::File::with_options()
        .with_fcpl(|properties| properties.userblock(size.get()))
        .create(&c_path)
        .unwrap();
    c_file
        .new_dataset_builder()
        .with_data(&[1i32, 2, 3])
        .create("data")
        .unwrap();
    c_file.close().unwrap();
    let file = File::open(&c_path).unwrap();
    assert_eq!(file.superblock().base_address().get(), size.get());
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}
