#![cfg(feature = "__libhdf5-1.10")]
//! libhdf5 reads the fixed-width string datasets this crate
//! writes (issue #355).
//!
//! A fixed-width string dataset is a datatype message declaring one width and a
//! run of element bytes padded to it, and a round trip through this crate alone
//! cannot tell a correct pair from a pair that is merely self-consistent: a
//! writer that padded to the wrong width and a reader that divided by the same
//! wrong width would agree with each other and with nothing else. libhdf5
//! divides by the width the *message* declares, so it is the side that can tell.
//!
//! It is also the authority on the datatype itself. `H5T_CSET_ASCII` and
//! `H5T_CSET_UTF8` are separate types on disk, and the C library will not hand a
//! dataset over as the charset it was not written as — measured here rather than
//! assumed — so a charset written wrong is not a cosmetic difference.
//!
//! Every call here goes through the safe `hdf5-metno` API, which serializes its
//! own C calls through an internal lock, so these tests need no extra guard.

use hdf5_pure::FileBuilder;
use libhdf5::types::{FixedAscii, FixedUnicode, TypeDescriptor};
use libhdf5::{Conversion, Datatype};
use rstest::rstest;

use test_util_hdf5::fixed_string;

/// The width the C library reports comes from the datatype message, so a writer
/// that padded to a different stride than it declared fails here even though
/// this crate would read its own file back correctly.
#[test]
fn the_c_library_reports_the_width_this_crate_declared() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strings.h5");

    let mut b = FileBuilder::new();
    fixed_string::matrix(&mut b);
    b.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    for (name, expected) in [
        ("derived_ascii", TypeDescriptor::FixedAscii(5)),
        ("sized_ascii", TypeDescriptor::FixedAscii(16)),
        ("derived_utf8", TypeDescriptor::FixedUnicode(5)),
    ] {
        assert_eq!(
            file.dataset(name)
                .unwrap()
                .dtype()
                .unwrap()
                .to_descriptor()
                .unwrap(),
            expected,
            "dataset {name} reached the file as the wrong string type"
        );
    }
}

/// The values, read by the C library at the width the C library found. The empty
/// element sits in the middle deliberately: it contributes no bytes of its own,
/// so a writer that emitted values rather than fixed-width slots would leave
/// every element after it shifted, and only an element that follows one can
/// catch that.
#[test]
fn the_c_library_reads_back_every_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strings.h5");

    let mut b = FileBuilder::new();
    fixed_string::matrix(&mut b);
    b.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();

    let derived: Vec<FixedAscii<5>> = file
        .dataset("derived_ascii")
        .unwrap()
        .read_1d::<FixedAscii<5>>()
        .unwrap()
        .to_vec();
    assert_eq!(
        derived.iter().map(FixedAscii::as_str).collect::<Vec<_>>(),
        fixed_string::MATRIX_VALUES
    );

    let sized: Vec<FixedAscii<16>> = file
        .dataset("sized_ascii")
        .unwrap()
        .read_1d::<FixedAscii<16>>()
        .unwrap()
        .to_vec();
    assert_eq!(
        sized.iter().map(FixedAscii::as_str).collect::<Vec<_>>(),
        fixed_string::MATRIX_VALUES
    );

    let utf8: Vec<FixedUnicode<5>> = file
        .dataset("derived_utf8")
        .unwrap()
        .read_1d::<FixedUnicode<5>>()
        .unwrap()
        .to_vec();
    assert_eq!(
        utf8.iter().map(FixedUnicode::as_str).collect::<Vec<_>>(),
        fixed_string::MATRIX_VALUES
    );
}

/// libhdf5 reports an identity conversion within each charset and no conversion between them.
#[rstest]
#[case::ascii(
    "ascii",
    TypeDescriptor::FixedAscii(5),
    TypeDescriptor::FixedUnicode(5)
)]
#[case::utf8("utf8", TypeDescriptor::FixedUnicode(5), TypeDescriptor::FixedAscii(5))]
fn the_c_library_holds_each_charset_to_its_own_reader(
    #[case] dataset_name: &str,
    #[case] source: TypeDescriptor,
    #[case] destination: TypeDescriptor,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("charsets.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("ascii")
        .with_ascii_strings(&["north"])
        .unwrap();
    b.create_dataset("utf8").with_strings(&["north"]).unwrap();
    b.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset(dataset_name).unwrap();
    let datatype = dataset.dtype().unwrap();
    assert_eq!(datatype.to_descriptor().unwrap(), source);
    assert_eq!(
        datatype.conv_path(Datatype::from_descriptor(&source).unwrap()),
        Some(Conversion::NoOp)
    );
    let destination = Datatype::from_descriptor(&destination).unwrap();
    assert_eq!(datatype.conv_path(&destination), None);
    assert_eq!(dataset.shape(), [1]);
    match source {
        TypeDescriptor::FixedAscii(5) => assert_eq!(
            dataset
                .read_raw::<FixedAscii<5>>()
                .unwrap()
                .iter()
                .map(FixedAscii::as_str)
                .collect::<Vec<_>>(),
            ["north"]
        ),
        TypeDescriptor::FixedUnicode(5) => assert_eq!(
            dataset
                .read_raw::<FixedUnicode<5>>()
                .unwrap()
                .iter()
                .map(FixedUnicode::as_str)
                .collect::<Vec<_>>(),
            ["north"]
        ),
        other => panic!("unexpected source datatype {other:?}"),
    }
}

/// A multi-byte value is stored as bytes and read back as characters. The width
/// is 6 for a five-character value, which is the whole reason the UTF-8 entry
/// point measures what it does.
#[test]
fn the_c_library_reads_a_multi_byte_value_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("units.h5");

    let mut b = FileBuilder::new();
    fixed_string::utf8_units(&mut b);
    b.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let ds = file.dataset("units").unwrap();
    assert_eq!(
        ds.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::FixedUnicode(6)
    );
    let read: Vec<FixedUnicode<6>> = ds.read_1d::<FixedUnicode<6>>().unwrap().to_vec();
    assert_eq!(
        read.iter().map(FixedUnicode::as_str).collect::<Vec<_>>(),
        fixed_string::UTF8_VALUES
    );
}

/// A dataset whose values are all empty declares one byte rather than zero.
/// libhdf5 refuses a zero-width string datatype outright, so this is the case
/// where "readable at all" is the assertion.
#[test]
fn the_c_library_opens_an_all_empty_fixed_string_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blank.h5");

    let mut b = FileBuilder::new();
    fixed_string::empty_ascii(&mut b);
    b.write(&path).unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    let ds = file.dataset("blank").unwrap();
    assert_eq!(
        ds.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::FixedAscii(1)
    );
    let read: Vec<FixedAscii<1>> = ds.read_1d::<FixedAscii<1>>().unwrap().to_vec();
    assert_eq!(
        read.iter().map(FixedAscii::as_str).collect::<Vec<_>>(),
        ["", "", ""]
    );
}

/// libhdf5 must be able to *extend* one too, since a declared width exists
/// so that later values fit: it appends through its own writer and this crate
/// reads every element back, so the two agree on the stride after a resize as
/// well as before one.
#[test]
fn the_c_library_extends_a_declared_width_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stations.h5");

    let mut b = FileBuilder::new();
    fixed_string::extensible_ascii(&mut b);
    b.write(&path).unwrap();

    {
        let file = libhdf5::File::open_rw(&path).unwrap();
        let ds = file.dataset("station").unwrap();
        ds.resize([4]).unwrap();
        ds.write_slice(
            &[
                FixedAscii::<16>::from_ascii("north-northeast").unwrap(),
                FixedAscii::<16>::from_ascii("e").unwrap(),
            ],
            2..4,
        )
        .unwrap();
    }

    let file = hdf5_pure::File::open(&path).unwrap();
    let ds = file.dataset("station").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![4]);
    assert_eq!(
        ds.read_string().unwrap(),
        ["north", "s", "north-northeast", "e"]
    );
}
