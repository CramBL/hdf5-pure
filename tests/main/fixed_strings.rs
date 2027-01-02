//! Pure-Rust tests for the fixed-width string writers: the dataset entry points
//! (`DatasetBuilder::with_ascii_strings` and its three siblings, issue #355) and
//! the attribute values that declare a width (`AttrValue::ascii_string_sized`
//! and its three siblings, issue #359).
//!
//! The unit tests beside the builder assert what it stages; these assert what a
//! reader gets back out of a file, which is the other half of the same claim —
//! a datatype message and a run of element bytes that agree on a width are only
//! correct if `read_string` recovers the values from them.
//!
//! C-library interop lives in `testing/crosscheck/tests/main/fixed_string.rs` for the datasets and
//! in `testing/crosscheck/tests/main/attr_width.rs` for the attributes.

use core::num::NonZeroU32;

use hdf5_pure::{
    AttrValue, CharacterSet, DatasetBuilder, Datatype, Error, File, FileBuilder, FormatError,
    StringPadding, StringType, VlenStringReadOptions,
};

use test_util_hdf5::fixed_string;
use test_util_hdf5::session;

/// Every fixed-width string entry point, through a file and back.
#[test]
fn fixed_width_strings_round_trip_through_a_file() {
    let mut b = FileBuilder::new();
    fixed_string::matrix(&mut b);
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    for (name, width, charset) in [
        ("derived_ascii", 5, CharacterSet::Ascii),
        ("sized_ascii", 16, CharacterSet::Ascii),
        ("derived_utf8", 5, CharacterSet::Utf8),
        ("sized_utf8", 16, CharacterSet::Utf8),
    ] {
        let ds = file.dataset(name).unwrap();
        assert_eq!(
            ds.datatype().unwrap(),
            Datatype::String(StringType::new(
                NonZeroU32::new(width).unwrap(),
                StringPadding::NullPad,
                charset,
            )),
            "{name}"
        );
        assert_eq!(ds.shape().unwrap(), vec![4], "{name}");
        assert_eq!(
            ds.read_string().unwrap(),
            fixed_string::MATRIX_VALUES,
            "{name}"
        );
        // The windowed reader decodes straight from the raw window, a separate
        // path from the whole-dataset one.
        assert_eq!(ds.read_string_rows(1..3).unwrap(), ["s", ""], "{name}");
    }
}

/// The width counts bytes, and a value whose characters are wider than a byte
/// still reads back whole. Written through the UTF-8 entry point because the
/// charset bit is what tells a reader the bytes are not one character each.
#[test]
fn a_utf8_value_is_measured_in_bytes_and_read_back_whole() {
    let mut b = FileBuilder::new();
    fixed_string::utf8_units(&mut b);
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    let ds = file.dataset("units").unwrap();
    // "mètre" is 6 bytes over 5 characters, and it sets the width.
    assert_eq!(
        ds.datatype().unwrap(),
        Datatype::String(StringType::new(
            const { NonZeroU32::new(6).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Utf8,
        ))
    );
    assert_eq!(ds.read_string().unwrap(), fixed_string::UTF8_VALUES);
}

/// The reason [`DatasetBuilder::with_ascii_strings_sized`] exists: a dataset can
/// be extended, and a width derived from the values in hand leaves a later,
/// longer value with nowhere to go. Declaring 16 up front makes the append fit.
///
/// The append itself pads by hand through `append_raw`, which is what a caller
/// does today — the typed append counterpart is not written yet.
#[test]
fn a_declared_width_leaves_room_for_a_later_longer_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stations.h5");

    let mut b = FileBuilder::new();
    fixed_string::extensible_ascii(&mut b);
    b.write(&path).unwrap();

    // Longer than the derived width of 5 would have been, and it fits.
    let appended = fixed_string::EXTENDED_VALUES;
    {
        let session = session::open_rw(&path).unwrap();
        let mut raw = Vec::new();
        for value in appended {
            let mut element = value.as_bytes().to_vec();
            element.resize(16, 0);
            raw.extend_from_slice(&element);
        }
        session
            .dataset("station")
            .unwrap()
            .append_staged(|a| {
                a.append_raw(&raw);
            })
            .unwrap();
        session.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    let ds = file.dataset("station").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![4]);
    assert_eq!(
        ds.read_string().unwrap(),
        ["north", "s", "north-northeast", "e"]
    );
}

#[test]
fn rejected_ascii_width_defers_error_until_a_valid_width_replaces_it() {
    let mut b = FileBuilder::new();
    b.create_dataset("station")
        .with_ascii_strings_sized(&["north"], 2);
    let Error::Format(error) = b.finish().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        error,
        FormatError::FixedStringTooLong {
            index: 0,
            len: 5,
            width: 2,
        }
    );

    let mut b = FileBuilder::new();
    b.create_dataset("station")
        .with_ascii_strings_sized(&["north"], 0);
    let Error::Format(error) = b.finish().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(error, FormatError::ZeroFixedStringWidth);

    let mut b = FileBuilder::new();
    b.create_dataset("station")
        .with_ascii_strings_sized(&["north"], 2)
        .with_ascii_strings_sized(&["north"], 0)
        .with_ascii_strings_sized(&["north"], 8);

    let file = File::from_bytes(b.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("station").unwrap().read_string().unwrap(),
        ["north"]
    );
}

#[rstest::rstest]
#[case::ascii_too_long(
    |ds: &mut DatasetBuilder| {
        ds.with_ascii_strings_sized(&["ab", "north"], 4);
    },
    FormatError::FixedStringTooLong { index: 1, len: 5, width: 4 },
)]
#[case::utf8_too_long(
    |ds: &mut DatasetBuilder| {
        ds.with_strings_sized(&["ab", "mètre"], 5);
    },
    FormatError::FixedStringTooLong { index: 1, len: 6, width: 5 },
)]
#[case::ascii_zero_width(
    |ds: &mut DatasetBuilder| {
        ds.with_ascii_strings_sized(&[""], 0);
    },
    FormatError::ZeroFixedStringWidth,
)]
#[case::utf8_zero_width(
    |ds: &mut DatasetBuilder| {
        ds.with_strings_sized(&[""], 0);
    },
    FormatError::ZeroFixedStringWidth,
)]
fn deferred_fixed_string_errors_surface_across_write_and_edit_paths(
    #[case] stage: fn(&mut DatasetBuilder),
    #[case] expected: FormatError,
) {
    let dir = tempfile::tempdir().unwrap();
    let write_path = dir.path().join("write_err.h5");
    let edit_path = dir.path().join("edit_err.h5");

    let mut fb = FileBuilder::new();
    stage(fb.create_dataset("station"));
    let Error::Format(actual) = fb.finish().unwrap_err() else {
        panic!("expected a format error from finish");
    };
    assert_eq!(actual, expected);

    let mut fb = FileBuilder::new();
    stage(fb.create_dataset("station"));
    let Error::Format(actual) = fb.write(&write_path).unwrap_err() else {
        panic!("expected a format error from write");
    };
    assert_eq!(actual, expected);
    assert!(!write_path.exists());

    let mut seed = FileBuilder::new();
    seed.create_dataset("existing").with_strings(&["ok"]);
    seed.write(&edit_path).unwrap();

    let file = session::open_rw(&edit_path).unwrap();
    let root = file.root();
    let Error::Format(actual) = root.create_dataset("new_station", stage).unwrap_err() else {
        panic!("expected a format error from Group::create_dataset");
    };
    assert_eq!(actual, expected);
    drop(root);

    let mut existing = file.dataset("existing").unwrap();
    let Error::Format(actual) = existing.write_staged(stage).unwrap_err() else {
        panic!("expected a format error from Dataset::write_staged");
    };
    assert_eq!(actual, expected);
    drop(existing);
    file.close().unwrap();
}

#[test]
fn fixed_string_deferred_error_is_replaced_by_element_data_and_preserved_across_declaration_conflict()
 {
    let mut fb = FileBuilder::new();
    fb.create_dataset("utf8")
        .with_strings_sized(&["mètre"], 5)
        .with_strings_sized(&["mètre"], 6);
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("utf8").unwrap().read_string().unwrap(),
        ["mètre"]
    );

    let mut fb = FileBuilder::new();
    fb.create_dataset("conflict")
        .with_strings_sized(&["mètre"], 5)
        .with_unallocated_storage(Datatype::u8(), &[1])
        .with_strings_sized(&["mètre"], 6);
    let Error::Format(actual) = fb.finish().unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        actual,
        FormatError::FixedStringTooLong {
            index: 0,
            len: 6,
            width: 5,
        }
    );
}

/// A fixed-width dataset is not a variable-length one, and the reader that
/// bounds variable-length allocation says so rather than decoding the padding
/// as heap references.
#[test]
fn a_fixed_width_dataset_is_refused_by_the_vlen_reader() {
    let mut b = FileBuilder::new();
    b.create_dataset("station").with_ascii_strings(&["north"]);
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    let ds = file.dataset("station").unwrap();
    assert!(
        matches!(
            ds.read_vlen_strings(VlenStringReadOptions::default()),
            Err(Error::Format(FormatError::TypeMismatch {
                expected: "variable-length string",
                ..
            }))
        ),
        "expected a type mismatch naming the type it wanted"
    );
    // The charset-agnostic reader still works on it, which is the point of
    // `read_string` dispatching on the datatype.
    assert_eq!(ds.read_string().unwrap(), ["north"]);
}

/// Every value empty is the case a zero-width datatype would be the natural
/// answer to, and the one the C library cannot read. One padding byte per
/// element is what goes out instead, and it reads back as the empty string.
#[test]
fn all_empty_values_take_a_one_byte_datatype() {
    let mut b = FileBuilder::new();
    fixed_string::empty_ascii(&mut b);
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    let ds = file.dataset("blank").unwrap();
    assert_eq!(
        ds.datatype().unwrap(),
        Datatype::String(StringType::new(
            const { NonZeroU32::new(1).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        ))
    );
    assert_eq!(ds.read_string().unwrap(), ["", "", ""]);
}

// ---- Attribute widths a caller declares (issue #359) ----

/// The `STRSIZE` an attribute declares, read back off the file.
fn attr_width(file: &File, dataset: &str, attr: &str) -> u32 {
    let types =
        test_util_hdf5::attr::attr_datatypes_map(file.dataset(dataset).unwrap().attrs().unwrap());
    match types.get(attr) {
        Some(Datatype::String(string)) => string.size().get(),
        other => panic!("expected a string attribute datatype, got {other:?}"),
    }
}

/// A declared attribute width survives a whole file round trip: the value comes
/// back whole, without the padding, and the slot comes back the size it was
/// asked for.
#[test]
fn a_declared_attribute_width_round_trips_through_a_file() {
    let mut b = FileBuilder::new();
    b.create_dataset("reading")
        .with_data::<i32>(&[1])
        .set_attr("units", AttrValue::ascii_string_sized("ok", 64).unwrap())
        .set_attr(
            "labels",
            AttrValue::string_array_sized(vec!["north".into(), "s".into()], 16).unwrap(),
        );
    let file = File::from_bytes(b.finish().unwrap()).unwrap();

    assert_eq!(attr_width(&file, "reading", "units"), 64);
    assert_eq!(attr_width(&file, "reading", "labels"), 16);

    let attrs = test_util_hdf5::attr::attrs_map(file.dataset("reading").unwrap().attrs().unwrap());
    assert_eq!(attrs["units"].as_str(), Some("ok"));
    assert_eq!(attrs["labels"].as_strings().unwrap(), ["north", "s"]);
}

/// The issue's own case: a slot rewritten from a shorter value keeps its width
/// when the width is declared, and shrinks to the content when it is not.
///
/// Both halves are needed. The declared one alone would pass on a writer that
/// had stopped resizing anything at all, and the plain one is what says the
/// contrast is real rather than an artefact of how this test writes.
#[test]
fn a_declared_slot_keeps_its_width_when_it_is_rewritten() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slots.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&[1])
        .set_attr("sized", AttrValue::ascii_string_sized("hello", 64).unwrap())
        .set_attr("plain", AttrValue::AsciiString("hello".into()));
    b.write(&path).unwrap();

    {
        let file = File::open(&path).unwrap();
        assert_eq!(attr_width(&file, "d", "sized"), 64);
        assert_eq!(attr_width(&file, "d", "plain"), 5);
    }

    {
        let session = session::open_rw(&path).unwrap();
        let mut dataset = session.dataset("d").unwrap();
        dataset
            .set_attr("sized", AttrValue::ascii_string_sized("x", 64).unwrap())
            .unwrap();
        dataset
            .set_attr("plain", AttrValue::AsciiString("x".into()))
            .unwrap();
        session.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    assert_eq!(
        attr_width(&file, "d", "sized"),
        64,
        "a declared width must survive being rewritten from a shorter value"
    );
    assert_eq!(
        attr_width(&file, "d", "plain"),
        1,
        "a derived width follows the content, which is what a declared one is for"
    );

    let attrs = test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap());
    assert_eq!(attrs["sized"].as_str(), Some("x"));
    assert_eq!(attrs["plain"].as_str(), Some("x"));
}

/// A slot read out of a file can be written back without knowing how wide it
/// was: the value carries the width, so a read-modify-write preserves it.
#[test]
fn a_slot_read_back_can_be_rewritten_without_measuring_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1]).set_attr(
        "units",
        AttrValue::ascii_string_sized("metres", 32).unwrap(),
    );
    b.write(&path).unwrap();

    // Read the value, keep only its width, and write a different string into it.
    let rewritten = {
        let file = File::open(&path).unwrap();
        let attrs = test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap());
        let AttrValue::AsciiStringSized { width, .. } = &attrs["units"] else {
            panic!("expected a sized ASCII string, got {:?}", attrs["units"]);
        };
        AttrValue::ascii_string_sized("feet", width.get()).unwrap()
    };

    {
        let session = session::open_rw(&path).unwrap();
        session
            .dataset("d")
            .unwrap()
            .set_attr("units", rewritten)
            .unwrap();
        session.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    assert_eq!(attr_width(&file, "d", "units"), 32);
    let attrs = test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap());
    assert_eq!(attrs["units"].as_str(), Some("feet"));
}

#[test]
fn a_group_attribute_keeps_a_declared_width_through_an_edit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group_slot.h5");

    let mut b = FileBuilder::new();
    let g = b.create_group("run");
    g.create_dataset("d").with_data::<i32>(&[1]);
    b.write(&path).unwrap();

    {
        let session = session::open_rw(&path).unwrap();
        session
            .group("run")
            .unwrap()
            .set_attr("units", AttrValue::ascii_string_sized("ok", 48).unwrap())
            .unwrap();
        session.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    let group = file.group("run").unwrap();
    assert!(
        matches!(
            test_util_hdf5::attr::attr_datatypes_map(group.attrs().unwrap()).get("units"),
            Some(Datatype::String(string)) if string.size().get() == 48
        ),
        "a group attribute must keep its declared width, got {:?}",
        test_util_hdf5::attr::attr_datatypes_map(group.attrs().unwrap()).get("units")
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(group.attrs().unwrap())["units"].as_str(),
        Some("ok")
    );
}
