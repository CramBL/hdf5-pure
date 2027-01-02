#![cfg(feature = "__libhdf5-1.10")]

use alloc::collections::BTreeMap;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure_core::Dataspace;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::write;
use hdf5_pure_format::{LengthWidth, OffsetWidth};
use libhdf5::Location;
use libhdf5::plist::attribute_create::CharEncoding;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;
use test_util_hdf5::native::file;
use test_util_hdf5::session;

#[rstest]
#[case::latin_utf8("échelle")]
#[case::cjk_utf8("温度")]
#[case::literal_dot(".")]
#[case::root_separator("/")]
#[case::path_separator("a/b")]
#[case::path_punctuation("./a//b/")]
#[case::parent_path("../name")]
#[case::whitespace(" space:[]\n")]
#[case::maximum_length(&"x".repeat(usize::from(u16::MAX) - 1))]
fn attribute_name_punctuation_whitespace_and_maximum_length_round_trip(
    #[case] name: &str,
    #[values(false, true)] dense: bool,
    #[values(false, true)] c_writer: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("names.h5");
    let encoding = if name.is_ascii() {
        CharEncoding::Ascii
    } else {
        CharEncoding::Utf8
    };
    if c_writer {
        let file = file::libhdf5_create_v18(&path);
        let group = file.create_group("group").unwrap();
        let dataset = file.new_dataset::<i32>().shape([1]).create("data").unwrap();
        let owners: [&Location; 3] = [&file, &group, &dataset];
        for owner in owners {
            owner
                .new_attr::<i32>()
                .char_encoding(encoding)
                .create(name)
                .unwrap()
                .write_scalar(&7)
                .unwrap();
            if dense {
                for index in 0..10 {
                    owner
                        .new_attr::<i32>()
                        .create(format!("filler{index}").as_str())
                        .unwrap()
                        .write_scalar(&index)
                        .unwrap();
                }
            }
            owner.attr(name).unwrap().write_scalar(&42).unwrap();
        }
    } else {
        write_pure(&path, name, dense);
    }
    let mut names = vec![name.to_owned()];
    if dense {
        names.extend((0..10).map(|index| format!("filler{index}")));
    }
    names.sort();
    {
        let c = libhdf5::File::open(&path).unwrap();
        let group = c.group("group").unwrap();
        let dataset = c.dataset("data").unwrap();
        let owners: [&Location; 3] = [&c, &group, &dataset];
        for owner in owners {
            let mut actual = owner.attr_names().unwrap();
            actual.sort();
            assert_eq!(actual, names);
            assert_eq!(owner.loc_info().unwrap().num_attrs, names.len());
            let attribute = owner.attr(name).unwrap();
            assert_eq!(attribute.read_scalar::<i32>().unwrap(), 42);
            assert_eq!(attribute.acpl().unwrap().char_encoding(), encoding);
        }
    }
    let file = File::open(&path).unwrap();
    let expected: BTreeMap<_, _> = names
        .iter()
        .map(|attr_name| {
            let value = if attr_name == name {
                42
            } else {
                attr_name
                    .strip_prefix("filler")
                    .unwrap()
                    .parse::<i32>()
                    .unwrap()
            };
            (attr_name.clone(), AttrValue::I32(value))
        })
        .collect();
    assert_eq!(
        [
            test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(file.group("group").unwrap().attrs().unwrap()),
            test_util_hdf5::attr::attrs_map(file.dataset("data").unwrap().attrs().unwrap())
        ],
        [expected.clone(), expected.clone(), expected]
    );
}

#[rstest]
#[case::inline_ascii("scale", AttrValue::I32(42), false)]
#[case::inline_utf8("échelle", AttrValue::I32(42), false)]
#[case::committed_ascii("scale", AttrValue::I32(42), true)]
#[case::committed_utf8("échelle", AttrValue::I32(42), true)]
#[case::variable_length_ascii("scale", AttrValue::VarLenString("value-42".into()), false)]
#[case::variable_length_utf8("échelle", AttrValue::VarLenString("value-42".into()), false)]
fn staged_attribute_names_declare_encoding_independently_of_value_type(
    #[case] name: &str,
    #[case] value: AttrValue,
    #[case] committed: bool,
    #[values(false, true)] dense: bool,
    #[values(false, true)] write: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("encoding.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("integer_type", Datatype::i32());
    stage_encoded_attributes(
        |name, value, committed| {
            if committed {
                builder.set_attr_committed(name, value, "integer_type");
            } else {
                builder.set_attr(name, value);
            }
        },
        name,
        &value,
        committed,
        dense,
    );
    let dataset = builder.create_dataset("data").with_data::<i32>(&[1]);
    stage_encoded_attributes(
        |name, value, committed| {
            if committed {
                dataset.set_attr_committed(name, value, "integer_type");
            } else {
                dataset.set_attr(name, value);
            }
        },
        name,
        &value,
        committed,
        dense,
    );
    let group = builder.create_group("group");
    stage_encoded_attributes(
        |name, value, committed| {
            if committed {
                group.set_attr_committed(name, value, "integer_type");
            } else {
                group.set_attr(name, value);
            }
        },
        name,
        &value,
        committed,
        dense,
    );
    if write {
        builder.write(&path).unwrap();
    } else {
        std::fs::write(&path, builder.finish().unwrap()).unwrap();
    }
    {
        let file = libhdf5::File::open(&path).unwrap();
        let group = file.group("group").unwrap();
        let dataset = file.dataset("data").unwrap();
        let owners: [&Location; 3] = [&file, &group, &dataset];
        let mut expected = vec![name.to_owned()];
        if dense {
            expected.extend((0..10).map(|index| format!("filler{index}")));
        }
        expected.sort();
        for owner in owners {
            let mut names = owner.attr_names().unwrap();
            names.sort();
            assert_eq!(names, expected);
            assert_eq!(owner.loc_info().unwrap().num_attrs, expected.len());
            let attribute = owner.attr(name).unwrap();
            assert_eq!(
                attribute.acpl().unwrap().char_encoding(),
                if name.is_ascii() {
                    CharEncoding::Ascii
                } else {
                    CharEncoding::Utf8
                }
            );
            if let AttrValue::I32(value) = &value {
                assert_eq!(attribute.read_scalar::<i32>().unwrap(), *value);
                assert_eq!(attribute.dtype().unwrap().is_committed(), committed);
            } else {
                let AttrValue::VarLenString(value) = &value else {
                    panic!("unexpected attribute value {value:?}");
                };
                assert_eq!(
                    attribute.read_scalar::<VarLenUnicode>().unwrap().as_str(),
                    value
                );
            }
            if dense {
                assert_eq!(
                    owner.attr("filler0").unwrap().read_scalar::<i32>().unwrap(),
                    0
                );
                assert_eq!(
                    owner.attr("filler9").unwrap().read_scalar::<i32>().unwrap(),
                    9
                );
            }
        }
    }
    let file = File::open(&path).unwrap();
    for attributes in [
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap()),
        test_util_hdf5::attr::attrs_map(file.group("group").unwrap().attrs().unwrap()),
        test_util_hdf5::attr::attrs_map(file.dataset("data").unwrap().attrs().unwrap()),
    ] {
        assert_eq!(attributes.get(name), Some(&value));
    }
}

#[rstest]
#[case::ascii_compact("xx", 0, false)]
#[case::utf8_compact("é", 1, false)]
#[case::utf8_dense("é", 0, true)]
fn c_reads_attributes_at_the_utf8_compact_storage_boundary(
    #[case] name: &str,
    #[case] trim: usize,
    #[case] dense: bool,
) {
    let probe = AttributeMessage {
        name: "xx".into(),
        datatype: Datatype::i8(),
        dataspace: Dataspace::simple(vec![1], None).unwrap(),
        raw_data: vec![7],
        datatype_location: DatatypeLocation::Inline,
    };
    let overhead = write::AttributeBody::new(
        &probe,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    )
    .unwrap()
    .encoded_size()
        - 1;
    let values = vec![7; usize::from(u16::MAX) - overhead - trim];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("boundary.h5");
    let mut builder = FileBuilder::new();
    builder.set_attr(name, AttrValue::I8Array(values.clone()));
    builder.write(&path).unwrap();
    assert_eq!(
        test_util::fractal_heap::has_fractal_heap(&std::fs::read(&path).unwrap()),
        dense
    );
    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(file.attr_names().unwrap(), [name]);
    assert_eq!(file.loc_info().unwrap().num_attrs, 1);
    let attribute = file.attr(name).unwrap();
    assert_eq!(attribute.read_raw::<i8>().unwrap(), values);
    assert_eq!(
        attribute.acpl().unwrap().char_encoding(),
        if name.is_ascii() {
            CharEncoding::Ascii
        } else {
            CharEncoding::Utf8
        }
    );
}

#[rstest]
#[case::ascii_integer("scale", AttrValue::I32(99))]
#[case::utf8_integer("échelle", AttrValue::I32(99))]
#[case::ascii_vlen_string("scale", AttrValue::VarLenString("new".into()))]
#[case::utf8_vlen_string("échelle", AttrValue::VarLenString("new".into()))]
fn c_reads_attribute_name_encoding_after_compact_edits(
    #[case] name: &str,
    #[case] value: AttrValue,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edited.h5");
    write_pure(&path, name, false);
    {
        let file = session::open_rw(&path).unwrap();
        file.root().set_attr(name, value.clone()).unwrap();
        file.group("group")
            .unwrap()
            .set_attr(name, value.clone())
            .unwrap();
        file.dataset("data")
            .unwrap()
            .set_attr(name, value.clone())
            .unwrap();
        file.commit().unwrap();
    }
    let file = libhdf5::File::open(&path).unwrap();
    let group = file.group("group").unwrap();
    let dataset = file.dataset("data").unwrap();
    let owners: [&Location; 3] = [&file, &group, &dataset];
    for owner in owners {
        assert_eq!(owner.attr_names().unwrap(), [name]);
        assert_eq!(owner.loc_info().unwrap().num_attrs, 1);
        let attribute = owner.attr(name).unwrap();
        assert_eq!(
            attribute.acpl().unwrap().char_encoding(),
            if name.is_ascii() {
                CharEncoding::Ascii
            } else {
                CharEncoding::Utf8
            }
        );
        if let AttrValue::I32(value) = &value {
            assert_eq!(attribute.read_scalar::<i32>().unwrap(), *value);
        } else {
            let AttrValue::VarLenString(value) = &value else {
                panic!("unexpected attribute value {value:?}");
            };
            assert_eq!(
                attribute.read_scalar::<VarLenUnicode>().unwrap().as_str(),
                value
            );
        }
    }
}

fn stage_encoded_attributes(
    mut set: impl FnMut(&str, AttrValue, bool),
    name: &str,
    value: &AttrValue,
    committed: bool,
    dense: bool,
) {
    set(name, AttrValue::I32(7), false);
    if dense {
        for index in 0..10 {
            set(&format!("filler{index}"), AttrValue::I32(index), false);
        }
    }
    set(name, value.clone(), committed);
}

fn write_pure(path: &Path, name: &str, dense: bool) {
    let mut builder = FileBuilder::new();
    stage_attributes(
        |name, value| {
            builder.set_attr(name, value);
        },
        name,
        dense,
    );
    let dataset = builder.create_dataset("data").with_data::<i32>(&[1]);
    stage_attributes(
        |name, value| {
            dataset.set_attr(name, value);
        },
        name,
        dense,
    );
    let group = builder.create_group("group");
    stage_attributes(
        |name, value| {
            group.set_attr(name, value);
        },
        name,
        dense,
    );
    builder.write(path).unwrap();
}

fn stage_attributes(mut set: impl FnMut(&str, AttrValue), name: &str, dense: bool) {
    set(name, AttrValue::I32(7));
    if dense {
        for index in 0..10 {
            set(&format!("filler{index}"), AttrValue::I32(index));
        }
    }
    set(name, AttrValue::I32(42));
}
