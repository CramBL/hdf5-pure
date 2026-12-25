use hdf5_pure_core::__private::OBJECT_HEADER_MESSAGE_MAX;
use hdf5_pure_core::{
    AttrValue, ComplexType, Datatype, DatatypeByteOrder, FileSpaceSettings, FloatingPointType,
    FormatError, MessageType,
};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeContext;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util::attribute::{UnpaddedAttribute, UnpaddedVersion};

use super::super::*;
use super::support;
use crate::attribute_policy::AttributeStorage;
use crate::object_path::ObjectPath;
use crate::object_path::ObjectPathBuf;
use crate::object_path::ObjectTarget;
use crate::source::PhysicalBytes;
use crate::type_builders;
use crate::type_builders::{DatasetBuilder, GroupBuilder};
use crate::{File, LibVer};

#[test]
fn inline_attribute_writer_preserves_checked_enumeration_members() {
    let mut writer = FileWriter::new();
    let datatype: Datatype = hdf5_pure_core::EnumTypeBuilder::u8_based()
        .u8_value("first", 1)
        .u8_value("last", 2)
        .build()
        .unwrap()
        .into();
    let mut message = type_builders::build_attr_message("label", &AttrValue::U8(2)).unwrap();
    message.datatype = datatype.clone();
    writer.set_root_attr_verbatim(message, None);

    let file = File::from_bytes(writer.finish().unwrap()).unwrap();
    let root = file.root();
    assert_eq!(
        root.attr_datatypes().unwrap(),
        [("label".into(), datatype)].into()
    );
    assert_eq!(
        root.attrs().unwrap(),
        [("label".into(), AttrValue::U8(2))].into()
    );
}

#[rstest]
#[case::unbounded(None)]
#[case::v18(Some(LibVer::V18))]
#[case::v114(Some(LibVer::V114))]
fn native_complex_attribute_creation_honors_explicit_content_ceilings(
    #[case] ceiling: Option<LibVer>,
    #[values(
        AttributeTarget::Dataset,
        AttributeTarget::Group,
        AttributeTarget::Root
    )]
    target: AttributeTarget,
    #[values(false, true)] dense: bool,
) {
    let mut writer = FileWriter::new();
    if let Some(ceiling) = ceiling {
        writer.with_libver_bounds(LibVer::Earliest, ceiling);
    }
    let component = FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian);
    let datatype = Datatype::Complex(ComplexType::new(component).unwrap());
    let mut message = type_builders::build_attr_message("complex", &AttrValue::I32(0)).unwrap();
    message.datatype = datatype.clone();
    message.raw_data = vec![0; 8];
    let mut group = writer.create_group("group");
    let mut owner = match target {
        AttributeTarget::Dataset => {
            AttributeOwner::Dataset(writer.create_dataset("data").with_data::<i32>(&[1]))
        }
        AttributeTarget::Group => AttributeOwner::Group(&mut group),
        AttributeTarget::Root => AttributeOwner::Root(&mut writer),
    };
    if dense {
        for index in 0..10 {
            owner.insert(&format!("filler{index}"), AttributeForm::Value, index);
        }
    }
    match owner {
        AttributeOwner::Dataset(owner) => {
            owner.set_attr_verbatim(message, None);
        }
        AttributeOwner::Group(owner) => owner.set_attr_verbatim(message, None),
        AttributeOwner::Root(owner) => owner.set_root_attr_verbatim(message, None),
    }
    writer.add_group(group.finish());
    if let Some(ceiling) = ceiling {
        let mut bytes = b"previous bytes".to_vec();
        let error = writer
            .finish_to_writer(&mut bytes)
            .unwrap_err()
            .into_format();
        assert_eq!(
            error,
            FormatError::LibverTooOldForContent {
                content: "a native complex datatype",
                needs: "v2.0",
                writing: ceiling.name(),
            }
        );
        assert_eq!(bytes, b"previous bytes");
    } else {
        let file = File::from_bytes(writer.finish().unwrap()).unwrap();
        let datatypes = match target {
            AttributeTarget::Dataset => file.dataset("data").unwrap().attr_datatypes().unwrap(),
            AttributeTarget::Group => file.group("group").unwrap().attr_datatypes().unwrap(),
            AttributeTarget::Root => file.root().attr_datatypes().unwrap(),
        };
        assert_eq!(datatypes.get("complex"), Some(&datatype));
        assert_eq!(datatypes.len(), if dense { 11 } else { 1 });
    }
}

#[rstest]
#[case::empty("", None)]
#[case::nul("prefix\0suffix", None)]
#[case::too_long(&"x".repeat(usize::from(u16::MAX)), Some(usize::from(u16::MAX) + 1))]
fn rejects_attribute_names_before_writer_output(
    #[case] name: &str,
    #[case] encoded_size: Option<usize>,
    #[values(
        AttributeForm::Committed,
        AttributeForm::CommittedVarLen,
        AttributeForm::CommittedVarLenVerbatim,
        AttributeForm::CommittedVerbatim,
        AttributeForm::Value,
        AttributeForm::VarLenValue,
        AttributeForm::VarLenVerbatim,
        AttributeForm::Verbatim
    )]
    form: AttributeForm,
    #[values(
        AttributeTarget::Dataset,
        AttributeTarget::Group,
        AttributeTarget::Root
    )]
    target: AttributeTarget,
    #[values(false, true)] dense: bool,
) {
    let mut writer = attribute_writer(false);
    let mut group = writer.create_group("group");
    {
        let mut owner = match target {
            AttributeTarget::Dataset => {
                AttributeOwner::Dataset(writer.create_dataset("data").with_data::<i32>(&[1]))
            }
            AttributeTarget::Group => AttributeOwner::Group(&mut group),
            AttributeTarget::Root => AttributeOwner::Root(&mut writer),
        };
        owner.insert("preserved", AttributeForm::Value, 1);
        if dense {
            for index in 0..10 {
                owner.insert(&format!("filler{index}"), AttributeForm::Value, index);
            }
        }
        owner.insert(name, form, 42);
    }
    writer.add_group(group.finish());
    let mut bytes = b"previous bytes".to_vec();
    let error = writer
        .finish_to_writer(&mut bytes)
        .unwrap_err()
        .into_format();
    let expected = match encoded_size {
        Some(size) => FormatError::AttributeFieldTooLong {
            name: name.into(),
            field: "name",
            size,
            limit: usize::from(u16::MAX),
        },
        None => FormatError::InvalidAttributeName { name: name.into() },
    };
    assert_eq!(error, expected);
    assert_eq!(bytes, b"previous bytes");
}

#[rstest]
#[case::ascii("scale")]
#[case::utf8("échelle")]
fn attribute_names_retain_encoding_across_staging_forms(
    #[case] name: &str,
    #[values(
        AttributeForm::Committed,
        AttributeForm::CommittedVarLen,
        AttributeForm::CommittedVarLenVerbatim,
        AttributeForm::CommittedVerbatim,
        AttributeForm::Value,
        AttributeForm::VarLenValue,
        AttributeForm::VarLenVerbatim,
        AttributeForm::Verbatim
    )]
    form: AttributeForm,
    #[values(false, true)] dense: bool,
    #[values(false, true)] paged: bool,
) {
    let mut writer = attribute_writer(paged);
    stage_encoded_name_attributes(AttributeOwner::Root(&mut writer), name, form, dense);
    stage_encoded_name_attributes(
        AttributeOwner::Dataset(writer.create_dataset("data").with_data::<i32>(&[1])),
        name,
        form,
        dense,
    );
    let mut group = writer.create_group("group");
    stage_encoded_name_attributes(AttributeOwner::Group(&mut group), name, form, dense);
    writer.add_group(group.finish());
    let bytes = writer.finish().unwrap();
    assert_eq!(test_util::fractal_heap::has_fractal_heap(&bytes), dense);
    let file = File::from_bytes(bytes.clone()).unwrap();
    for messages in [
        file.root().attr_messages().unwrap(),
        file.group("group").unwrap().attr_messages().unwrap(),
        file.dataset("data").unwrap().attr_messages().unwrap(),
    ] {
        assert_eq!(messages.len(), if dense { 11 } else { 1 });
        let message = messages
            .iter()
            .find(|message| message.name == name)
            .unwrap();
        let encoded = if dense {
            write::AttributeBody::v3(message, WIDTHS)
                .unwrap()
                .to_bytes()
                .unwrap()
        } else {
            write::AttributeBody::new(message, WIDTHS)
                .unwrap()
                .to_bytes()
                .unwrap()
        };
        assert_eq!(
            encoded[0],
            if dense || !name.is_ascii() {
                ATTRIBUTE_MESSAGE_VERSION_THREE
            } else {
                ATTRIBUTE_MESSAGE_VERSION_TWO
            }
        );
        if encoded[0] == ATTRIBUTE_MESSAGE_VERSION_THREE {
            assert_eq!(
                encoded[ATTRIBUTE_NAME_CHARACTER_SET_OFFSET],
                if name.is_ascii() {
                    ASCII_NAME_CHARACTER_SET
                } else {
                    UTF8_NAME_CHARACTER_SET
                }
            );
        }
        assert!(bytes.windows(encoded.len()).any(|window| window == encoded));
    }
    let expected = match form {
        AttributeForm::CommittedVarLen
        | AttributeForm::CommittedVarLenVerbatim
        | AttributeForm::VarLenValue
        | AttributeForm::VarLenVerbatim => AttrValue::VarLenString("value-42".into()),
        AttributeForm::Committed
        | AttributeForm::CommittedVerbatim
        | AttributeForm::Value
        | AttributeForm::Verbatim => AttrValue::I32(42),
    };
    for attributes in [
        file.root().attrs().unwrap(),
        file.group("group").unwrap().attrs().unwrap(),
        file.dataset("data").unwrap().attrs().unwrap(),
    ] {
        assert_eq!(attributes.get(name), Some(&expected));
        if dense {
            assert_eq!(attributes.get("filler0"), Some(&AttrValue::I32(0)));
            assert_eq!(attributes.get("filler9"), Some(&AttrValue::I32(9)));
        }
    }
}

#[rstest]
#[case::ascii_at_limit("xx", 0, false)]
#[case::utf8_at_limit("é", 1, false)]
#[case::utf8_above_limit("é", 0, true)]
fn attribute_name_encoding_counts_toward_compact_storage_limit(
    #[case] name: &str,
    #[case] trim: usize,
    #[case] dense: bool,
    #[values(false, true)] paged: bool,
) {
    use test_util::{dataspace, datatype};

    let dataspace = dataspace::VersionTwo::scalar().build();
    let probe = UnpaddedAttribute::inline(
        UnpaddedVersion::Two,
        "xx",
        &datatype::fixed_string(1),
        &dataspace,
        b"y",
    )
    .build();
    let payload = "y".repeat(OBJECT_HEADER_MESSAGE_MAX - (probe.len() - 1) - trim);
    let datatype = datatype::fixed_string(u32::try_from(payload.len()).unwrap());
    let version = if name.is_ascii() {
        UnpaddedVersion::Two
    } else {
        UnpaddedVersion::Three
    };
    let expected =
        UnpaddedAttribute::inline(version, name, &datatype, &dataspace, payload.as_bytes()).build();
    let value = AttrValue::AsciiString(payload);
    let message = type_builders::build_attr_message(name, &value).unwrap();
    assert_eq!(
        expected.len(),
        OBJECT_HEADER_MESSAGE_MAX + usize::from(!name.is_ascii()) - trim
    );
    assert_eq!(needs_dense_attrs(&[message]).unwrap(), dense);
    let mut writer = attribute_writer(paged);
    writer.set_root_attr(name, value.clone());
    let bytes = writer.finish().unwrap();
    let storage = if dense {
        AttributeStorage::Dense
    } else {
        AttributeStorage::Compact
    };
    let (superblock, root) = support::parse_file(&bytes);
    assert_eq!(
        support::root_attribute_body(&bytes, &superblock, root, storage, name),
        expected
    );
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.root().attrs().unwrap().get(name), Some(&value));
}

#[test]
fn repeated_root_attribute_has_one_serialized_message() {
    let mut writer = FileWriter::new();
    writer.set_root_attr("answer", AttrValue::I32(7));
    writer.set_root_attr("answer", AttrValue::I32(42));
    let file = File::from_bytes(writer.finish().unwrap()).unwrap();
    let messages = file.root().attr_messages().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].name, "answer");
    assert_eq!(messages[0].raw_data, 42_i32.to_le_bytes());
}

#[rstest]
fn repeated_attributes_replace_complete_specs(
    #[values(
        AttributeForm::Committed,
        AttributeForm::CommittedVarLen,
        AttributeForm::CommittedVarLenVerbatim,
        AttributeForm::CommittedVerbatim,
        AttributeForm::Value,
        AttributeForm::VarLenValue,
        AttributeForm::VarLenVerbatim,
        AttributeForm::Verbatim
    )]
    before: AttributeForm,
    #[values(
        AttributeForm::Committed,
        AttributeForm::CommittedVarLen,
        AttributeForm::CommittedVarLenVerbatim,
        AttributeForm::CommittedVerbatim,
        AttributeForm::Value,
        AttributeForm::VarLenValue,
        AttributeForm::VarLenVerbatim,
        AttributeForm::Verbatim
    )]
    after: AttributeForm,
    #[values(false, true)] dense: bool,
    #[values(false, true)] paged: bool,
) {
    let bytes = replacement_writer(Some(before), after, dense, paged)
        .finish()
        .unwrap();
    assert_eq!(test_util::fractal_heap::has_fractal_heap(&bytes), dense);
    assert_eq!(
        bytes,
        replacement_writer(None, after, dense, paged)
            .finish()
            .unwrap()
    );
    let file = File::from_bytes(bytes).unwrap();
    let expected = if dense { 13 } else { 3 };
    assert_eq!(
        [
            file.root().attr_messages().unwrap().len(),
            file.group("group").unwrap().attr_messages().unwrap().len(),
            file.dataset("data").unwrap().attr_messages().unwrap().len(),
        ],
        [expected; 3]
    );
}

#[test]
fn inline_attrs_below_threshold() {
    let mut fw = FileWriter::new();
    let ds = fw.create_dataset("data");
    ds.with_data::<f64>(&[1.0]);
    for i in 0..5 {
        ds.set_attr(&format!("a{i}"), AttrValue::F64(f64::from(i)));
    }
    let bytes = fw.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("data"),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    // Compact attributes have undefined heap and index addresses.
    let info = hdr
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::ATTRIBUTE_INFO)
        .map(|(_, body)| {
            body.decode::<AttributeInfoMessage>(sb.offset_size())
                .unwrap()
                .into_value()
        })
        .expect("a compact attribute set still carries an Attribute Info message");
    assert_eq!(info.fractal_heap_address(), None);
    assert_eq!(info.btree_name_index_address(), None);
    let attrs: Vec<_> = hdr
        .message_bodies()
        .filter(|(m, _)| m.msg_type == MessageType::ATTRIBUTE)
        .map(|(_, body)| {
            attribute::decode_attribute(body, AttributeContext::without_resolver(WIDTHS)).unwrap()
        })
        .collect();
    assert_eq!(attrs.len(), 5);
}

#[test]
fn compact_attr_at_the_message_size_limit_is_written() {
    let n = largest_fitting_i64_attr_elements();
    let attr =
        type_builders::build_attr_message("boundary", &AttrValue::I64Array(vec![7i64; n])).unwrap();
    // Pin the probe to the boundary so one more element exceeds the compact message limit.
    let size = write::AttributeBody::new(&attr, WIDTHS)
        .unwrap()
        .encoded_size();
    assert!(size <= OBJECT_HEADER_MESSAGE_MAX);
    assert!(
        size + 8 > OBJECT_HEADER_MESSAGE_MAX,
        "probe is not at the limit (got {size})"
    );

    let mut fw = FileWriter::new();
    fw.set_root_attr("boundary", AttrValue::I64Array(vec![7i64; n]));
    fw.create_dataset("d").with_data::<f64>(&[1.0]);
    let bytes = fw.finish().unwrap();

    let file = File::from_bytes(bytes).unwrap();
    let attrs = file.root().attrs().unwrap();
    assert_eq!(attrs.len(), 1);
}

// One attribute crosses the size limit without reaching the count threshold.
#[test]
fn an_attr_past_the_message_size_limit_moves_to_dense_storage() {
    let n = largest_fitting_i64_attr_elements() + 1;
    let attrs = vec![
        type_builders::build_attr_message("boundary", &AttrValue::I64Array(vec![0i64; n])).unwrap(),
    ];
    assert!(
        write::AttributeBody::new(&attrs[0], WIDTHS)
            .unwrap()
            .encoded_size()
            > OBJECT_HEADER_MESSAGE_MAX
    );
    assert!(
        needs_dense_attrs(&attrs).unwrap(),
        "one oversized attribute must select dense storage by itself"
    );

    let mut fw = FileWriter::new();
    fw.set_root_attr("boundary", AttrValue::I64Array(vec![7i64; n]));
    fw.create_dataset("d").with_data::<f64>(&[1.0]);
    let bytes = fw.finish().expect("written, not refused");

    let file = File::from_bytes(bytes).unwrap();
    let attrs = file.root().attrs().unwrap();
    assert_eq!(attrs.len(), 1);
    match attrs.get("boundary") {
        Some(AttrValue::I64Array(v)) => assert_eq!(v.len(), n),
        other => panic!("expected the attribute back, got {other:?}"),
    }
}

#[test]
fn an_attr_at_the_message_size_limit_stays_compact() {
    let n = largest_fitting_i64_attr_elements();
    let attrs = vec![
        type_builders::build_attr_message("boundary", &AttrValue::I64Array(vec![0i64; n])).unwrap(),
    ];
    assert!(!needs_dense_attrs(&attrs).unwrap());
}

fn stage_encoded_name_attributes(
    mut owner: AttributeOwner<'_>,
    name: &str,
    form: AttributeForm,
    dense: bool,
) {
    owner.insert(name, AttributeForm::Value, 7);
    if dense {
        for index in 0..10 {
            owner.insert(&format!("filler{index}"), AttributeForm::Value, index);
        }
    }
    owner.insert(name, form, 42);
}

fn replacement_writer(
    before: Option<AttributeForm>,
    after: AttributeForm,
    dense: bool,
    paged: bool,
) -> FileWriter {
    let mut writer = attribute_writer(paged);
    replacement_attrs(AttributeOwner::Root(&mut writer), before, after, dense);
    replacement_attrs(
        AttributeOwner::Dataset(writer.create_dataset("data").with_data::<i32>(&[1])),
        before,
        after,
        dense,
    );
    let mut group = writer.create_group("group");
    replacement_attrs(AttributeOwner::Group(&mut group), before, after, dense);
    writer.add_group(group.finish());
    writer
}

fn attribute_writer(paged: bool) -> FileWriter {
    let mut writer = FileWriter::new();
    if paged {
        writer.with_file_space_settings(FileSpaceSettings::page());
    }
    writer.commit_datatype("integer_type", Datatype::i32());
    writer.commit_datatype(
        "string_type",
        type_builders::build_attr_message("type", &AttrValue::VarLenString("type".into()))
            .unwrap()
            .datatype,
    );
    writer
}

fn replacement_attrs(
    mut owner: AttributeOwner<'_>,
    before: Option<AttributeForm>,
    after: AttributeForm,
    dense: bool,
) {
    owner.insert("first", AttributeForm::Value, 1);
    owner.insert(
        "replace",
        before.unwrap_or(after),
        if before.is_some() { 7 } else { 42 },
    );
    owner.insert("last", AttributeForm::Value, 3);
    if dense {
        for index in 0..10 {
            owner.insert(&format!("filler{index}"), AttributeForm::Value, index);
        }
    }
    if before.is_some() {
        owner.insert("replace", after, 42);
    }
}

/// Returns the largest compact `i64`-array length using the encoder's measured overhead.
fn largest_fitting_i64_attr_elements() -> usize {
    let one =
        type_builders::build_attr_message("boundary", &AttrValue::I64Array(vec![0i64; 1])).unwrap();
    let overhead = write::AttributeBody::new(&one, WIDTHS)
        .unwrap()
        .encoded_size()
        - 8;
    (OBJECT_HEADER_MESSAGE_MAX - overhead) / 8
}

#[derive(Clone, Copy)]
enum AttributeTarget {
    Dataset,
    Group,
    Root,
}

enum AttributeOwner<'a> {
    Dataset(&'a mut DatasetBuilder),
    Group(&'a mut GroupBuilder),
    Root(&'a mut FileWriter),
}

impl AttributeOwner<'_> {
    fn insert(&mut self, name: &str, form: AttributeForm, value: i32) {
        let value = match form {
            AttributeForm::CommittedVarLen
            | AttributeForm::CommittedVarLenVerbatim
            | AttributeForm::VarLenValue
            | AttributeForm::VarLenVerbatim => AttrValue::VarLenString(format!("value-{value}")),
            AttributeForm::Committed
            | AttributeForm::CommittedVerbatim
            | AttributeForm::Value
            | AttributeForm::Verbatim => AttrValue::I32(value),
        };
        match form {
            AttributeForm::Value | AttributeForm::VarLenValue => match self {
                Self::Dataset(owner) => {
                    owner.set_attr(name, value);
                }
                Self::Group(owner) => owner.set_attr(name, value),
                Self::Root(owner) => owner.set_root_attr(name, value),
            },
            AttributeForm::Committed | AttributeForm::CommittedVarLen => {
                let path = if matches!(form, AttributeForm::CommittedVarLen) {
                    "string_type"
                } else {
                    "integer_type"
                };
                match self {
                    Self::Dataset(owner) => {
                        owner.set_attr_committed(name, value, path);
                    }
                    Self::Group(owner) => owner.set_attr_committed(name, value, path),
                    Self::Root(owner) => owner.set_root_attr_committed(name, value, path),
                }
            }
            AttributeForm::CommittedVerbatim | AttributeForm::Verbatim => {
                let message = type_builders::build_attr_message(name, &value).unwrap();
                let path = matches!(form, AttributeForm::CommittedVerbatim)
                    .then(|| ObjectTarget::Path(ObjectPathBuf::parse("integer_type")));
                match self {
                    Self::Dataset(owner) => {
                        owner.set_attr_verbatim(message, path);
                    }
                    Self::Group(owner) => owner.set_attr_verbatim(message, path),
                    Self::Root(owner) => owner.set_root_attr_verbatim(message, path),
                }
            }
            AttributeForm::CommittedVarLenVerbatim | AttributeForm::VarLenVerbatim => {
                let message = type_builders::build_attr_message(name, &value).unwrap();
                let strings = hdf5_pure_core::__private::attr_var_len_strings(&value)
                    .unwrap()
                    .to_vec();
                let path = matches!(form, AttributeForm::CommittedVarLenVerbatim)
                    .then(|| ObjectTarget::Path(ObjectPathBuf::parse("string_type")));
                match self {
                    Self::Dataset(owner) => {
                        owner
                            .set_attr_var_len_verbatim(message, strings, path)
                            .unwrap();
                    }
                    Self::Group(owner) => owner
                        .set_attr_var_len_verbatim(message, strings, path)
                        .unwrap(),
                    Self::Root(owner) => owner
                        .set_root_attr_var_len_verbatim(message, strings, path)
                        .unwrap(),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum AttributeForm {
    Committed,
    CommittedVarLen,
    CommittedVarLenVerbatim,
    CommittedVerbatim,
    Value,
    VarLenValue,
    VarLenVerbatim,
    Verbatim,
}

// "The Attribute Message" in format specification, version 4.0, defines message
// versions 2 and 3 and the version 3 Name Character Set Encoding field.
const ATTRIBUTE_MESSAGE_VERSION_TWO: u8 = 2;
const ATTRIBUTE_MESSAGE_VERSION_THREE: u8 = 3;
const ATTRIBUTE_NAME_CHARACTER_SET_OFFSET: usize = 8;
const ASCII_NAME_CHARACTER_SET: u8 = 0;
const UTF8_NAME_CHARACTER_SET: u8 = 1;
