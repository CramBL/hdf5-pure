use alloc::collections::BTreeMap;
use core::error::Error as _;
use core::num::NonZeroU32;
use std::io::Cursor;

use hdf5_pure::{
    ArrayType, AttrValue, Attribute, Attrs, CompoundMember, CompoundType, Dataspace, DataspaceType,
    DatatypeMemberName, Error, File, FileBuilder, FixedPointType, FormatError, IterationOrder,
    MaxExtent,
};
use hdf5_pure::{
    CharacterSet, Datatype, DatatypeByteOrder, FloatingPointType, MantissaNormalization,
    OpaqueType, StringPadding,
};
use hdf5_pure::{ReadSeekSource, Source};
use hdf5_pure::{VariableLengthStringType, VariableLengthType};
use hdf5_pure_format::__private as format_private;
use rstest::rstest;
use test_util::attribute::Attribute as RawAttribute;
use test_util::attribute_values::{self, Damage, Value};
use test_util::data_layout;
use test_util::dataspace as raw_dataspace;
use test_util::datatype as raw_datatype;
use test_util::image::Image;
use test_util::link_message::HardLink;
use test_util::object_header::v2::Header as V2Header;
use test_util::object_header::{Message as RawMessage, MessageType as RawMessageType};
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::widths::Widths;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
#[case::duplicate(Damage::DuplicateIndex)]
#[case::explicit_free_extent(Damage::FreeExtent)]
#[case::allocation_extent(Damage::HeapExtent)]
#[case::signature(Damage::HeapSignature)]
#[case::missing_object(Damage::MissingObject)]
#[case::object_extent(Damage::ObjectExtent)]
#[case::payload_extent(Damage::PayloadExtent)]
#[case::undefined_collection(Damage::UndefinedHeap)]
#[case::wide_index(Damage::WideIndex)]
#[case::zero_index(Damage::ZeroIndex)]
fn attrs_preserves_heap_errors_with_attribute_context(
    #[case] damage: Damage,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let image = attribute_values::damaged_file(damage);
    let expected = heap_error(damage, image.len());
    let file = backend.open_image(image).unwrap();
    assert_decode_error(&attrs(&file, dataset).unwrap_err(), &expected);
    file.close().unwrap();
}

#[rstest]
#[case::implied_tail(Value::ImpliedTail)]
#[case::null(Value::Null)]
#[case::unsupported(Value::Opaque)]
fn attrs_yields_all_attributes_and_reports_unsupported_datatypes_from_value(
    #[case] value: Value,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let file = backend.open_image(attribute_values::file(value)).unwrap();
    let numeric = Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
        DatatypeByteOrder::LittleEndian,
    ));
    let expected_datatype = match value {
        Value::Opaque => {
            Datatype::Opaque(OpaqueType::untagged(const { NonZeroU32::new(1).unwrap() }))
        }
        Value::ImpliedTail | Value::Null => Datatype::VariableLength(VariableLengthType::String(
            VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
        )),
        Value::VaxFloat => panic!("a VAX float has no decoded value"),
    };

    let mut values = BTreeMap::new();
    let mut datatypes = BTreeMap::new();
    for attr in open_attrs(&file, dataset).unwrap() {
        let attr = attr.unwrap();
        datatypes.insert(attr.name().to_owned(), attr.datatype().clone());
        match attr.value() {
            Ok(decoded) => {
                values.insert(attr.name().to_owned(), decoded);
            }
            Err(error) if matches!(value, Value::Opaque) => {
                assert_eq!(attr.name(), attribute_values::ATTRIBUTE_NAME);
                assert_eq!(attr.dataspace(), &Dataspace::scalar());
                assert_eq!(attr.raw_data(), [42]);
                assert_unsupported_datatype_error(
                    &error,
                    attribute_values::ATTRIBUTE_NAME,
                    &expected_datatype,
                );
            }
            Err(error) => panic!("unexpected value error for {:?}: {error:?}", attr.name()),
        }
    }

    assert_eq!(values, expected_values(value));
    assert_eq!(
        datatypes,
        BTreeMap::from([
            ("before".into(), numeric.clone()),
            ("after".into(), numeric),
            (attribute_values::ATTRIBUTE_NAME.into(), expected_datatype),
        ])
    );
    file.close().unwrap();
}

#[rstest]
fn attrs_preserves_numeric_decoding_errors(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let file = backend
        .open_image(attribute_values::file(Value::VaxFloat))
        .unwrap();
    assert_decode_error(
        &attrs(&file, dataset).unwrap_err(),
        &FormatError::UnsupportedVaxByteOrder,
    );
    file.close().unwrap();
}

#[rstest]
fn attrs_propagates_failures_and_values_from_edit_sessions(
    #[values(false, true)] dataset: bool,
    #[values(false, true)] damaged: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs.h5");
    let image = if damaged {
        attribute_values::damaged_file(Damage::PayloadExtent)
    } else {
        attribute_values::file(Value::ImpliedTail)
    };
    std::fs::write(&path, image).unwrap();
    let file = session::open_rw(&path).unwrap();
    if damaged {
        assert_decode_error(
            &attrs(&file, dataset).unwrap_err(),
            &heap_error(Damage::PayloadExtent, 0),
        );
    } else {
        assert_eq!(
            attrs(&file, dataset).unwrap(),
            expected_values(Value::ImpliedTail)
        );
    }
    file.close().unwrap();
}

#[rstest]
#[case::collection_header(attribute_values::HEAP as u64)]
#[case::object_header(attribute_values::HEAP as u64 + 16)]
#[case::tail(attribute_values::HEAP as u64 + 4088)]
#[case::payload(attribute_values::PAYLOAD as u64)]
fn attrs_preserves_source_failures(#[case] fail_at: u64, #[values(false, true)] dataset: bool) {
    let image = attribute_values::file(Value::ImpliedTail);
    let file = File::from_source(FailingSource {
        source: ReadSeekSource::new(Cursor::new(image)).unwrap(),
        fail_at,
    })
    .unwrap();
    assert_decode_error(
        &attrs(&file, dataset).unwrap_err(),
        &FormatError::Source(format!("backend read failed at {fail_at}")),
    );
    file.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_in_name_order_yields_values_and_datatypes_in_sorted_key_order(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let names: Vec<String> = if dense {
        [
            "zeta", "alpha", "mu", "delta", "omega", "beta", "sigma", "gamma", "kappa", "eta",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    } else {
        ["zeta", "alpha", "middle"]
            .into_iter()
            .map(String::from)
            .collect()
    };

    let mut builder = FileBuilder::new();
    let group = builder.create_group("group");
    for (index, name) in names.iter().enumerate() {
        group.set_attr(name, AttrValue::I64(i64::try_from(index).unwrap()));
    }
    let ds = builder.create_dataset("data").with_data::<i32>(&[1]);
    for (index, name) in names.iter().enumerate() {
        ds.set_attr(name, AttrValue::I64(i64::try_from(index).unwrap()));
    }

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let iter = if dataset {
        file.dataset("data")
            .unwrap()
            .attrs_in_order(IterationOrder::Name)
            .unwrap()
    } else {
        file.group("group")
            .unwrap()
            .attrs_in_order(IterationOrder::Name)
            .unwrap()
    };
    let mut values = Vec::new();
    let mut datatypes = Vec::new();
    for attr in iter {
        let attr = attr.unwrap();
        values.push((attr.name().to_owned(), attr.value().unwrap()));
        datatypes.push((attr.name().to_owned(), attr.datatype().clone()));
    }

    let mut expected_entries: Vec<(String, AttrValue)> = names
        .iter()
        .enumerate()
        .map(|(index, name)| (name.clone(), AttrValue::I64(i64::try_from(index).unwrap())))
        .collect();
    expected_entries.sort_by(|left, right| left.0.cmp(&right.0));
    let expected_datatypes: Vec<(String, Datatype)> = expected_entries
        .iter()
        .map(|(name, _)| (name.clone(), Datatype::FixedPoint(FixedPointType::i64())))
        .collect();

    assert_eq!(values, expected_entries);
    assert_eq!(datatypes, expected_datatypes);
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attr_opens_present_and_absent_attributes_across_compact_and_dense_storage(
    #[case] dense: bool,
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let count = if dense { 12 } else { 3 };
    let mut builder = FileBuilder::new();
    let group = builder.create_group("group");
    for index in 0..count {
        group.set_attr(&format!("a{index:02}"), AttrValue::I64(index));
    }
    let ds = builder.create_dataset("data").with_data::<i32>(&[1]);
    for index in 0..count {
        ds.set_attr(&format!("a{index:02}"), AttrValue::I64(index));
    }

    let bytes = builder.finish().unwrap();
    assert_eq!(bytes.windows(4).any(|window| window == b"FRHP"), dense);
    let file = backend.open_image(bytes).unwrap();
    for index in 0..count {
        let name = format!("a{index:02}");
        let attr = open_group_or_dataset_attr(&file, dataset, &name)
            .unwrap()
            .unwrap();
        assert_eq!(attr.name(), name);
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.datatype(), &Datatype::i64());
        assert_eq!(attr.raw_data(), &index.to_le_bytes());
        assert_eq!(attr.creation_order(), None);
        assert_eq!(attr.value().unwrap(), AttrValue::I64(index));
    }
    assert!(
        open_group_or_dataset_attr(&file, dataset, "absent")
            .unwrap()
            .is_none()
    );
    file.close().unwrap();
}

#[rstest]
fn attr_preserves_scalar_1d_multidimensional_and_null_dataspaces(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let i32_bytes = encode_datatype(&Datatype::i32());
    let u32_bytes = encode_datatype(&Datatype::u32());
    let raw_attrs = vec![
        RawAttribute::new(
            "scalar",
            &i32_bytes,
            &raw_dataspace::scalar(),
            &7i32.to_le_bytes(),
        )
        .flags(test_util::attribute::Flags::NONE)
        .build(),
        RawAttribute::new(
            "vec_1d",
            &i32_bytes,
            &raw_dataspace::VersionTwo::simple(Widths::EIGHT, &[3], None).build(),
            &[1i32, 2, 3].map(i32::to_le_bytes).concat(),
        )
        .flags(test_util::attribute::Flags::NONE)
        .build(),
        RawAttribute::new(
            "matrix_2x2",
            &i32_bytes,
            &raw_dataspace::VersionTwo::simple(Widths::EIGHT, &[2, 2], None).build(),
            &[10i32, 20, 30, 40].map(i32::to_le_bytes).concat(),
        )
        .flags(test_util::attribute::Flags::NONE)
        .build(),
        RawAttribute::new(
            "null_space",
            &u32_bytes,
            &raw_dataspace::VersionTwo::null().build(),
            &[],
        )
        .flags(test_util::attribute::Flags::NONE)
        .build(),
    ];
    let file = backend
        .open_image(image_with_raw_attributes(&raw_attrs))
        .unwrap();

    let scalar = open_root_or_dataset_attr(&file, dataset, "scalar")
        .unwrap()
        .unwrap();
    assert_eq!(scalar.dataspace(), &Dataspace::scalar());
    assert_eq!(scalar.datatype(), &Datatype::i32());
    assert_eq!(scalar.value().unwrap(), AttrValue::I32(7));

    let vec_1d = open_root_or_dataset_attr(&file, dataset, "vec_1d")
        .unwrap()
        .unwrap();
    assert_eq!(
        vec_1d.dataspace(),
        &Dataspace::simple(vec![3], None).unwrap()
    );
    assert_eq!(vec_1d.value().unwrap(), AttrValue::I32Array(vec![1, 2, 3]));

    let matrix = open_root_or_dataset_attr(&file, dataset, "matrix_2x2")
        .unwrap()
        .unwrap();
    assert_eq!(
        matrix.dataspace(),
        &Dataspace::simple(vec![2, 2], None).unwrap()
    );
    assert_eq!(matrix.dataspace().rank(), 2);
    assert_eq!(matrix.dataspace().dimensions(), [2, 2]);
    assert_eq!(
        matrix.value().unwrap(),
        AttrValue::I32Array(vec![10, 20, 30, 40])
    );

    let null_attr = open_root_or_dataset_attr(&file, dataset, "null_space")
        .unwrap()
        .unwrap();
    assert_eq!(null_attr.dataspace().space_type(), DataspaceType::Null);
    assert_eq!(null_attr.datatype(), &Datatype::u32());
    assert_eq!(null_attr.value().unwrap(), AttrValue::U32Array(Vec::new()));
    assert_eq!(
        attrs(&file, dataset).unwrap().get("null_space"),
        Some(&AttrValue::U32Array(Vec::new()))
    );

    file.close().unwrap();
}

#[rstest]
fn attr_and_attrs_read_version_one_padded_inline_null_dataspace(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let u32_bytes = encode_datatype(&Datatype::u32());
    let mut padded_null_ds = raw_dataspace::VersionTwo::null().build();
    padded_null_ds.resize(8, 0);
    let raw_attrs = vec![
        RawAttribute::new("null_v1", &u32_bytes, &padded_null_ds, &[]).build(),
        RawAttribute::new(
            "sibling",
            &u32_bytes,
            &raw_dataspace::scalar(),
            &11u32.to_le_bytes(),
        )
        .build(),
    ];
    let file = backend
        .open_image(image_with_raw_attributes(&raw_attrs))
        .unwrap();

    let values = attrs(&file, dataset).unwrap();
    assert_eq!(
        values,
        BTreeMap::from([
            ("null_v1".into(), AttrValue::U32Array(Vec::new())),
            ("sibling".into(), AttrValue::U32(11)),
        ])
    );
    let datatypes = attr_datatypes(&file, dataset).unwrap();
    assert_eq!(
        datatypes,
        BTreeMap::from([
            ("null_v1".into(), Datatype::u32()),
            ("sibling".into(), Datatype::u32()),
        ])
    );
    let null_attr = open_root_or_dataset_attr(&file, dataset, "null_v1")
        .unwrap()
        .unwrap();
    assert_eq!(null_attr.dataspace().space_type(), DataspaceType::Null);
    assert_eq!(null_attr.datatype(), &Datatype::u32());
    assert_eq!(null_attr.value().unwrap(), AttrValue::U32Array(Vec::new()));

    file.close().unwrap();
}

#[rstest]
fn unsupported_float_attributes_are_yielded_by_attrs_and_rejected_by_value(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let unsupported_floats = [
        (
            "f16",
            custom_float(2, 16, 15, 10, 5, 0, 10, 15),
            vec![0u8; 2],
        ),
        (
            "bf16",
            custom_float(2, 16, 15, 7, 8, 0, 7, 127),
            vec![0u8; 2],
        ),
        (
            "f8_e4m3",
            custom_float(1, 8, 7, 3, 4, 0, 3, 7),
            vec![0u8; 1],
        ),
        (
            "f8_e5m2",
            custom_float(1, 8, 7, 2, 5, 0, 2, 15),
            vec![0u8; 1],
        ),
        (
            "f6_e2m3",
            custom_float(1, 6, 5, 3, 2, 0, 3, 1),
            vec![0u8; 1],
        ),
        (
            "f4_e2m1",
            custom_float(1, 4, 3, 1, 2, 0, 1, 1),
            vec![0u8; 1],
        ),
    ];
    let mut raw_attrs = vec![
        RawAttribute::new(
            "ok",
            &raw_datatype::f64_le(),
            &raw_dataspace::scalar(),
            &3.5f64.to_le_bytes(),
        )
        .flags(test_util::attribute::Flags::NONE)
        .build(),
    ];
    for (name, datatype, payload) in &unsupported_floats {
        raw_attrs.push(
            RawAttribute::new(
                name,
                &encode_datatype(datatype),
                &raw_dataspace::scalar(),
                payload,
            )
            .flags(test_util::attribute::Flags::NONE)
            .build(),
        );
    }

    let file = backend
        .open_image(image_with_raw_attributes(&raw_attrs))
        .unwrap();
    let yielded: BTreeMap<String, Attribute> = open_attrs(&file, dataset)
        .unwrap()
        .map(|attr| {
            let attr = attr.unwrap();
            (attr.name().to_owned(), attr)
        })
        .collect();
    assert_eq!(yielded.len(), unsupported_floats.len() + 1);
    assert_eq!(yielded["ok"].value().unwrap(), AttrValue::F64(3.5));

    for (name, expected_datatype, expected_payload) in &unsupported_floats {
        let yielded_attr = &yielded[*name];
        assert_eq!(yielded_attr.dataspace(), &Dataspace::scalar());
        assert_eq!(yielded_attr.datatype(), expected_datatype);
        assert_eq!(yielded_attr.raw_data(), expected_payload.as_slice());
        assert_unsupported_datatype_error(
            &yielded_attr.value().unwrap_err(),
            name,
            expected_datatype,
        );
        let attr = open_root_or_dataset_attr(&file, dataset, name)
            .unwrap()
            .unwrap();
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.datatype(), expected_datatype);
        assert_unsupported_datatype_error(&attr.value().unwrap_err(), name, expected_datatype);
    }
    let ok_attr = open_root_or_dataset_attr(&file, dataset, "ok")
        .unwrap()
        .unwrap();
    assert_eq!(ok_attr.value().unwrap(), AttrValue::F64(3.5));

    drop(yielded);
    file.close().unwrap();
}

#[rstest]
fn attr_isolates_healthy_siblings_from_corrupt_vax_and_opaque_attributes(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let vax_file = backend
        .open_image(attribute_values::file(Value::VaxFloat))
        .unwrap();
    assert_eq!(
        open_root_or_dataset_attr(&vax_file, dataset, "before")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(7.0)
    );
    assert_eq!(
        open_root_or_dataset_attr(&vax_file, dataset, "after")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(9.0)
    );
    let vax_attr = open_root_or_dataset_attr(&vax_file, dataset, attribute_values::ATTRIBUTE_NAME)
        .unwrap()
        .unwrap();
    assert_eq!(vax_attr.dataspace(), &Dataspace::scalar());
    assert_eq!(
        vax_attr.datatype(),
        &Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(DatatypeByteOrder::Vax))
    );
    assert_decode_error(
        &vax_attr.value().unwrap_err(),
        &FormatError::UnsupportedVaxByteOrder,
    );
    vax_file.close().unwrap();

    let damaged_file = backend
        .open_image(attribute_values::damaged_file(Damage::PayloadExtent))
        .unwrap();
    assert_eq!(
        open_root_or_dataset_attr(&damaged_file, dataset, "before")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(7.0)
    );
    assert_eq!(
        open_root_or_dataset_attr(&damaged_file, dataset, "after")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(9.0)
    );
    let damaged_attr =
        open_root_or_dataset_attr(&damaged_file, dataset, attribute_values::ATTRIBUTE_NAME)
            .unwrap()
            .unwrap();
    assert_decode_error(
        &damaged_attr.value().unwrap_err(),
        &heap_error(Damage::PayloadExtent, 0),
    );
    drop(damaged_attr);
    damaged_file.close().unwrap();

    let opaque_file = backend
        .open_image(attribute_values::file(Value::Opaque))
        .unwrap();
    let opaque_attr =
        open_root_or_dataset_attr(&opaque_file, dataset, attribute_values::ATTRIBUTE_NAME)
            .unwrap()
            .unwrap();
    let expected_opaque =
        Datatype::Opaque(OpaqueType::untagged(const { NonZeroU32::new(1).unwrap() }));
    assert_eq!(opaque_attr.dataspace(), &Dataspace::scalar());
    assert_eq!(opaque_attr.datatype(), &expected_opaque);
    assert_unsupported_datatype_error(
        &opaque_attr.value().unwrap_err(),
        attribute_values::ATTRIBUTE_NAME,
        &expected_opaque,
    );
    drop(opaque_attr);
    opaque_file.close().unwrap();
}

#[test]
fn attr_reads_committed_attributes_and_rejects_uncommitted_and_discarded_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_attr.h5");
    std::fs::write(&path, attribute_values::file(Value::ImpliedTail)).unwrap();

    let file = session::open_rw(&path).unwrap();
    let committed_root_attr = file
        .root()
        .attr(attribute_values::ATTRIBUTE_NAME)
        .unwrap()
        .unwrap();
    assert_eq!(
        committed_root_attr.value().unwrap(),
        AttrValue::VarLenString("x".repeat(attribute_values::PAYLOAD_LEN))
    );
    drop(committed_root_attr);

    let staged_group = file.root().create_group("pending_group").unwrap();
    let staged_dataset = file
        .root()
        .create_dataset("pending_dataset", |builder| {
            builder.with_data::<i32>(&[1, 2]);
            builder.set_attr("k", AttrValue::I32(5));
        })
        .unwrap();

    let group_err = staged_group.attr("k").unwrap_err();
    let Error::NotCommitted(group_path) = group_err else {
        panic!("expected Error::NotCommitted for staged group, got {group_err:?}");
    };
    assert_eq!(group_path, "pending_group");
    let dataset_err = staged_dataset.attr("k").unwrap_err();
    let Error::NotCommitted(dataset_path) = dataset_err else {
        panic!("expected Error::NotCommitted for staged dataset, got {dataset_err:?}");
    };
    assert_eq!(dataset_path, "pending_dataset");

    file.discard_staged_edits().unwrap();
    let group_err = staged_group.attr("k").unwrap_err();
    let Error::CreationDiscarded(group_path) = group_err else {
        panic!("expected Error::CreationDiscarded for discarded group, got {group_err:?}");
    };
    assert_eq!(group_path, "pending_group");
    let dataset_err = staged_dataset.attr("k").unwrap_err();
    let Error::CreationDiscarded(dataset_path) = dataset_err else {
        panic!("expected Error::CreationDiscarded for discarded dataset, got {dataset_err:?}");
    };
    assert_eq!(dataset_path, "pending_dataset");

    drop(staged_group);
    drop(staged_dataset);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn attr_resolves_shared_committed_datatype_attributes() {
    let mut builder = FileBuilder::new();
    builder.commit_datatype("shared_i32", Datatype::i32());
    let group = builder.create_group("g");
    group.set_attr_committed("shared", AttrValue::I32(42), "shared_i32");
    builder
        .create_dataset("d")
        .with_data::<i32>(&[1])
        .set_attr_committed("shared", AttrValue::I32(99), "shared_i32");

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let group_attr = file.group("g").unwrap().attr("shared").unwrap().unwrap();
    assert_eq!(group_attr.dataspace(), &Dataspace::scalar());
    assert_eq!(group_attr.datatype(), &Datatype::i32());
    assert_eq!(group_attr.value().unwrap(), AttrValue::I32(42));

    let ds_attr = file.dataset("d").unwrap().attr("shared").unwrap().unwrap();
    assert_eq!(ds_attr.dataspace(), &Dataspace::scalar());
    assert_eq!(ds_attr.datatype(), &Datatype::i32());
    assert_eq!(ds_attr.value().unwrap(), AttrValue::I32(99));
}

#[rstest]
fn attribute_raw_data_preserves_bytes_for_unsupported_datatypes_and_tracked_creation_order(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let compound = Datatype::Compound(
        CompoundType::new(
            const { NonZeroU32::new(8).unwrap() },
            vec![
                CompoundMember::new(DatatypeMemberName::from(c"a"), 0, Datatype::i32()),
                CompoundMember::new(DatatypeMemberName::from(c"b"), 4, Datatype::u32()),
            ],
        )
        .unwrap(),
    );
    let array = Datatype::Array(ArrayType::new(Datatype::u16(), vec![2]).unwrap());
    let opaque = Datatype::Opaque(
        OpaqueType::new(const { NonZeroU32::new(3).unwrap() }, b"rgb".to_vec()).unwrap(),
    );
    let wide = Datatype::FixedPoint(
        FixedPointType::new(9, DatatypeByteOrder::LittleEndian, false, 0, 72).unwrap(),
    );

    let compound_bytes = [1_u8, 0, 0, 0, 2, 0, 0, 0];
    let array_bytes = [0x34_u8, 0x12, 0x78, 0x56];
    let opaque_bytes = [0xaa_u8, 0xbb, 0xcc];
    let wide_bytes = [0_u8, 0, 0, 0, 0, 0, 0, 0, 1];

    let entries = [
        ("compound_attr", &compound, &compound_bytes[..], 4_u16),
        ("array_attr", &array, &array_bytes[..], 7_u16),
        ("opaque_attr", &opaque, &opaque_bytes[..], 11_u16),
        ("wide_int", &wide, &wide_bytes[..], 19_u16),
    ];

    let scalar = raw_dataspace::scalar();
    let messages = || {
        entries.iter().map(|(name, datatype, raw_bytes, order)| {
            let body = RawAttribute::new(name, &encode_datatype(datatype), &scalar, raw_bytes)
                .flags(test_util::attribute::Flags::NONE)
                .build();
            RawMessage::new(RawMessageType::ATTRIBUTE, &body).with_creation_order(*order)
        })
    };

    let flags = test_util::object_header::v2::HeaderFlags(1)
        | test_util::object_header::v2::HeaderFlags::TRACKS_CREATION_ORDER;
    let mut image = Image::starting_with(&[0; 48]);
    let dataset_addr = image.append(
        &V2Header::new()
            .flags(flags)
            .messages([
                RawMessage::new(RawMessageType::DATATYPE, &raw_datatype::f64_le()),
                RawMessage::new(RawMessageType::DATASPACE, &scalar),
                RawMessage::new(
                    RawMessageType::DATA_LAYOUT,
                    &data_layout::compact(&1_f64.to_le_bytes()),
                ),
            ])
            .messages(messages())
            .build(),
    );
    let root_addr = image.append(
        &V2Header::new()
            .flags(flags)
            .message(RawMessage::new(
                RawMessageType::LINK,
                &HardLink::new("data", dataset_addr as u64).build(Widths::EIGHT),
            ))
            .messages(messages())
            .build(),
    );
    image.place(
        0,
        &V2Superblock::new(Widths::EIGHT)
            .root_header_address(root_addr as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );

    let file = backend.open_image(image.build()).unwrap();
    for (name, datatype, expected_bytes, expected_order) in entries {
        let attr = if dataset {
            file.dataset("data").unwrap().attr(name).unwrap().unwrap()
        } else {
            file.root().attr(name).unwrap().unwrap()
        };
        assert_eq!(attr.name(), name);
        assert_eq!(attr.datatype(), datatype);
        assert_eq!(attr.raw_data(), expected_bytes);
        assert_eq!(attr.creation_order(), Some(expected_order));
        assert_unsupported_datatype_error(&attr.value().unwrap_err(), name, datatype);
    }
    file.close().unwrap();
}

#[rstest]
fn vlen_attribute_value_survives_staged_edits_and_append_and_rejects_committed_or_closed_reads(
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("public-vlen-staleness.h5");
    let mut builder = FileBuilder::new();
    builder.set_attr("tag", AttrValue::VarLenString("v1".into()));
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .set_attr("tag", AttrValue::VarLenString("v2".into()));
    builder.write(&path).unwrap();

    let file = session::open_rw(&path).unwrap();
    let attr = if dataset {
        file.dataset("series")
            .unwrap()
            .attr("tag")
            .unwrap()
            .unwrap()
    } else {
        file.root().attr("tag").unwrap().unwrap()
    };
    let expected = if dataset {
        AttrValue::VarLenString("v2".into())
    } else {
        AttrValue::VarLenString("v1".into())
    };
    assert_eq!(attr.name(), "tag");
    assert_eq!(attr.value().unwrap(), expected);

    file.root().set_attr("staged", AttrValue::I32(1)).unwrap();
    file.root().create_group("pending").unwrap();
    file.dataset("series").unwrap().append(&[3_i32, 4]).unwrap();
    assert_eq!(attr.value().unwrap(), expected);

    file.commit().unwrap();
    let err = attr.value().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");

    let reopened = if dataset {
        file.dataset("series")
            .unwrap()
            .attr("tag")
            .unwrap()
            .unwrap()
    } else {
        file.root().attr("tag").unwrap().unwrap()
    };
    assert_eq!(reopened.value().unwrap(), expected);

    let surviving = file.clone();
    file.close_weak().unwrap();
    let err = reopened.value().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");

    let after_weak = if dataset {
        surviving
            .dataset("series")
            .unwrap()
            .attr("tag")
            .unwrap()
            .unwrap()
    } else {
        surviving.root().attr("tag").unwrap().unwrap()
    };
    assert_eq!(after_weak.value().unwrap(), expected);

    surviving.close().unwrap();
    let err = after_weak.value().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = reopened.value().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    drop(attr);
    drop(reopened);
    drop(after_weak);
    dir.close().unwrap();
}

fn open_attrs(file: &File, dataset: bool) -> Result<Attrs, Error> {
    if dataset {
        file.dataset("data").unwrap().attrs()
    } else {
        file.root().attrs()
    }
}

fn attr_datatypes(file: &File, dataset: bool) -> Result<BTreeMap<String, Datatype>, Error> {
    test_util_hdf5::attr::collect_attr_datatypes(open_attrs(file, dataset)?)
}

fn open_root_or_dataset_attr(
    file: &File,
    dataset: bool,
    name: &str,
) -> Result<Option<Attribute>, Error> {
    if dataset {
        file.dataset("data").unwrap().attr(name)
    } else {
        file.root().attr(name)
    }
}

fn open_group_or_dataset_attr(
    file: &File,
    dataset: bool,
    name: &str,
) -> Result<Option<Attribute>, Error> {
    if dataset {
        file.dataset("data").unwrap().attr(name)
    } else {
        file.group("group").unwrap().attr(name)
    }
}

fn encode_datatype(datatype: &Datatype) -> Vec<u8> {
    format_private::serialize_datatype(datatype).unwrap()
}

fn custom_float(
    size: u32,
    bit_precision: u16,
    sign_location: u8,
    exponent_location: u8,
    exponent_size: u8,
    mantissa_location: u8,
    mantissa_size: u8,
    exponent_bias: u32,
) -> Datatype {
    Datatype::FloatingPoint(
        FloatingPointType::builder()
            .size(size)
            .byte_order(DatatypeByteOrder::LittleEndian)
            .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
            .sign_location(sign_location)
            .bit_offset(0)
            .bit_precision(bit_precision)
            .exponent_location(exponent_location)
            .exponent_size(exponent_size)
            .mantissa_location(mantissa_location)
            .mantissa_size(mantissa_size)
            .exponent_bias(exponent_bias)
            .build()
            .unwrap(),
    )
}

fn image_with_raw_attributes(raw_attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; 64]);
    let scalar = raw_dataspace::scalar();
    let messages = || {
        raw_attrs
            .iter()
            .map(|body| RawMessage::new(RawMessageType::ATTRIBUTE, body))
    };
    let dataset = image.append(
        &V2Header::new()
            .flags(test_util::object_header::v2::HeaderFlags(1))
            .messages([
                RawMessage::new(RawMessageType::DATATYPE, &raw_datatype::f64_le()),
                RawMessage::new(RawMessageType::DATASPACE, &scalar),
                RawMessage::new(
                    RawMessageType::DATA_LAYOUT,
                    &data_layout::compact(&1_f64.to_le_bytes()),
                ),
            ])
            .messages(messages())
            .build(),
    );
    let root = image.append(
        &V2Header::new()
            .flags(test_util::object_header::v2::HeaderFlags(1))
            .message(RawMessage::new(
                RawMessageType::LINK,
                &HardLink::new("data", dataset as u64).build(Widths::EIGHT),
            ))
            .messages(messages())
            .build(),
    );
    image.place(
        0,
        &V2Superblock::new(Widths::EIGHT)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    image.build()
}

fn assert_unsupported_datatype_error(
    error: &Error,
    expected_name: &str,
    expected_datatype: &Datatype,
) {
    let Error::AttributeDatatypeUnsupported { name, datatype } = &error else {
        panic!("expected AttributeDatatypeUnsupported, got {error:?}");
    };
    assert_eq!(name, expected_name);
    assert_eq!(datatype, expected_datatype);
    assert_eq!(
        error.to_string(),
        format!(
            "attribute {expected_name:?} has datatype {expected_datatype}, which has no attribute value representation"
        )
    );
    assert!(error.source().is_none());
}

fn attrs(file: &File, dataset: bool) -> Result<BTreeMap<String, AttrValue>, Error> {
    test_util_hdf5::attr::collect_attrs(open_attrs(file, dataset)?)
}

fn expected_values(value: Value) -> BTreeMap<String, AttrValue> {
    let mut expected = BTreeMap::from([
        ("before".into(), AttrValue::F64(7.0)),
        ("after".into(), AttrValue::F64(9.0)),
    ]);
    match value {
        Value::ImpliedTail => {
            expected.insert(
                attribute_values::ATTRIBUTE_NAME.into(),
                AttrValue::VarLenString("x".repeat(attribute_values::PAYLOAD_LEN)),
            );
        }
        Value::Null => {
            expected.insert(
                attribute_values::ATTRIBUTE_NAME.into(),
                AttrValue::VarLenString(String::new()),
            );
        }
        Value::Opaque => {}
        Value::VaxFloat => panic!("a VAX float has no decoded value"),
    }
    expected
}

fn heap_error(damage: Damage, image_len: usize) -> FormatError {
    match damage {
        Damage::DuplicateIndex => FormatError::DuplicateGlobalHeapObjectIndex {
            collection_address: 64,
            index: 1,
        },
        Damage::FreeExtent => FormatError::MisplacedGlobalHeapFreeSpace {
            address: 104,
            size: 4048,
            collection_end: 4160,
        },
        Damage::HeapExtent => FormatError::UnexpectedSourceEof {
            expected: 8256,
            available: image_len as u64,
        },
        Damage::HeapSignature => FormatError::InvalidGlobalHeapSignature,
        Damage::MissingObject => FormatError::GlobalHeapObjectNotFound {
            collection_address: 64,
            index: 2,
        },
        Damage::ObjectExtent => FormatError::GlobalHeapObjectOutsideCollection {
            address: 80,
            index: 1,
            collection_end: 4160,
        },
        Damage::PayloadExtent => {
            FormatError::VlDataError("a 4057-byte read exceeds global heap object size 4056".into())
        }
        Damage::UndefinedHeap => {
            FormatError::VlDataError("non-empty VL element has an undefined heap address".into())
        }
        Damage::WideIndex => {
            FormatError::VlDataError("global heap object index 65536 does not fit u16".into())
        }
        Damage::ZeroIndex => FormatError::GlobalHeapObjectNotFound {
            collection_address: 64,
            index: 0,
        },
    }
}

fn assert_decode_error(error: &Error, expected: &FormatError) {
    let Error::AttributeDecode { name, source } = &error else {
        panic!("expected AttributeDecode, got {error:?}");
    };
    assert_eq!(name, attribute_values::ATTRIBUTE_NAME);
    assert_eq!(source, expected);
    assert_eq!(
        error.to_string(),
        format!(
            "cannot decode attribute {:?}: {expected}",
            attribute_values::ATTRIBUTE_NAME
        )
    );
    assert_eq!(
        error
            .source()
            .unwrap()
            .downcast_ref::<FormatError>()
            .unwrap(),
        expected
    );
}

struct FailingSource {
    source: ReadSeekSource<Cursor<Vec<u8>>>,
    fail_at: u64,
}

impl Source for FailingSource {
    fn len(&self) -> u64 {
        self.source.len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        if offset == self.fail_at {
            Err(FormatError::Source(format!(
                "backend read failed at {}",
                self.fail_at
            )))
        } else {
            self.source.read_at(offset, buffer)
        }
    }
}
