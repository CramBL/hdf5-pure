use hdf5_pure_core::AttrValue;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_format::__private::{self as format, Encode};
use rstest::rstest;
use test_util::attribute::Attribute;
use test_util::dataspace;
use test_util::global_heap;
use test_util::global_heap::Object;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util_hdf5::global_heap_fixture;
use test_util_hdf5::global_heap_fixture::Fixture;
use test_util_hdf5::global_heap_fixture::Form;

use crate::File;
use crate::edit::test_util as edit_test_util;
use crate::object_path::ObjectPathBuf;
use crate::type_builders;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt};

#[rstest]
#[case::shared_attribute(Survivor::Attribute)]
#[case::shared_dataset(Survivor::Dataset)]
#[case::incomplete_references(Survivor::Unknown)]
fn attribute_retirement_preserves_shared_and_unresolved_collections(#[case] survivor: Survivor) {
    let path = test_util::temp::temp_path("retained-attribute-collection.h5");
    let mut fixture = Fixture::new();
    let collection = fixture.collection(&[Object::new(1, b"before")]);
    let mut messages =
        Form::ContiguousDataset.messages(&mut fixture, &Datatype::i32(), &23i32.to_le_bytes());
    messages.push(attribute("changed", collection));
    match survivor {
        Survivor::Attribute => messages.push(attribute("kept", collection)),
        Survivor::Dataset => {
            let stored = Form::ContiguousDataset.messages(
                &mut fixture,
                &global_heap_fixture::vlen_string(),
                &global_heap_fixture::reference(6, collection, 1),
            );
            fixture.object("kept", stored);
        }
        Survivor::Unknown => fixture.object("unknown", vec![Message::new(MessageType(0x7f), &[])]),
    }
    fixture.object("target", messages);
    fixture.write(&path);
    let mut engine = edit_test_util::open_engine(&path);
    let length = global_heap::MIN_COLLECTION_SIZE;
    let before = engine.image().read_exact_at(collection, length).unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("target"),
            "changed",
            AttrValue::I64(19),
        )
        .unwrap();
    engine.commit().unwrap();
    assert!(
        engine
            .reusable_free_sections()
            .unwrap()
            .sections()
            .iter()
            .all(|section| {
                section.end_address().get() <= collection
                    || collection + u64::try_from(length).unwrap() <= section.address().get()
            })
    );
    assert_eq!(
        engine.image().read_exact_at(collection, length).unwrap(),
        before
    );
    let liveness = engine.global_heap_liveness().unwrap();
    assert_eq!(
        liveness.analysis_complete,
        !matches!(survivor, Survivor::Unknown)
    );
    assert_eq!(
        liveness.referenced_collections.contains(&collection),
        !matches!(survivor, Survivor::Unknown)
    );
    drop(engine);
    let file = File::open(&path).unwrap();
    let target = file.dataset("target").unwrap();
    assert_eq!(target.read::<i32>().unwrap(), [23]);
    assert_eq!(target.attrs().unwrap()["changed"], AttrValue::I64(19));
    if matches!(survivor, Survivor::Attribute) {
        assert_eq!(
            target.attrs().unwrap()["kept"],
            AttrValue::VarLenAsciiString("before".into())
        );
    }
}

#[test]
fn incomplete_attribute_liveness_preserves_exclusive_dataset_overwrite_retirement() {
    let path = test_util::temp::temp_path("attribute-exclusive-overwrite.h5");
    let mut fixture = Fixture::new();
    let attribute_collection = fixture.collection(&[Object::new(1, b"before")]);
    let strings = fixture.collection(&[Object::new(1, b"seed")]);
    let messages = Form::ContiguousDataset.messages(
        &mut fixture,
        &type_builders::make_vlen_string_type(CharacterSet::Utf8),
        &global_heap_fixture::reference(4, strings, 1),
    );
    fixture.object("labels", messages);
    fixture.object(
        "owner",
        vec![
            Message::new(
                MessageType::LINK_INFO,
                &format::LinkInfoMessage::compact(format::OffsetWidth::Eight, None, false)
                    .to_bytes()
                    .unwrap(),
            ),
            attribute("changed", attribute_collection),
        ],
    );
    fixture.object("unknown", vec![Message::new(MessageType(0x7f), &[])]);
    fixture.write(&path);
    let mut engine = edit_test_util::open_engine(&path);
    let dataset = ObjectPathBuf::parse("labels");
    let mut replacement = DatasetBuilder::new("");
    replacement.with_vlen_strings(&["first"]);
    engine.stage_dataset_write(&dataset, replacement).unwrap();
    engine.commit().unwrap();
    let exclusive = engine.vl_overwrite_heaps[&dataset].clone();
    assert_eq!(exclusive.len(), 1);
    assert!(!engine.global_heap_liveness().unwrap().analysis_complete);
    let mut replacement = DatasetBuilder::new("");
    replacement.with_vlen_strings(&["second"]);
    engine.stage_dataset_write(&dataset, replacement).unwrap();
    engine
        .set_group_attr(
            &ObjectPathBuf::parse("owner"),
            "changed",
            AttrValue::I64(19),
        )
        .unwrap();
    engine.commit().unwrap();
    assert!(!engine.global_heap_liveness().unwrap().analysis_complete);
    let retired = exclusive[0];
    assert!(engine.reusable_ranges().any(|range| {
        let range = range.unwrap();
        range.start() <= retired.start() && retired.end() <= range.end()
    }));
    assert!(engine.reusable_ranges().all(|range| {
        let range = range.unwrap();
        range.end().get() <= attribute_collection
            || attribute_collection + u64::try_from(global_heap::MIN_COLLECTION_SIZE).unwrap()
                <= range.start().get()
    }));
    assert_ne!(engine.vl_overwrite_heaps[&dataset], exclusive);
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("labels").unwrap().read_string().unwrap(),
        ["second"]
    );
    assert_eq!(
        file.group("owner").unwrap().attrs().unwrap()["changed"],
        AttrValue::I64(19)
    );
}

#[derive(Clone, Copy, Debug)]
enum Survivor {
    Attribute,
    Dataset,
    Unknown,
}

fn attribute(name: &str, collection: u64) -> Message {
    Message::new(
        MessageType::ATTRIBUTE,
        &Attribute::new(
            name,
            &format::serialize_datatype(&global_heap_fixture::vlen_string()).unwrap(),
            &dataspace::scalar(),
            &global_heap_fixture::reference(6, collection, 1),
        )
        .build(),
    )
}
