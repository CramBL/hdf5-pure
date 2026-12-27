use std::path::Path;

use hdf5_pure::{
    AttrValue, Datatype, Error, File, FileAccessProperties, FileLocking, FixedPointType,
};
use rstest::rstest;
use test_util::datatype;
use test_util::global_heap::{self, Object};
use test_util::object_header::Message;
use test_util::object_header::MessageFlags;
use test_util::object_header::MessageType;
use test_util::object_header::v2;
use test_util_hdf5::global_heap_fixture::{self, Fixture, Form};
use test_util_hdf5::session;

#[rstest]
#[case::zero(0, 1)]
#[case::undercount(2, 3)]
fn reference_count_contradictions_report_the_physical_object_and_counts(
    #[case] observed: u32,
    #[case] minimum: u64,
) {
    #[expect(
        deprecated,
        reason = "verifies deprecated Error::InconsistentReferenceCount formatting for compatibility"
    )]
    let error = Error::InconsistentReferenceCount {
        address: 2048,
        observed,
        minimum,
    };
    assert_eq!(
        error.to_string(),
        format!("object at 2048 has reference count {observed}, below the known minimum {minimum}")
    );
}

#[rstest]
#[case::final_aliases(2, 2, true)]
#[case::surviving_alias(2, 1, false)]
#[case::excess_count(3, 2, false)]
#[case::retained_multiple_count(3, 1, false)]
fn public_commits_retire_only_zero_count_allocations(
    #[case] original: u32,
    #[case] removed: usize,
    #[case] retired: bool,
) {
    let path = test_util::temp::temp_path("public-final-aliases.h5");
    let (raw, header, length) = aliases(&path, original, false);
    let before = std::fs::read(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    for name in &["a", "b"][..removed] {
        file.root().delete(name).unwrap();
    }
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    let sections = file.reusable_free_sections().unwrap();
    assert_eq!(
        sections.sections().iter().any(|section| {
            section.address().get() <= raw
                && raw + 4_096 <= section.address().get() + section.length().get()
        }),
        retired
    );
    if !retired {
        assert!(sections.sections().iter().all(|section| {
            section.address().get() + section.length().get() <= raw
                || section.address().get() >= raw + 4_096
        }));
    }
    if removed == 1 {
        assert_eq!(
            file.dataset("b").unwrap().read::<i32>().unwrap(),
            [7; 1_024]
        );
    }
    assert_eq!(
        file.dataset("survivor").unwrap().read::<i32>().unwrap(),
        [11]
    );
    file.close().unwrap();
    if !retired {
        let after = std::fs::read(&path).unwrap();
        let remaining = original - removed as u32;
        let start = usize::try_from(header).unwrap();
        if remaining > 1 {
            let mut expected = before.clone();
            v2::replace_message(
                &mut expected,
                start,
                MessageType::OBJECT_REFERENCE_COUNT,
                &Message::reference_count(remaining).data,
            );
            assert_eq!(
                &after[start..start + length],
                &expected[start..start + length]
            );
        } else {
            let parsed = hdf5_pure_metadata::__private::object_header::parse(
                after.as_slice(),
                hdf5_pure_format::__private::AccessMode::ReadOnly,
                start,
                hdf5_pure_format::__private::FormatWidths::EIGHT,
            )
            .unwrap();
            assert!(
                parsed
                    .messages
                    .iter()
                    .all(|m| m.msg_type != hdf5_pure::MessageType::OBJECT_REFERENCE_COUNT)
            );
        }
    }
}

#[test]
fn public_commits_reject_repeated_reference_count_messages() {
    let path = test_util::temp::temp_path("public-ambiguous-refcount.h5");
    let _ = aliases(&path, 2, true);
    let before = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    file.root().delete("a").unwrap();
    file.root().delete("b").unwrap();
    let free = file.reusable_free_sections().unwrap();
    let error = file.commit().unwrap_err();
    assert!(
        matches!(
            error,
            Error::EditUnsupported("object header has repeated reference-count messages")
        ),
        "{error:?}"
    );
    assert!(!file.has_staged_edits());
    assert_eq!(file.reusable_free_sections().unwrap(), free);
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::zero(0, "object header has a zero stored reference count")]
#[case::undercount(1, "the planned reference count drops below one")]
fn public_count_underflows_preserve_bytes_and_discard_the_batch(
    #[case] original: u32,
    #[case] expected_reason: &str,
) {
    let path = test_util::temp::temp_path("public-count-underflow.h5");
    let _ = aliases(&path, original, false);
    let before = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    file.root().delete("a").unwrap();
    file.root().delete("b").unwrap();
    let free = file.reusable_free_sections().unwrap();
    let error = file.commit().unwrap_err();
    assert!(
        matches!(error, Error::EditUnsupported(reason) if reason == expected_reason),
        "{error:?}"
    );
    assert!(!file.has_staged_edits());
    assert_eq!(file.reusable_free_sections().unwrap(), free);
    assert_eq!(
        file.dataset("a").unwrap().read::<i32>().unwrap(),
        [7; 1_024]
    );
    assert_eq!(
        file.dataset("b").unwrap().read::<i32>().unwrap(),
        [7; 1_024]
    );
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::overflow(CopyCountBoundary::Overflow)]
#[case::peak_overflow_with_delete(CopyCountBoundary::PeakOverflowWithDelete)]
#[case::cancelled_addition(CopyCountBoundary::Cancelled)]
fn committed_type_copies_validate_stage_3a_peak_counts(
    #[case] boundary: CopyCountBoundary,
    #[values(CopyCountRoute::CandidateFree, CopyCountRoute::Captured)] route: CopyCountRoute,
) {
    let path = test_util::temp::temp_path("public-copy-count-boundaries.h5");
    let original = match boundary {
        CopyCountBoundary::Cancelled => u32::MAX - 1,
        CopyCountBoundary::Overflow | CopyCountBoundary::PeakOverflowWithDelete => u32::MAX,
    };
    let (mut fixture, target, header) = committed_type_user(original);
    let parent = match route {
        CopyCountRoute::CandidateFree => None,
        CopyCountRoute::Captured => {
            let parent =
                fixture.collection(&[Object::new(1, b"obsolete"), Object::new(2, b"survivor")]);
            let mut messages = Form::CompactDataset.messages(
                &mut fixture,
                &global_heap_fixture::vlen_string(),
                &global_heap_fixture::reference(8, parent, 2),
            );
            messages.extend(Form::CompactAttribute.messages(
                &mut fixture,
                &global_heap_fixture::vlen_string(),
                &global_heap_fixture::reference(8, parent, 1),
            ));
            fixture.object("heap", messages);
            Some(parent)
        }
    };
    fixture.write(&path);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();
    let before = std::fs::read(&path).unwrap();
    assert_eq!(global_heap::collection_starts(&before), parent.as_slice());
    let free = file.reusable_free_sections().unwrap();
    let start = usize::try_from(target).unwrap();
    let extent = start..start + header.len();
    assert_eq!(&before[extent.clone()], header);
    let mut names = file.root().named_datatypes().unwrap();
    names.sort();
    assert_eq!(names, ["alias", "type"]);
    assert_eq!(
        file.root().named_datatype_references("type").unwrap(),
        original
    );
    assert_eq!(
        file.dataset("source").unwrap().read::<f64>().unwrap(),
        [17.0]
    );

    file.copy("source", "copy").unwrap();
    if !matches!(boundary, CopyCountBoundary::Overflow) {
        file.root().delete("alias").unwrap();
    }
    if parent.is_some() {
        file.dataset("heap")
            .unwrap()
            .set_attr("a", AttrValue::I64(9))
            .unwrap();
    }
    let committed = matches!(boundary, CopyCountBoundary::Cancelled);
    if committed {
        file.commit().unwrap();
        assert!(!file.has_staged_edits());
        assert_eq!(&std::fs::read(&path).unwrap()[extent], header);
        assert_eq!(
            file.root().named_datatype_references("type").unwrap(),
            original
        );
        let sections = file.reusable_free_sections().unwrap();
        assert!(sections.sections().iter().all(|section| {
            section.end_address().get() <= target
                || section.address().get() >= target + header.len() as u64
        }));
        file.close().unwrap();
    } else {
        let error = file.commit().unwrap_err();
        assert!(
            matches!(
                error,
                Error::EditUnsupported("the planned reference count does not fit its stored field")
            ),
            "{error:?}"
        );
        assert!(!file.has_staged_edits());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert_eq!(file.reusable_free_sections().unwrap(), free);
        drop(file);
    }

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.root().named_datatype_references("type").unwrap(),
        original
    );
    let mut names = file.root().named_datatypes().unwrap();
    names.sort();
    assert_eq!(
        names,
        if committed {
            vec!["type"]
        } else {
            vec!["alias", "type"]
        }
    );
    let mut names = file.root().datasets().unwrap();
    names.sort();
    let expected = match (committed, route) {
        (true, CopyCountRoute::CandidateFree) => &["copy", "source"][..],
        (true, CopyCountRoute::Captured) => &["copy", "heap", "source"],
        (false, CopyCountRoute::CandidateFree) => &["source"],
        (false, CopyCountRoute::Captured) => &["heap", "source"],
    };
    assert_eq!(names, expected);
    assert_eq!(
        file.dataset("source").unwrap().read::<f64>().unwrap(),
        [17.0]
    );
    if committed {
        assert_eq!(file.dataset("copy").unwrap().read::<f64>().unwrap(), [17.0]);
    }
    if parent.is_some() {
        let heap = file.dataset("heap").unwrap();
        assert_eq!(heap.read_string().unwrap(), ["survivor"]);
        let value = if committed {
            AttrValue::I64(9)
        } else {
            AttrValue::VarLenAsciiStringArray(vec!["obsolete".into()])
        };
        assert_eq!(heap.attrs().unwrap()["a"], value);
    }
    file.close().unwrap();
}

#[test]
fn public_commits_project_root_counts_and_update_retained_type_users_together() {
    let path = test_util::temp::temp_path("joint-root-and-source-counts.h5");
    let (fixture, target, original) = committed_type_user(3);
    let mut fixture = fixture.with_root_reference_count(core::num::NonZeroU32::new(2).unwrap());
    fixture.link("self", Fixture::ROOT);
    fixture.write(&path);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_locking(FileLocking::Disabled),
    )
    .unwrap();
    assert_eq!(file.root().groups().unwrap(), ["self"]);
    assert_eq!(file.root().named_datatype_references("type").unwrap(), 3);
    file.root().delete("self").unwrap();
    file.copy("source", "copy").unwrap();
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    assert!(file.root().groups().unwrap().is_empty());
    assert_eq!(file.root().named_datatype_references("type").unwrap(), 4);
    let bytes = std::fs::read(&path).unwrap();
    let mut expected = original.clone();
    v2::replace_message(
        &mut expected,
        0,
        MessageType::OBJECT_REFERENCE_COUNT,
        &Message::reference_count(4).data,
    );
    let start = usize::try_from(target).unwrap();
    assert_eq!(&bytes[start..start + original.len()], expected);
    assert!(
        file.reusable_free_sections()
            .unwrap()
            .sections()
            .iter()
            .all(|section| section.end_address().get() <= target
                || section.address().get() >= target + original.len() as u64)
    );
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    let root = usize::try_from(file.superblock().root_group_address().get()).unwrap();
    let parsed_root = hdf5_pure_metadata::__private::object_header::parse(
        bytes.as_slice(),
        hdf5_pure_format::__private::AccessMode::ReadOnly,
        root,
        hdf5_pure_format::__private::FormatWidths::EIGHT,
    )
    .unwrap();
    assert!(
        parsed_root
            .messages
            .iter()
            .all(|m| m.msg_type != hdf5_pure::MessageType::OBJECT_REFERENCE_COUNT)
    );
    assert!(file.root().groups().unwrap().is_empty());
    let mut names = file.root().named_datatypes().unwrap();
    names.sort();
    assert_eq!(names, ["alias", "type"]);
    assert_eq!(file.root().named_datatype_references("type").unwrap(), 4);
    let mut names = file.root().datasets().unwrap();
    names.sort();
    assert_eq!(names, ["copy", "source"]);
    for name in ["copy", "source"] {
        assert_eq!(file.dataset(name).unwrap().read::<f64>().unwrap(), [17.0]);
    }
    file.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum CopyCountBoundary {
    Cancelled,
    Overflow,
    PeakOverflowWithDelete,
}

#[derive(Clone, Copy, Debug)]
enum CopyCountRoute {
    CandidateFree,
    Captured,
}

#[rstest]
#[case::direct(false)]
#[case::containing_group(true)]
fn unlinking_retained_objects_preserves_their_allocations_and_heap_roots(
    #[case] containing_group: bool,
    #[values(Some(1), None)] count: Option<u32>,
) {
    let path = test_util::temp::temp_path("retained-unlink.h5");
    let mut fixture = Fixture::new();
    let collection = fixture.collection(&[Object::new(1, b"retained\0")]);
    let heap_end = fixture.image.as_bytes().len() as u64;
    let value = global_heap_fixture::reference(9, collection, 1);
    let mut messages =
        Form::CompactAttribute.messages(&mut fixture, &global_heap_fixture::vlen_string(), &value);
    messages.push(Message::new(MessageType::DATATYPE, &datatype::f64_le()));
    messages.extend(count.map(Message::reference_count));
    let header = fixture.append_header(messages);
    let header_end = fixture.image.as_bytes().len() as u64;
    let messages =
        Form::CompactDataset.messages(&mut fixture, &global_heap_fixture::vlen_string(), &value);
    fixture.object("removed", messages);
    if containing_group {
        let group = fixture.append_header(vec![global_heap_fixture::hard_link("type", header)]);
        fixture.link("links", group);
    } else {
        fixture.link("type", header);
    }
    let survivor = Form::CompactDataset.messages(
        &mut fixture,
        &Datatype::FixedPoint(FixedPointType::i32()),
        &11_i32.to_le_bytes(),
    );
    fixture.object("survivor", survivor);
    fixture.write(&path);
    let before = std::fs::read(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let group = if containing_group {
        file.group("links").unwrap()
    } else {
        file.root()
    };
    assert_eq!(group.named_datatype_references("type").unwrap(), 1);
    drop(group);
    file.root()
        .delete(if containing_group { "links" } else { "type" })
        .unwrap();
    file.root().delete("removed").unwrap();
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    assert_eq!(file.root().datasets().unwrap(), ["survivor"]);
    assert!(file.root().groups().unwrap().is_empty());
    assert!(file.root().named_datatypes().unwrap().is_empty());
    let sections = file.reusable_free_sections().unwrap();
    for extent in [collection..heap_end, header..header_end] {
        assert!(
            sections.sections().iter().all(|section| {
                section.end_address().get() <= extent.start || section.address().get() >= extent.end
            }),
            "{sections:?}"
        );
    }
    assert_eq!(
        file.dataset("survivor").unwrap().read::<i32>().unwrap(),
        [11]
    );
    file.close().unwrap();
    let after = std::fs::read(&path).unwrap();
    for extent in [collection..heap_end, header..header_end] {
        let start = usize::try_from(extent.start).unwrap();
        let end = usize::try_from(extent.end).unwrap();
        assert_eq!(&after[start..end], &before[start..end]);
    }
    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), ["survivor"]);
    assert!(file.root().groups().unwrap().is_empty());
    assert!(file.root().named_datatypes().unwrap().is_empty());
    assert_eq!(
        file.dataset("survivor").unwrap().read::<i32>().unwrap(),
        [11]
    );
    file.close().unwrap();
}

#[rstest]
#[case::zero(0, false, "object header has a zero stored reference count")]
#[case::undercount(1, true, "the planned reference count drops below one")]
fn committed_datatype_count_underflows_preserve_the_original_file(
    #[case] observed: u32,
    #[case] duplicate_link: bool,
    #[case] expected_reason: &str,
) {
    let path = test_util::temp::temp_path("committed-datatype-count-underflow.h5");
    let mut fixture = Fixture::new();
    let header = fixture.append_header(vec![
        Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        Message::reference_count(observed),
    ]);
    fixture.link("type", header);
    if duplicate_link {
        fixture.link("alias", header);
    }
    let survivor = Form::CompactDataset.messages(
        &mut fixture,
        &Datatype::FixedPoint(FixedPointType::i32()),
        &11_i32.to_le_bytes(),
    );
    fixture.object("survivor", survivor);
    fixture.write(&path);
    let before = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let free = file.reusable_free_sections().unwrap();
    file.root().delete("type").unwrap();
    if duplicate_link {
        file.root().delete("alias").unwrap();
    }
    let error = file.commit().unwrap_err();
    assert!(
        matches!(error, Error::EditUnsupported(reason) if reason == expected_reason),
        "{error:?}"
    );
    assert!(!file.has_staged_edits());
    assert_eq!(file.reusable_free_sections().unwrap(), free);
    assert_eq!(
        file.root().named_datatype_references("type").unwrap(),
        observed
    );
    drop(file);
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

fn aliases(path: &Path, count: u32, ambiguous: bool) -> (u64, u64, usize) {
    let mut fixture = Fixture::new();
    let raw = fixture.image.as_bytes().len() as u64;
    let mut messages = Form::ContiguousDataset.messages(
        &mut fixture,
        &Datatype::FixedPoint(FixedPointType::i32()),
        &vec![7_i32.to_le_bytes(); 1_024].concat(),
    );
    messages.insert(0, Message::reference_count(count));
    if ambiguous {
        messages.push(Message::reference_count(count));
    }
    let header = fixture.append_header(messages);
    let length = fixture.image.as_bytes().len() - usize::try_from(header).unwrap();
    fixture.link("a", header);
    fixture.link("b", header);
    let survivor = Form::CompactDataset.messages(
        &mut fixture,
        &Datatype::FixedPoint(FixedPointType::i32()),
        &11_i32.to_le_bytes(),
    );
    fixture.object("survivor", survivor);
    fixture.write(path);
    (raw, header, length)
}

fn committed_type_user(count: u32) -> (Fixture, u64, Vec<u8>) {
    let mut fixture = Fixture::new();
    let header = v2::Header::new()
        .messages([
            Message::reference_count(count),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        ])
        .build();
    let target = fixture.image.append(&header) as u64;
    fixture.link("type", target);
    fixture.link("alias", target);
    let mut messages =
        Form::CompactDataset.messages(&mut fixture, &Datatype::f64(), &17_f64.to_le_bytes());
    *messages
        .iter_mut()
        .find(|message| message.msg_type == MessageType::DATATYPE)
        .unwrap() = Message::new(
        MessageType::DATATYPE,
        &datatype::committed_reference(target),
    )
    .with_flags(MessageFlags::SHARED);
    fixture.object("source", messages);
    (fixture, target, header)
}
