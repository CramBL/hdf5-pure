use std::ops::Range;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use test_util::datatype;
use test_util::disk_log::DiskOp;
use test_util::global_heap::Object;
use test_util::object_header::v2::Header;
use test_util::object_header::{Message, MessageFlags, MessageType};
use test_util::superblock;
use test_util_hdf5::global_heap_fixture::{self, Fixture, Form};

use crate::File;

#[derive(Clone, Copy, Debug)]
pub(super) enum CountContents {
    HeapBearing,
    Numeric,
}

pub(super) struct CountFile {
    pub(super) target: u64,
    pub(super) original: u32,
    pub(super) removed: Range<u64>,
    heap: Option<u64>,
}

impl CountFile {
    pub(super) fn write(path: &Path, original: u32, extra_alias: bool) -> Self {
        Self::with_contents(path, original, extra_alias, CountContents::Numeric)
    }

    pub(super) fn with_contents(
        path: &Path,
        original: u32,
        extra_alias: bool,
        contents: CountContents,
    ) -> Self {
        let (targets, removed) =
            write_count_users_with_contents(path, &[type_header(original)], extra_alias, contents);
        Self {
            target: targets[0],
            original,
            removed,
            heap: matches!(contents, CountContents::HeapBearing).then(|| {
                test_util::global_heap::collection_starts(&std::fs::read(path).unwrap())[0]
            }),
        }
    }

    pub(super) fn stage(&self, file: &File, copies: usize, extra_alias: bool, remove_source: bool) {
        stage(file, copies, extra_alias, remove_source);
        if self.heap.is_some() {
            file.dataset("heap")
                .unwrap()
                .set_attr("a", AttrValue::I64(9))
                .unwrap();
        }
    }

    pub(super) fn assert_values(&self, file: &File, copies: usize, remove_source: bool) {
        assert_values_with_heap(file, copies, remove_source, self.heap.is_some());
    }

    pub(super) fn assert_header(&self, bytes: &[u8], count: u32) {
        let start = usize::try_from(self.target).unwrap();
        let expected = type_header(count);
        assert_eq!(&bytes[start..start + expected.len()], expected);
    }

    pub(super) fn assert_publication(
        &self,
        before: &[u8],
        writes: &[DiskOp],
        after: &[u8],
        count: u32,
    ) {
        let publication = writes
            .iter()
            .position(|operation| matches!(operation, DiskOp::Write { offset: 0, .. }))
            .unwrap();
        let update = writes.iter().position(|operation| match operation {
            DiskOp::Write { offset, bytes } => {
                self.target
                    .checked_add(12)
                    .and_then(|field| field.checked_sub(*offset))
                    .and_then(|relative| usize::try_from(relative).ok())
                    .and_then(|relative| bytes.get(relative..relative + 4))
                    == Some(count.to_le_bytes().as_slice())
            }
            DiskOp::SetLen(_) => false,
        });
        assert_eq!(update.is_some(), count != self.original);
        if let Some(update) = update {
            assert_eq!(update < publication, count > self.original);
        }
        if let Some(heap) = self.heap {
            let compact = writes.iter().position(|operation| {
                matches!(operation,
                    DiskOp::Write { offset, .. } if *offset >= heap && *offset < heap + 4_096
                )
            });
            if let Some(compact) = compact {
                assert!(compact > publication);
                if let Some(update) = update {
                    assert!(update < compact);
                }
            } else {
                let parent = usize::try_from(heap).unwrap();
                assert_eq!(
                    &after[parent..parent + 4_096],
                    &before[parent..parent + 4_096]
                );
            }
        }

        let mut replay = before.to_vec();
        for (index, operation) in writes.iter().enumerate() {
            if index == publication {
                self.assert_header(
                    &replay,
                    if count > self.original {
                        count
                    } else {
                        self.original
                    },
                );
                assert_eq!(
                    superblock::root_header_address(&replay, 0),
                    superblock::root_header_address(before, 0)
                );
            }
            operation.apply(&mut replay);
        }
        assert_ne!(
            superblock::root_header_address(&replay, 0),
            superblock::root_header_address(before, 0)
        );
        self.assert_header(&replay, count);
        assert_eq!(replay, after);
    }
}

pub(super) fn write_count_users(
    path: &Path,
    headers: &[Vec<u8>],
    extra_alias: bool,
) -> (Vec<u64>, Range<u64>) {
    write_count_users_with_contents(path, headers, extra_alias, CountContents::Numeric)
}

pub(super) fn append_count_user(
    fixture: &mut Fixture,
    header: &[u8],
    index: usize,
    extra_alias: bool,
) -> u64 {
    let target = if index == 0 {
        fixture.image.append(header)
    } else {
        fixture.image.append_aligned(header, 4_096)
    } as u64;
    let suffix = if index == 0 {
        String::new()
    } else {
        index.to_string()
    };
    fixture.link(&format!("type{suffix}"), target);
    if extra_alias {
        fixture.link(&format!("alias{suffix}"), target);
    }
    let mut messages =
        Form::CompactDataset.messages(fixture, &Datatype::f64(), &17_f64.to_le_bytes());
    *messages
        .iter_mut()
        .find(|message| message.msg_type == MessageType::DATATYPE)
        .unwrap() = Message::new(
        MessageType::DATATYPE,
        &datatype::committed_reference(target),
    )
    .with_flags(MessageFlags::SHARED);
    fixture.object(&format!("source{suffix}"), messages);
    target
}

pub(super) fn stage(file: &File, copies: usize, extra_alias: bool, remove_source: bool) {
    for index in 0..copies {
        file.copy("source", &format!("copy{index}")).unwrap();
    }
    file.root().delete("type").unwrap();
    file.root().delete("dead").unwrap();
    if extra_alias {
        file.root().delete("alias").unwrap();
    }
    if remove_source {
        file.root().delete("source").unwrap();
    } else {
        file.dataset("value")
            .unwrap()
            .write_staged(|builder| {
                builder.with_data::<f64>(&[31.0]);
            })
            .unwrap();
    }
}

pub(super) fn assert_values(file: &File, copies: usize, remove_source: bool) {
    assert_values_with_heap(file, copies, remove_source, false);
}

pub(super) fn type_header(count: u32) -> Vec<u8> {
    Header::new()
        .messages([
            Message::reference_count(count),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        ])
        .build()
}

fn write_count_users_with_contents(
    path: &Path,
    headers: &[Vec<u8>],
    extra_alias: bool,
    contents: CountContents,
) -> (Vec<u64>, Range<u64>) {
    let mut fixture = Fixture::new();
    let mut targets = Vec::new();
    for (index, header) in headers.iter().enumerate() {
        targets.push(append_count_user(&mut fixture, header, index, extra_alias));
    }
    let messages =
        Form::ContiguousDataset.messages(&mut fixture, &Datatype::f64(), &17_f64.to_le_bytes());
    fixture.object("value", messages);
    let removed = fixture.image.as_bytes().len() as u64;
    let messages = Form::ContiguousDataset.messages(
        &mut fixture,
        &Datatype::i32(),
        &vec![7_i32.to_le_bytes(); 1_024].concat(),
    );
    fixture.object("dead", messages);
    if matches!(contents, CountContents::HeapBearing) {
        append_heap_owner(&mut fixture);
    }
    fixture.write(path);
    (targets, removed..removed + 4_096)
}

fn append_heap_owner(fixture: &mut Fixture) {
    let parent = fixture.collection(&[Object::new(1, b"obsolete"), Object::new(2, b"survivor")]);
    let mut messages = Form::CompactDataset.messages(
        fixture,
        &global_heap_fixture::vlen_string(),
        &global_heap_fixture::reference(8, parent, 2),
    );
    messages.extend(Form::CompactAttribute.messages(
        fixture,
        &global_heap_fixture::vlen_string(),
        &global_heap_fixture::reference(8, parent, 1),
    ));
    fixture.object("heap", messages);
}

fn assert_values_with_heap(file: &File, copies: usize, remove_source: bool, heap: bool) {
    let mut names = file.root().datasets().unwrap();
    names.sort();
    let mut expected = (0..copies)
        .map(|index| format!("copy{index}"))
        .collect::<Vec<_>>();
    if !remove_source {
        expected.push("source".into());
    }
    expected.push("value".into());
    if heap {
        expected.push("heap".into());
    }
    expected.sort();
    assert_eq!(names, expected);
    if heap {
        let heap = file.dataset("heap").unwrap();
        assert_eq!(heap.read_string().unwrap(), ["survivor"]);
        assert_eq!(heap.attrs().unwrap()["a"], AttrValue::I64(9));
    }
    assert!(file.root().named_datatypes().unwrap().is_empty());
    for index in 0..copies {
        assert_eq!(
            file.dataset(&format!("copy{index}"))
                .unwrap()
                .read::<f64>()
                .unwrap(),
            [17.0]
        );
    }
    if !remove_source {
        assert_eq!(
            file.dataset("source").unwrap().read::<f64>().unwrap(),
            [17.0]
        );
    }
    assert_eq!(
        file.dataset("value").unwrap().read::<f64>().unwrap(),
        [if remove_source { 17.0 } else { 31.0 }]
    );
}
