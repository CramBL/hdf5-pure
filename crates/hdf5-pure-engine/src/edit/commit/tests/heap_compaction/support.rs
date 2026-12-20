use std::io::ErrorKind;
use std::ops::Range;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use test_util::disk_log::{self, DiskOp, IoEvent, IoOutcome, Recording};
use test_util::global_heap::{self, Object};
use test_util::widths::Widths;
use test_util_hdf5::global_heap_fixture::{self, Fixture, Form};

use crate::edit::WriteEngine;
use crate::image::{EditImage, FileBackend, WriteBuffering};
use crate::source::MetadataCacheConfig;
use crate::{Error, File, FileAccessProperties, FileLocking, HeapCompactionState, SyncPolicy};

#[derive(Clone, Copy)]
pub(super) enum HeapWrite {
    FreeHeader,
    Gathered,
    Move,
}

impl HeapWrite {
    pub(super) fn offset(self, parent: u64) -> u64 {
        parent
            + match self {
                Self::Move | Self::Gathered => HEADER as u64,
                Self::FreeHeader => (HEADER + RECORD) as u64,
            }
    }

    pub(super) fn length(self) -> usize {
        match self {
            Self::Move => RECORD,
            Self::FreeHeader => HEADER,
            Self::Gathered => RECORD + HEADER,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Prefix {
    Full,
    Partial,
    Zero,
}

impl Prefix {
    pub(super) fn bytes(self, length: usize) -> usize {
        match self {
            Self::Zero => 0,
            Self::Partial => PARTIAL,
            Self::Full => length,
        }
    }
}

pub(super) fn compaction_failure(error: Error, parent: usize) -> (HeapCompactionState, Error) {
    let Error::HeapCompactionFailed {
        completed,
        state,
        source,
    } = error
    else {
        panic!("expected a heap compaction failure, got {error:?}");
    };
    assert_eq!(completed, parent);
    (state, *source)
}

pub(super) fn assert_failed_write(
    control: &Recording,
    failed: &Recording,
    event: usize,
    written: usize,
    original: &[u8],
    parent: Range<usize>,
) {
    let DiskOp::Write { offset, bytes } =
        &control.operations[control.events[event].operation().unwrap()]
    else {
        panic!("expected the control write");
    };
    assert_issued_write(
        failed,
        event,
        *offset,
        bytes,
        written,
        IoOutcome::Failed(ErrorKind::Other),
    );

    let mut expected = replay_prefix(control, original, event);
    let start = usize::try_from(*offset).unwrap();
    let range = start..start + written;
    if written != 0 {
        assert_ne!(expected[range.clone()], bytes[..written]);
    }
    expected[range].copy_from_slice(&bytes[..written]);
    assert_eq!(
        replay_prefix(failed, original, event + 1)[parent.clone()],
        expected[parent]
    );
}

pub(super) fn assert_issued_write(
    recording: &Recording,
    event: usize,
    at: u64,
    bytes: &[u8],
    count: usize,
    expected: IoOutcome,
) {
    let IoEvent::Write {
        offset,
        requested,
        written: completed,
        outcome,
        operation,
    } = recording.events[event]
    else {
        panic!("expected a write, got {:?}", recording.events[event]);
    };
    assert_eq!(offset, at);
    assert_eq!(requested, bytes.len());
    assert_eq!(completed, count);
    assert_eq!(outcome, expected);
    if count == 0 {
        assert_eq!(operation, None);
    } else {
        assert_eq!(
            recording.operations[operation.unwrap()],
            DiskOp::Write {
                offset: at,
                bytes: bytes[..count].to_vec(),
            }
        );
    }
}

pub(super) fn replay_prefix(recording: &Recording, original: &[u8], end: usize) -> Vec<u8> {
    let mut image = original.to_vec();
    for operation in recording.events[..end]
        .iter()
        .filter_map(IoEvent::operation)
    {
        recording.operations[operation].apply(&mut image);
    }
    image
}

pub(super) fn successful_commit(
    path: &Path,
    parents: &[u64],
    target: HeapWrite,
) -> (Vec<u8>, Vec<u8>, Recording) {
    let file = open_editor(path, target);
    let original = file.disk_bytes().unwrap();
    stage(&file);
    disk_log::start();
    file.commit().unwrap();
    let recording = disk_log::finish();
    let published = file.disk_bytes().unwrap();
    assert_published_values(&file);
    assert_parents(parents, &original, &published, parents.len());
    assert_allocated(&file, parents);
    file.close().unwrap();
    (original, published, recording)
}

pub(super) fn write_source(path: &Path) -> [u64; 3] {
    write_source_with_gap(path, 0)
}

pub(super) fn write_source_with_gap(path: &Path, first_parent: usize) -> [u64; 3] {
    let mut fixture = Fixture::new();
    if first_parent != 0 {
        fixture.image.place(first_parent - 1, &[0]);
    }
    let parents = std::array::from_fn(|_| {
        fixture.collection(&[Object::new(7, b"removed"), Object::new(91, b"retained")])
    });
    let removed = parents
        .iter()
        .flat_map(|&parent| global_heap_fixture::reference(7, parent, 7))
        .collect::<Vec<_>>();
    let retained = parents
        .iter()
        .flat_map(|&parent| global_heap_fixture::reference(8, parent, 91))
        .collect::<Vec<_>>();
    let mut messages =
        Form::ContiguousDataset.messages(&mut fixture, &Datatype::i32(), &17_i32.to_le_bytes());
    messages.extend(Form::CompactAttribute.messages(
        &mut fixture,
        &global_heap_fixture::vlen_string(),
        &removed,
    ));
    fixture.object("value", messages);
    let messages =
        Form::ContiguousDataset.messages(&mut fixture, &Datatype::i32(), &17_i32.to_le_bytes());
    fixture.object("numbers", messages);
    let messages =
        Form::CompactDataset.messages(&mut fixture, &global_heap_fixture::vlen_string(), &retained);
    fixture.object("keep", messages);
    fixture.write(path);
    parents
}

pub(super) fn open_editor(path: &Path, target: HeapWrite) -> File {
    if matches!(target, HeapWrite::Gathered) {
        File::open_rw_with_options(path, editor_options()).unwrap()
    } else {
        open_unbuffered(path, |handle, len| {
            Ok(WriteEngine::handle_image(
                handle,
                len,
                MetadataCacheConfig::disabled(),
            ))
        })
    }
}

pub(super) fn open_unbuffered(
    path: &Path,
    build: impl FnOnce(FileBackend, u64) -> Result<Box<dyn EditImage + Send>, Error>,
) -> File {
    let mut engine = WriteEngine::open_imaged(path, FileLocking::Disabled, build).unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    File::from_test_edit_session(engine, editor_options()).unwrap()
}

pub(super) fn editor_options() -> FileAccessProperties {
    FileAccessProperties::new()
        .with_locking(FileLocking::Disabled)
        .with_page_buffer_size(0)
        .with_sync_policy(SyncPolicy::Always)
}

pub(super) fn stage(file: &File) {
    file.dataset("value")
        .unwrap()
        .set_attr("a", AttrValue::I64(9))
        .unwrap();
    file.dataset("numbers")
        .unwrap()
        .write_staged(|builder| {
            builder.with_data::<i32>(&[23]);
        })
        .unwrap();
    file.dataset("numbers")
        .unwrap()
        .append_staged(|_| {})
        .unwrap();
}

pub(super) fn assert_published_values(file: &File) {
    assert_published_scalars(file);
    assert_eq!(
        file.dataset("keep").unwrap().read_string().unwrap(),
        ["retained"; 3]
    );
}

pub(super) fn assert_published_scalars(file: &File) {
    assert_eq!(
        file.dataset("numbers").unwrap().read::<i32>().unwrap(),
        [23]
    );
    let value = file.dataset("value").unwrap();
    assert_eq!(value.read::<i32>().unwrap(), [17]);
    assert_eq!(value.attrs().unwrap().get("a"), Some(&AttrValue::I64(9)));
}

pub(super) fn assert_original_values(file: &File) {
    assert_eq!(
        file.dataset("numbers").unwrap().read::<i32>().unwrap(),
        [17]
    );
    assert_eq!(
        file.dataset("keep").unwrap().read_string().unwrap(),
        ["retained"; 3]
    );
    let value = file.dataset("value").unwrap();
    assert_eq!(value.read::<i32>().unwrap(), [17]);
    assert_eq!(
        value.attrs().unwrap().get("a"),
        Some(&AttrValue::VarLenAsciiStringArray(vec![
            "removed".into();
            3
        ]))
    );
}

pub(super) fn heap_write(recording: &Recording, parent: u64, target: HeapWrite) -> usize {
    let publication = recording
        .events
        .iter()
        .position(|event| matches!(event, IoEvent::Write { offset: 0, .. }))
        .unwrap();
    let write = recording.events.iter().position(|event| matches!(
        event,
        IoEvent::Write { offset, requested, written, outcome: IoOutcome::Succeeded, .. }
            if *offset == target.offset(parent) && *requested == target.length() && written == requested
    )).unwrap_or_else(|| panic!("no compaction write for heap at {parent}: {:?}", recording.events));
    assert!(publication < write);
    write
}

pub(super) fn parent_range(address: u64) -> Range<usize> {
    let start = usize::try_from(address).unwrap();
    start..start + global_heap::MIN_COLLECTION_SIZE
}

pub(super) fn assert_parents(parents: &[u64], original: &[u8], observed: &[u8], completed: usize) {
    let packed = global_heap::collection(&[Object::new(91, b"retained")], Widths::EIGHT);
    for (index, &address) in parents.iter().enumerate() {
        let range = parent_range(address);
        let mut expected = original[range.clone()].to_vec();
        if index < completed {
            let written = HEADER + RECORD + HEADER;
            expected[..written].copy_from_slice(&packed[..written]);
        }
        assert_eq!(observed[range], expected, "heap parent {index}");
    }
}

pub(super) fn assert_allocated(file: &File, parents: &[u64]) {
    let free = file.reusable_free_sections().unwrap();
    for &address in parents {
        let end = address + global_heap::MIN_COLLECTION_SIZE as u64;
        assert!(free.sections().iter().all(|section| {
            section.end_address().get() <= address || section.address().get() >= end
        }));
    }
}

pub(super) fn assert_io(error: Error, message: &str) {
    let Error::Io(error) = error else {
        panic!("expected an I/O error, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), message);
}

pub(super) const HEADER: usize = 16;
pub(super) const RECORD: usize = 24;
pub(super) const PARTIAL: usize = 2;
