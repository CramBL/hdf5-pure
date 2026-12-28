use core::ops::Range;
use std::fs;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MaxExtent;
use rstest::rstest;
use tempfile::TempDir;
use test_util::disk_log;
use test_util::disk_log::IoEvent;

use super::super::REPACK_BUDGET;
use super::super::RepackOptions;
use crate::FileBuilder;
use crate::error::Error;
use crate::file_writer::source::SourceEmissionError;
use crate::reader::File;
use crate::reader::session_observer;

#[rstest]
#[case::append(append_to_chunked)]
#[case::deletion(delete_contiguous)]
#[case::interrupted_append(interrupt_append)]
#[case::interrupted_commit(interrupt_commit)]
#[case::overwrite(overwrite_datasets)]
#[case::replacement_with_fewer_chunks(replace_with_fewer_chunks)]
fn an_edit_during_planning_fails_the_repack_and_keeps_the_existing_output(
    #[case] edit: fn(&File),
    #[values(Position::First, Position::Middle, Position::Last)] position: Position,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source = open_source(directory.path());
    let output_path = directory.path().join("output.h5");
    fs::write(&output_path, EXISTING_CONTENT).unwrap();
    let acquisition = position.within(0..planning_acquisitions(&source));

    let result = repack_with_edit(&source, output, &output_path, acquisition, edit);

    assert!(
        matches!(result, Err(Error::RepackSourceChanged)),
        "{result:?}"
    );
    assert_eq!(fs::read(&output_path).unwrap(), EXISTING_CONTENT);
}

#[rstest]
#[case::append(append_to_chunked)]
#[case::deletion(delete_contiguous)]
#[case::interrupted_append(interrupt_append)]
#[case::interrupted_commit(interrupt_commit)]
#[case::overwrite(overwrite_datasets)]
#[case::replacement_with_fewer_chunks(replace_with_fewer_chunks)]
fn an_edit_during_emission_fails_the_repack(
    #[case] edit: fn(&File),
    #[values(Position::First, Position::Middle, Position::Last)] position: Position,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source = open_source(directory.path());
    let output_path = directory.path().join("output.h5");
    let acquisition = position.within(emission_acquisitions(&source));

    let result = repack_with_edit(&source, output, &output_path, acquisition, edit);

    assert!(
        matches!(result, Err(Error::RepackSourceChanged)),
        "{result:?}"
    );
}

#[test]
fn a_plan_rejects_a_source_dataset_that_lost_chunks_after_its_header_was_written() {
    let directory = TempDir::new().unwrap();
    let source = open_source(directory.path());
    let plan = super::super::stage(&source, &RepackOptions::new(), REPACK_BUDGET).unwrap();
    let editor = source.clone();
    let acquisitions = emission_acquisitions(&source);
    let after_header = acquisitions.len() / 4;

    let (result, _) = session_observer::observe_acquisitions(
        move |current| {
            if current == after_header {
                replace_with_fewer_chunks(&editor);
            }
        },
        || plan.finish_to(Vec::new()),
    );

    let err = result.unwrap_err();
    let SourceEmissionError::Source(Error::Format(FormatError::Internal(reason))) = &err else {
        panic!("expected Internal, got {err:?}");
    };
    assert_eq!(reason, "the source dataset has fewer chunks than planned");
}

#[rstest]
#[case::close_weak(|file: &File| file.clone().close_weak().unwrap())]
#[case::commit_without_staged_edits(|file: &File| file.commit().unwrap())]
#[case::empty_append(|file: &File| {
    file.dataset("chunked").unwrap().append::<i32>(&[]).unwrap();
})]
#[case::failed_commit(|file: &File| {
    file.copy("absent", "copied").unwrap();
    file.commit().unwrap_err();
})]
#[case::rejected_append(|file: &File| {
    file.dataset("chunked").unwrap().append(&[1.0f64]).unwrap_err();
})]
#[case::staged_creation(|file: &File| {
    file.root().create_group("added").unwrap();
})]
#[case::staged_overwrite(|file: &File| {
    file.dataset("contiguous").unwrap().write(&[9i32; 32]).unwrap();
})]
#[case::sync(|file: &File| file.sync().unwrap())]
fn a_call_that_leaves_every_object_unchanged_during_emission_keeps_the_repacked_bytes(
    #[case] call: fn(&File),
    #[values(Position::First, Position::Middle, Position::Last)] position: Position,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source = open_source(directory.path());
    let expected_path = directory.path().join("expected.h5");
    let output_path = directory.path().join("output.h5");
    Output::Path.repack(&source, &expected_path).unwrap();
    let acquisition = position.within(emission_acquisitions(&source));

    repack_with_edit(&source, output, &output_path, acquisition, call).unwrap();

    assert_eq!(
        fs::read(&output_path).unwrap(),
        fs::read(&expected_path).unwrap()
    );
}

#[rstest]
#[case::without_staged_edits(false)]
#[case::with_staged_edits(true)]
fn strong_close_during_emission_fails_repack_and_keeps_object_changes_monotonic(
    #[case] stage_edit: bool,
    #[values(Position::First, Position::Middle, Position::Last)] position: Position,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source = open_source(directory.path());
    let output_path = directory.path().join("output.h5");
    let before = source.object_changes();
    let acquisition = position.within(emission_acquisitions(&source));

    let err = repack_with_edit(
        &source,
        output,
        &output_path,
        acquisition,
        if stage_edit {
            |file: &File| {
                file.dataset("contiguous")
                    .unwrap()
                    .write(&[9i32; 32])
                    .unwrap();
                file.clone().close().unwrap();
            }
        } else {
            |file: &File| file.clone().close().unwrap()
        },
    )
    .unwrap_err();

    let after = source.object_changes();
    if stage_edit {
        assert!(after > before, "expected object_changes to advance");
        assert!(matches!(err, Error::RepackSourceChanged), "{err:?}");
    } else {
        assert_eq!(after, before);
        assert!(
            matches!(&err, Error::FileClosed)
                || matches!(
                    &err,
                    Error::Format(FormatError::Source(message)) if message == "file is closed"
                ),
            "{err:?}"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Output {
    Path,
    Writer,
}

impl Output {
    fn repack(self, source: &File, path: &Path) -> Result<(), Error> {
        let options = RepackOptions::new();
        match self {
            Self::Path => crate::repack_to_path(source, path, &options),
            Self::Writer => {
                let writer = fs::OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .open(path)
                    .unwrap();
                crate::repack_into(source, writer, &options)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Position {
    First,
    Last,
    Middle,
}

impl Position {
    fn within(self, acquisitions: Range<usize>) -> usize {
        match self {
            Self::First => acquisitions.start,
            Self::Last => acquisitions.end - 1,
            Self::Middle => acquisitions.start.midpoint(acquisitions.end),
        }
    }
}

fn open_source(directory: &Path) -> File {
    let path = directory.join("source.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunked")
        .with_data(&[1i32; 32])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .set_attr("version", AttrValue::I64(1));
    builder
        .create_dataset("contiguous")
        .with_data(&[1i32; 32])
        .set_attr("version", AttrValue::I64(1));
    builder.write(&path).unwrap();
    File::open_rw(&path).unwrap()
}

fn planning_acquisitions(source: &File) -> usize {
    session_observer::observe_acquisitions(
        |_| {},
        || super::super::stage(source, &RepackOptions::new(), REPACK_BUDGET).unwrap(),
    )
    .1
}

fn emission_acquisitions(source: &File) -> Range<usize> {
    let ((), acquisitions) = session_observer::observe_acquisitions(
        |_| {},
        || crate::repack_into(source, Vec::new(), &RepackOptions::new()).unwrap(),
    );
    planning_acquisitions(source)..acquisitions
}

fn repack_with_edit(
    source: &File,
    output: Output,
    path: &Path,
    acquisition: usize,
    edit: fn(&File),
) -> Result<(), Error> {
    let editor = source.clone();
    let (result, _) = session_observer::observe_acquisitions(
        move |current| {
            if current == acquisition {
                edit(&editor);
            }
        },
        || output.repack(source, path),
    );
    result
}

fn append_to_chunked(file: &File) {
    file.dataset("chunked").unwrap().append(&[2i32]).unwrap();
}

fn delete_contiguous(file: &File) {
    file.root().delete("contiguous").unwrap();
    file.commit().unwrap();
}

fn interrupt_append(file: &File) {
    let err = fail_first_write_after_superblock(file, |file| {
        file.dataset("chunked").unwrap().append(&[2i32; 4])
    });
    assert!(matches!(err, Error::Io(_)), "{err:?}");
}

fn interrupt_commit(file: &File) {
    let err = fail_first_write_after_superblock(file, |file| {
        file.dataset("contiguous").unwrap().write(&[2i32; 32])?;
        file.commit()
    });
    assert!(matches!(err, Error::CommitInterrupted { .. }), "{err:?}");
}

fn fail_first_write_after_superblock(file: &File, edit: fn(&File) -> Result<(), Error>) -> Error {
    let directory = TempDir::new().unwrap();
    let control = open_source(directory.path());
    disk_log::start();
    edit(&control).unwrap();
    let write_offsets: Vec<u64> = disk_log::finish()
        .events
        .iter()
        .filter_map(|event| match event {
            IoEvent::Write { offset, .. } => Some(*offset),
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } => None,
        })
        .collect();
    let completed_writes = write_offsets
        .iter()
        .rposition(|&offset| offset == 0)
        .map_or(0, |superblock| superblock + 1);

    disk_log::start();
    disk_log::fail_write_after(completed_writes, 1);
    let err = edit(file).unwrap_err();
    disk_log::clear_failures();
    disk_log::finish();
    err
}

fn overwrite_datasets(file: &File) {
    for name in ["chunked", "contiguous"] {
        let mut dataset = file.dataset(name).unwrap();
        dataset.write(&[2i32; 32]).unwrap();
        dataset.set_attr("version", AttrValue::I64(2)).unwrap();
    }
    file.commit().unwrap();
}

fn replace_with_fewer_chunks(file: &File) {
    file.root().delete("chunked").unwrap();
    file.commit().unwrap();
    file.root()
        .create_dataset("chunked", |dataset| {
            dataset
                .with_data(&[3i32; 8])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    file.commit().unwrap();
}

const EXISTING_CONTENT: &[u8] = b"existing content";
