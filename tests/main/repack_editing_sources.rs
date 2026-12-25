use std::fs;
use std::io::{self, ErrorKind, Write};
use std::path::Path;
use std::thread;

use hdf5_pure::ChunkIndex;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::MaxExtent;
use hdf5_pure::RepackOptions;
use hdf5_pure::UserblockSize;
use rstest::rstest;
use tempfile::TempDir;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;

#[rstest]
fn repacks_of_a_chunked_dataset_write_the_same_bytes_from_read_only_and_editing_sources(
    #[values(
        Backend::Edit,
        Backend::PageBufferedEdit,
        Backend::ReadOnly(ReadBackend::Bytes),
        Backend::ReadOnly(ReadBackend::Source)
    )]
    backend: Backend,
    #[values(
        ChunkIndex::ExtensibleArray,
        ChunkIndex::FixedArray,
        ChunkIndex::SingleChunk
    )]
    index: ChunkIndex,
    #[values(false, true)] filtered: bool,
    #[values(0, 512)] userblock: u64,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source_path = directory.path().join("source.h5");
    let expected_path = directory.path().join("expected.h5");
    let output_path = directory.path().join("output.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    let dataset = builder.create_dataset("values").with_data(&VALUES);
    match index {
        ChunkIndex::ExtensibleArray => dataset
            .with_chunks(&[4])
            .with_maxshape(&[MaxExtent::unlimited()]),
        ChunkIndex::FixedArray => dataset.with_chunks(&[4]),
        ChunkIndex::BTreeV1
        | ChunkIndex::SingleChunk
        | ChunkIndex::Implicit
        | ChunkIndex::BTreeV2
        | _ => dataset.with_chunks(&[10]),
    };
    if filtered {
        dataset
            .with_shuffle()
            .with_deflate(DeflateLevel::Six)
            .with_fletcher32();
    }
    builder.write(&source_path).unwrap();
    let source = File::open(&source_path).unwrap();
    let written_index = source.dataset("values").unwrap().chunk_index().unwrap();
    assert_eq!(written_index, Some(index));
    Output::Path.repack(&source, &expected_path).unwrap();
    source.close().unwrap();

    let source = backend.open(&source_path).unwrap();
    output.repack(&source, &output_path).unwrap();
    source.close().unwrap();

    assert_eq!(
        fs::read(&output_path).unwrap(),
        fs::read(&expected_path).unwrap()
    );
    let repacked = File::open(&output_path).unwrap();
    let values = repacked.dataset("values").unwrap().read::<i32>().unwrap();
    assert_eq!(values, VALUES);
}

#[rstest]
fn a_repack_copies_the_chunks_an_editing_session_appended(
    #[values(Backend::Edit, Backend::PageBufferedEdit)] backend: Backend,
    #[values(Output::Path, Output::Writer)] output: Output,
) {
    let directory = TempDir::new().unwrap();
    let source_path = directory.path().join("source.h5");
    let output_path = directory.path().join("output.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&VALUES)
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&source_path).unwrap();

    let source = backend.open(&source_path).unwrap();
    source
        .dataset("values")
        .unwrap()
        .append_staged(|elements| {
            elements.append(&[10i32, 11, 12]);
        })
        .unwrap();
    source.commit().unwrap();
    source
        .dataset("values")
        .unwrap()
        .append(&[13i32, 14])
        .unwrap();
    output.repack(&source, &output_path).unwrap();

    let repacked = File::open(&output_path).unwrap();
    assert_eq!(
        repacked.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..15).collect::<Vec<i32>>()
    );
}

#[rstest]
#[case::append(|file: &File| {
    file.dataset("values").unwrap().append(&[1i32; 4]).unwrap();
})]
#[case::group_creation(|file: &File| {
    file.root().create_group("added").unwrap();
    file.commit().unwrap();
})]
#[case::overwrite(|file: &File| {
    file.dataset("values").unwrap().write(&vec![1i32; ELEMENTS]).unwrap();
    file.commit().unwrap();
})]
#[case::deletion(|file: &File| {
    file.root().delete("values").unwrap();
    file.commit().unwrap();
})]
fn an_edit_from_the_output_writer_fails_the_repack(
    #[case] edit: fn(&File),
    #[values(EditTime::FirstWrite, EditTime::SecondWrite, EditTime::Flush)] time: EditTime,
    #[values(false, true)] on_another_thread: bool,
) {
    let directory = TempDir::new().unwrap();
    let source_path = directory.path().join("source.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&vec![0i32; ELEMENTS])
        .with_chunks(&[ELEMENTS as u64 / 4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&source_path).unwrap();
    let source = session::open_rw(&source_path).unwrap();
    let mut writer = EditingWriter {
        source: &source,
        edit,
        time,
        on_another_thread,
        writes: 0,
        edits: 0,
    };

    let result = hdf5_pure::repack_into(&source, &mut writer, &RepackOptions::new());

    assert_eq!(writer.edits, 1);
    assert!(
        matches!(result, Err(Error::RepackSourceChanged)),
        "{result:?}"
    );
}

#[rstest]
fn an_error_of_an_output_writer_that_edits_the_source_is_returned(
    #[values(false, true)] fails_in_flush: bool,
) {
    let directory = TempDir::new().unwrap();
    let source_path = directory.path().join("source.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&vec![0i32; ELEMENTS]);
    builder.write(&source_path).unwrap();
    let source = session::open_rw(&source_path).unwrap();
    let writer = FailingWriter {
        source: &source,
        fails_in_flush,
        edited: false,
    };

    let err = hdf5_pure::repack_into(&source, writer, &RepackOptions::new()).unwrap_err();

    let Error::Io(err) = &err else {
        panic!("expected Io, got {err:?}");
    };
    assert_eq!(err.kind(), ErrorKind::StorageFull);
    assert_eq!(err.to_string(), "the output device is full");
    assert_eq!(source.root().groups().unwrap(), ["added"]);
}

struct FailingWriter<'a> {
    source: &'a File,
    fails_in_flush: bool,
    edited: bool,
}

impl FailingWriter<'_> {
    fn edit_source_and_fail(&mut self) -> io::Error {
        if !self.edited {
            self.source.root().create_group("added").unwrap();
            self.source.commit().unwrap();
            self.edited = true;
        }
        io::Error::new(ErrorKind::StorageFull, "the output device is full")
    }
}

impl Write for FailingWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.fails_in_flush {
            return Ok(bytes.len());
        }
        Err(self.edit_source_and_fail())
    }

    fn flush(&mut self) -> io::Result<()> {
        Err(self.edit_source_and_fail())
    }
}

struct EditingWriter<'a> {
    source: &'a File,
    edit: fn(&File),
    time: EditTime,
    on_another_thread: bool,
    writes: usize,
    edits: usize,
}

impl EditingWriter<'_> {
    fn edit_source(&mut self) {
        self.edits += 1;
        if self.on_another_thread {
            thread::scope(|scope| scope.spawn(|| (self.edit)(self.source)).join().unwrap());
        } else {
            (self.edit)(self.source);
        }
    }
}

impl Write for EditingWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.writes += 1;
        if matches!(
            (self.time, self.writes),
            (EditTime::FirstWrite, 1) | (EditTime::SecondWrite, 2)
        ) {
            self.edit_source();
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if matches!(self.time, EditTime::Flush) {
            self.edit_source();
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum EditTime {
    FirstWrite,
    Flush,
    SecondWrite,
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    Edit,
    PageBufferedEdit,
    ReadOnly(ReadBackend),
}

impl Backend {
    fn open(self, path: &Path) -> Result<File, Error> {
        match self {
            Self::Edit => session::open_rw(path),
            Self::PageBufferedEdit => File::open_rw_with_options(path, session::page_buffered()),
            Self::ReadOnly(backend) => backend.open(path),
        }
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
            Self::Path => hdf5_pure::repack_to_path(source, path, &options),
            Self::Writer => {
                hdf5_pure::repack_into(source, fs::File::create(path).unwrap(), &options)
            }
        }
    }
}

const VALUES: [i32; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

const ELEMENTS: usize = 16 * 1024;
