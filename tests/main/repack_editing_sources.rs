use std::fs;
use std::path::Path;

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
        _ => dataset.with_chunks(&[10]),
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
