//! Whole chunks decoded independently of the file.

use hdf5_pure::DatasetCreateProperties;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::PartialEdgeFiltering;
use hdf5_pure::ScaleOffset;
use rstest::rstest;

const SHAPE: [u64; 2] = [3, 5];
const CHUNK: [u64; 2] = [2, 3];
const CHUNK_BYTES: usize = 24;
const FILL: i32 = -37;

#[derive(Clone, Copy)]
enum Pipeline {
    Unfiltered,
    Deflate,
    Shuffle,
    Fletcher32,
    Lzf,
    ScaleOffset,
    ShuffleDeflateFletcher32,
}

#[rstest]
fn every_chunk_decodes_to_its_elements_and_edge_fill(
    #[values(
        Pipeline::Unfiltered,
        Pipeline::Deflate,
        Pipeline::Shuffle,
        Pipeline::Fletcher32,
        Pipeline::Lzf,
        Pipeline::ScaleOffset,
        Pipeline::ShuffleDeflateFletcher32
    )]
    pipeline: Pipeline,
    #[values(PartialEdgeFiltering::Apply, PartialEdgeFiltering::Skip)] edges: PartialEdgeFiltering,
) {
    let image = image(pipeline, edges);
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("d").unwrap();
    let reads = dataset.chunk_reads().unwrap();
    assert_eq!(reads.len(), 4);
    for read in reads {
        let chunk = read.chunk().clone();
        let stored = read.read().unwrap();
        assert_eq!(stored.chunk(), &chunk);
        assert_eq!(stored.decode().unwrap(), expected(chunk.offset()));
    }
    assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 0);
}

#[test]
fn a_worker_decodes_an_unfiltered_edge_after_the_file_closes() {
    let stored = {
        let mut relocated = vec![0; 512];
        relocated.extend(image(Pipeline::Deflate, PartialEdgeFiltering::Skip));
        let file = File::from_bytes(relocated).unwrap();
        let dataset = file.dataset("d").unwrap();
        let edge = dataset
            .chunk_reads()
            .unwrap()
            .find(|read| read.chunk().offset() == [2, 3])
            .unwrap();
        assert!(edge.chunk().filters().bypasses_pipeline());
        edge.read().unwrap()
    };
    let bytes = std::thread::spawn(move || stored.decode())
        .join()
        .unwrap()
        .unwrap();
    assert_eq!(bytes, expected(&[2, 3]));
}

#[test]
fn a_damaged_checksum_fails_only_when_decoded() {
    let mut image = image(Pipeline::Fletcher32, PartialEdgeFiltering::Apply);
    let file = File::from_bytes(image.clone()).unwrap();
    let chunk = &file.dataset("d").unwrap().chunks().unwrap()[0];
    let start = usize::try_from(chunk.address().get()).unwrap() + CHUNK_BYTES;
    let checksum = u32::from_le_bytes(image[start..start + 4].try_into().unwrap());
    image[start] ^= 1;
    let file = File::from_bytes(image).unwrap();
    let dataset = file.dataset("d").unwrap();
    let stored = dataset
        .chunk_reads()
        .unwrap()
        .next()
        .unwrap()
        .read()
        .unwrap();
    let error = stored.decode().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::Fletcher32Mismatch {
            expected: checksum ^ 1,
            computed: checksum,
        }
    );
}

#[test]
fn a_contiguous_dataset_rejects_chunk_reads() {
    let file = File::from_bytes(image(Pipeline::Unfiltered, PartialEdgeFiltering::Apply)).unwrap();
    let contiguous = file.dataset("contiguous").unwrap();
    let Err(error) = contiguous.chunk_reads() else {
        panic!("expected chunked storage to be required");
    };
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(
        error,
        FormatError::ChunkedReadError("expected chunked layout".into())
    );
}

fn values() -> Vec<i32> {
    (0..15).map(|index| index * 37 - 100).collect()
}

fn image(pipeline: Pipeline, edges: PartialEdgeFiltering) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.create_dataset("contiguous").with_data(&[7_i32, 9]);
    let dataset = builder.create_dataset("d");
    dataset
        .with_data(&values())
        .with_shape(&SHAPE)
        .with_create_properties(DatasetCreateProperties::new().with_partial_edge_filtering(edges))
        .with_chunks(&CHUNK)
        .with_fill_value(FILL);
    match pipeline {
        Pipeline::Unfiltered => {}
        Pipeline::Deflate => {
            dataset.with_deflate(DeflateLevel::Six);
        }
        Pipeline::Shuffle => {
            dataset.with_shuffle();
        }
        Pipeline::Fletcher32 => {
            dataset.with_fletcher32();
        }
        Pipeline::Lzf => {
            dataset.with_lzf();
        }
        Pipeline::ScaleOffset => {
            dataset.with_scale_offset(ScaleOffset::Integer(0));
        }
        Pipeline::ShuffleDeflateFletcher32 => {
            dataset
                .with_shuffle()
                .with_deflate(DeflateLevel::Six)
                .with_fletcher32();
        }
    }
    builder.finish().unwrap()
}

/// Returns the elements of the whole chunk at `offset`: the input inside the dataset extent and
/// the fill value past it.
fn expected(offset: &[u64]) -> Vec<u8> {
    let values = values();
    let mut elements = Vec::with_capacity(CHUNK_BYTES);
    for row in offset[0]..offset[0] + CHUNK[0] {
        for column in offset[1]..offset[1] + CHUNK[1] {
            let value = if row < SHAPE[0] && column < SHAPE[1] {
                values[usize::try_from(row * SHAPE[1] + column).unwrap()]
            } else {
                FILL
            };
            elements.extend_from_slice(&value.to_le_bytes());
        }
    }
    elements
}
