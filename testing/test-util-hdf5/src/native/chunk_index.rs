use std::path::Path;

use hdf5_pure_engine::ChunkIndex;
use libhdf5::Extent;
use libhdf5::H5Type;
use libhdf5::dataset::AllocTime;

use crate::native::file;

/// Writes `values` as the dataset `d` of a new file, configured for libhdf5 to select `index`.
///
/// # Panics
///
/// Panics if the file cannot be created, written or closed.
pub fn write_indexed_chunks<T: H5Type>(
    path: &Path,
    index: ChunkIndex,
    shape: [usize; 2],
    chunk: [usize; 2],
    filtered: bool,
    values: &[T],
) {
    let file = if index == ChunkIndex::BTreeV1 {
        file::libhdf5_create_earliest(path)
    } else {
        file::libhdf5_create_v110(path)
    };
    let builder = file.new_dataset::<T>();
    let builder = match index {
        ChunkIndex::BTreeV2 => builder.chunk(chunk).shape(shape.map(Extent::resizable)),
        ChunkIndex::ExtensibleArray => builder
            .chunk(chunk)
            .shape([Extent::resizable(shape[0]), Extent::fixed(shape[1])]),
        ChunkIndex::Implicit => builder
            .chunk(chunk)
            .alloc_time(Some(AllocTime::Early))
            .shape(shape),
        ChunkIndex::SingleChunk => builder.chunk(shape).shape(shape),
        ChunkIndex::BTreeV1 | ChunkIndex::FixedArray | _ => builder.chunk(chunk).shape(shape),
    };
    let builder = if filtered {
        builder.deflate(6)
    } else {
        builder
    };
    let dataset = builder.create("d").unwrap();
    dataset.write_raw(values).unwrap();
    drop(dataset);
    file.close().unwrap();
}
