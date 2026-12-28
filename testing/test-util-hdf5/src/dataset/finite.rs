//! Finite-extent chunked dataset fixtures for pure-Rust and native tests.

use std::path::Path;

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::FileBuilder;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_format::__private::FormatWidths;

/// Writes dataset `d` with value 0, chunk length 4, and finite maximum 4.
///
/// Applies `settings` and optionally deflate level 1. The dataset has a Single Chunk index.
///
/// # Panics
///
/// Panics if fixture creation or writing `path` fails.
pub fn write_single_chunk_i32(path: &Path, settings: FileSpaceSettings, filtered: bool) {
    write_finite_chunked_i32(path, settings, filtered, FiniteChunkIndex::Single);
}

/// Writes dataset `d` with value 0, chunk length 4, and the selected finite maximum.
///
/// Applies the supplied file-space policy and optional deflate level 1.
///
/// # Panics
///
/// Panics if fixture creation or writing `path` fails.
pub fn write_finite_chunked_i32(
    path: &Path,
    settings: FileSpaceSettings,
    filtered: bool,
    index: FiniteChunkIndex,
) {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    let dataset = builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    if filtered {
        dataset.with_deflate(DeflateLevel::One);
    }
    builder.write(path).unwrap();
}

/// Writes an empty native dataset `d` with an unallocated Single Chunk reference.
///
/// Uses chunk length 4, finite maximum 4, the supplied file widths, and optional deflate level 1.
/// Releases all native handles before returning.
///
/// # Panics
///
/// Panics if libhdf5 rejects creation, resizing, or closure.
#[cfg(feature = "__libhdf5-1.10")]
pub fn write_native_empty_single_chunk_i32(path: &Path, widths: FormatWidths, filtered: bool) {
    write_native_empty_finite_chunked_i32(path, widths, filtered, FiniteChunkIndex::Single);
}

/// Writes an empty native dataset `d` with the selected unallocated finite index.
///
/// Uses four-element chunks, the supplied widths, and optional deflate level 1. Releases every
/// native handle before returning.
///
/// # Panics
///
/// Panics if libhdf5 rejects creation, resizing, or closure.
#[cfg(feature = "__libhdf5-1.10")]
pub fn write_native_empty_finite_chunked_i32(
    path: &Path,
    widths: FormatWidths,
    filtered: bool,
    index: FiniteChunkIndex,
) {
    let native = crate::native::file::libhdf5_create_v110_with_widths(
        path,
        widths.offsets,
        widths.lengths,
        0,
    );
    let mut builder = native
        .new_dataset_builder()
        .empty_as(crate::native::numeric::ByteOrder::LittleEndian.i32_datatype())
        .shape((4..=usize::try_from(index.maximum()).unwrap(),))
        .chunk((4,));
    if filtered {
        builder = builder.deflate(1);
    }
    let dataset = builder.create("d").unwrap();
    dataset.resize((0,)).unwrap();
    drop(dataset);
    native.close().unwrap();
}

/// The finite index selected by the shared four-element chunk fixtures.
#[derive(Clone, Copy, Debug)]
pub enum FiniteChunkIndex {
    /// A Fixed Array with maximum extent 16.
    Fixed,
    /// A Single Chunk with maximum extent 4.
    Single,
}

impl FiniteChunkIndex {
    /// Returns the maximum extent that selects this index for four-element chunks.
    pub const fn maximum(self) -> u64 {
        match self {
            Self::Fixed => 16,
            Self::Single => 4,
        }
    }
}
