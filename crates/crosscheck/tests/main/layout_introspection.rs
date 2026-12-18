#![cfg(feature = "__libhdf5-1.10")]
//! Reference-C-library interop for the layout / filter introspection API
//! (issue #149). The reference library *writes* datasets in every storage class
//! and chunk-index kind; this crate must classify them identically and — the
//! make-or-break check — the file addresses it reports for each chunk must be
//! absolute and correct, verified by seeking to them in the raw file bytes and
//! decoding.
//!
//! Covers the classes the pure writer cannot itself emit: `Compact` (the pure
//! writer always uses contiguous) and the legacy `BTreeV1` index (the pure
//! writer only emits the v4 array indices), plus unfiltered and filtered v2-B-tree (`BTreeV2`)
//! datasets whose chunks the pure reader enumerates and reads.

use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::DeflateLevel;
use hdf5_pure::FilterId;
use hdf5_pure::FilterParameters;
use hdf5_pure::{Chunk, ChunkIndex, File, FileBuilder, Layout, MaxExtent, MessageType};
use hdf5_pure::{Error, FormatError};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::{FormatWidths, LengthWidth, OffsetWidth};
use libhdf5::Extent;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::file::LibraryVersion;
use rstest::rstest;
use test_util::data_layout;
use test_util_hdf5::dataset;
use test_util_hdf5::file;
use test_util_hdf5::reader::ReadBackend;

use crate::test_util::c_object;

#[rstest]
#[case::single_chunk(dataset::FiniteChunkIndex::Single, ChunkIndex::SingleChunk)]
#[case::fixed_array(dataset::FiniteChunkIndex::Fixed, ChunkIndex::FixedArray)]
fn unallocated_finite_indexes_report_append_capability(
    #[case] fixture: dataset::FiniteChunkIndex,
    #[case] index: ChunkIndex,
    #[values(false, true)] filtered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deferred-capability.h5");
    dataset::write_native_empty_finite_chunked_i32(
        &path,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        filtered,
        fixture,
    );
    let file = File::open_rw(&path).unwrap();
    let mut target = file.dataset("d").unwrap();
    assert_eq!(target.chunk_index().unwrap(), Some(index));
    assert!(index.supports_inplace_append());
    assert_eq!(target.shape().unwrap(), [0]);
    assert_eq!(
        target.maxshape().unwrap(),
        Some(vec![MaxExtent::fixed(fixture.maximum()).unwrap()])
    );
    assert_eq!(target.chunks().unwrap(), vec![]);
    target.append(&[1_i32, 2, 3]).unwrap();
    assert_eq!(target.read::<i32>().unwrap(), [1, 2, 3]);
    assert_eq!(target.shape().unwrap(), [3]);
    drop(target);
    file.close().unwrap();
    let native = file::libhdf5_open(&path);
    let target = native.dataset("d").unwrap();
    assert_eq!(target.read_raw::<i32>().unwrap(), [1, 2, 3]);
    assert_eq!(target.shape(), [3]);
    drop(target);
    native.close().unwrap();
    directory.close().unwrap();
}

#[rstest]
#[case::two_byte_max(65_535, 2)]
#[case::three_byte_min(65_536, 3)]
#[case::above_boundary(65_537, 3)]
#[case::cell_ranger(80_000, 3)]
#[case::larger(131_072, 3)]
fn chunk_dimensions_written_by_pure_are_readable_by_libhdf5(
    #[case] chunk: u64,
    #[case] width: u8,
    #[values(
        ChunkIndex::SingleChunk,
        ChunkIndex::FixedArray,
        ChunkIndex::ExtensibleArray
    )]
    index: ChunkIndex,
) {
    let path = test_util::temp::temp_path("dimensions.h5");
    let len = if index == ChunkIndex::SingleChunk {
        chunk
    } else {
        200_000
    };
    let values: Vec<i32> = (0..i32::try_from(len).unwrap()).collect();
    let wide: Vec<i64> = values.iter().copied().map(i64::from).collect();
    let mut builder = FileBuilder::new();
    let narrow_builder = builder.create_dataset("i32");
    narrow_builder
        .with_data::<i32>(&values)
        .with_chunks(&[chunk]);
    if index == ChunkIndex::ExtensibleArray {
        narrow_builder.with_maxshape(&[MaxExtent::unlimited()]);
    }
    let wide_builder = builder.create_dataset("i64");
    wide_builder.with_data::<i64>(&wide).with_chunks(&[chunk]);
    if index == ChunkIndex::ExtensibleArray {
        wide_builder.with_maxshape(&[MaxExtent::unlimited()]);
    }
    builder.write(&path).unwrap();
    {
        let file = File::open_rw(&path).unwrap();
        file.root()
            .create_dataset("edited", |builder| {
                builder.with_data::<i32>(&values).with_chunks(&[chunk]);
                if index == ChunkIndex::ExtensibleArray {
                    builder.with_maxshape(&[MaxExtent::unlimited()]);
                }
            })
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    let file = libhdf5::File::open(&path).unwrap();
    let narrow_dataset = file.dataset("i32").unwrap();
    let wide_dataset = file.dataset("i64").unwrap();
    let edited = file.dataset("edited").unwrap();
    assert_eq!(narrow_dataset.shape(), vec![usize::try_from(len).unwrap()]);
    assert_eq!(wide_dataset.shape(), narrow_dataset.shape());
    assert_eq!(
        narrow_dataset.chunk(),
        Some(vec![usize::try_from(chunk).unwrap()])
    );
    assert_eq!(wide_dataset.chunk(), narrow_dataset.chunk());
    assert_eq!(edited.chunk(), narrow_dataset.chunk());
    assert_eq!(narrow_dataset.read_raw::<i32>().unwrap(), values);
    assert_eq!(wide_dataset.read_raw::<i64>().unwrap(), wide);
    assert_eq!(edited.read_raw::<i32>().unwrap(), values);
    assert_eq!(chunk_dimension_encoding_length(&file, &path, "i32"), width);
    assert_eq!(chunk_dimension_encoding_length(&file, &path, "i64"), width);
    assert_eq!(
        chunk_dimension_encoding_length(&file, &path, "edited"),
        width
    );
    drop(narrow_dataset);
    drop(wide_dataset);
    drop(edited);
    file.close().unwrap();
    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("i32").unwrap().chunk_index().unwrap(),
        Some(index)
    );
    assert_eq!(
        pure.dataset("edited").unwrap().chunk_index().unwrap(),
        Some(index)
    );
}

#[rstest]
#[case::two_byte_max(65_535, 2)]
#[case::three_byte_min(65_536, 3)]
#[case::above_boundary(65_537, 3)]
#[case::cell_ranger(80_000, 3)]
#[case::larger(131_072, 3)]
fn chunk_dimensions_written_by_libhdf5_are_readable_by_pure(
    #[case] chunk: usize,
    #[case] width: u8,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let path = test_util::temp::temp_path("dimensions.h5");
    let values: Vec<i32> = (0..200_000).collect();
    let wide: Vec<i64> = values.iter().copied().map(i64::from).collect();
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::V110);
        let narrow_dataset = file
            .new_dataset::<i32>()
            .chunk([chunk])
            .shape([Extent::resizable(200_000)])
            .create("i32")
            .unwrap();
        narrow_dataset.write_raw(&values).unwrap();
        let wide_dataset = file
            .new_dataset::<i64>()
            .chunk([chunk])
            .shape([Extent::resizable(200_000)])
            .create("i64")
            .unwrap();
        wide_dataset.write_raw(&wide).unwrap();
        drop(narrow_dataset);
        drop(wide_dataset);
        file.close().unwrap();
    }
    {
        let file = libhdf5::File::open(&path).unwrap();
        assert_eq!(chunk_dimension_encoding_length(&file, &path, "i32"), width);
        assert_eq!(chunk_dimension_encoding_length(&file, &path, "i64"), width);
        file.close().unwrap();
    }
    let file = backend.open(&path).unwrap();
    let narrow_dataset = file.dataset("i32").unwrap();
    let wide_dataset = file.dataset("i64").unwrap();
    let chunk = u64::try_from(chunk).unwrap();
    assert_eq!(narrow_dataset.shape().unwrap(), vec![200_000]);
    assert_eq!(wide_dataset.shape().unwrap(), vec![200_000]);
    assert_eq!(narrow_dataset.chunk_shape().unwrap(), Some(vec![chunk]));
    assert_eq!(wide_dataset.chunk_shape().unwrap(), Some(vec![chunk]));
    assert_eq!(
        narrow_dataset.chunk_index().unwrap(),
        Some(ChunkIndex::ExtensibleArray)
    );
    assert_eq!(narrow_dataset.read::<i32>().unwrap(), values);
    assert_eq!(wide_dataset.read::<i64>().unwrap(), wide);
}

fn chunk_dimension_encoding_length(file: &libhdf5::File, path: &Path, name: &str) -> u8 {
    let header = c_object::header_address(file, name);
    let image = std::fs::read(path).unwrap();
    let parsed = hdf5_pure_metadata::__private::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        usize::try_from(header).unwrap(),
        FormatWidths::EIGHT,
    )
    .unwrap();
    let message = parsed
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    assert_eq!(message.data[0], data_layout::VERSION_FOUR);
    assert_eq!(message.data[1], data_layout::CHUNKED_CLASS);
    message.data[4]
}

/// A reference-library file whose datasets are created under the given libver
/// bounds. `V18/V18` forces the classic (v1 B-tree) chunked format; `V110/latest`
/// enables the v4 indices (single-chunk, fixed array, extensible array, v2 B-tree).
fn c_file(path: &std::path::Path, low: LibraryVersion, high: LibraryVersion) -> libhdf5::File {
    libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(low, high))
        .create(path)
        .unwrap()
}

/// Decode the raw (unfiltered) i32 bytes a chunk occupies, read straight from the
/// file at the address the pure reader reported. Proves the address is an
/// absolute file offset and `storage_size` is exact.
fn chunk_i32_at(path: &std::path::Path, chunk: &Chunk) -> Vec<i32> {
    let bytes = std::fs::read(path).unwrap();
    let start = chunk.address().get() as usize;
    let end = start + chunk.storage_size() as usize;
    bytes[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

// ---- storage classes --------------------------------------------------------

#[test]
fn c_contiguous_classifies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("contig.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file.new_dataset::<i32>().shape((6,)).create("d").unwrap();
        ds.write(&[0i32, 1, 2, 3, 4, 5]).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    match ds.layout().unwrap() {
        Layout::Contiguous { storage, size } => {
            assert_eq!(size, 6 * 4);
            assert!(matches!(
                storage,
                hdf5_pure::ContiguousStorage::Allocated(a) if a.get() != 0
            ));
        }
        other => panic!("expected contiguous, got {other:?}"),
    }
    assert_eq!(ds.chunk_index().unwrap(), None);
    let error = ds.chunks().unwrap_err();
    let Error::Format(FormatError::ChunkedReadError(reason)) = error else {
        panic!("expected ChunkedReadError, got {error:?}");
    };
    assert_eq!(reason, "chunk enumeration requires a chunked dataset");
}

#[test]
fn c_compact_classifies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compact.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .layout(CLayout::Compact)
            .shape((4,))
            .create("d")
            .unwrap();
        ds.write(&[10i32, 20, 30, 40]).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.layout().unwrap(), Layout::Compact { size: 4 * 4 });
    assert_eq!(ds.chunk_index().unwrap(), None);
    let error = ds.chunks().unwrap_err();
    let Error::Format(FormatError::ChunkedReadError(reason)) = error else {
        panic!("expected ChunkedReadError, got {error:?}");
    };
    assert_eq!(reason, "chunk enumeration requires a chunked dataset");
    // The data still round-trips.
    assert_eq!(ds.read::<i32>().unwrap(), vec![10, 20, 30, 40]);
}

// ---- v4 chunk indices -------------------------------------------------------

#[test]
#[cfg(target_endian = "little")]
fn c_single_chunk_classifies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .chunk((8,))
            .shape((8,)) // one chunk covers the fixed dataset
            .create("d")
            .unwrap();
        ds.write(&(0..8).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::SingleChunk));
    let chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunk_i32_at(&path, &chunks[0]), (0..8).collect::<Vec<_>>());
}

#[test]
#[cfg(target_endian = "little")]
fn c_fixed_array_addresses_are_absolute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .chunk((4,))
            .shape((8,)) // fixed shape, 2 chunks -> fixed array
            .create("d")
            .unwrap();
        ds.write(&(0..8).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::FixedArray));

    let mut chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 2);
    chunks.sort_by_key(|c| c.offset().to_vec());
    assert_eq!(chunks[0].offset(), &[0]);
    assert_eq!(chunks[1].offset(), &[4]);
    // Seek to each reported address in the raw file and decode: proves the
    // addresses are absolute file offsets and storage_size is exact.
    assert_eq!(chunk_i32_at(&path, &chunks[0]), vec![0, 1, 2, 3]);
    assert_eq!(chunk_i32_at(&path, &chunks[1]), vec![4, 5, 6, 7]);
}

#[test]
#[cfg(target_endian = "little")]
fn c_extensible_array_supports_append() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ea.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .chunk((4,))
            .shape((Extent::resizable(8),)) // one unlimited dim -> extensible array
            .create("d")
            .unwrap();
        ds.write(&(0..8).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    let index = ds.chunk_index().unwrap().unwrap();
    assert_eq!(index, ChunkIndex::ExtensibleArray);
    assert!(index.supports_inplace_append());

    let mut chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 2);
    chunks.sort_by_key(|c| c.offset().to_vec());
    assert_eq!(chunk_i32_at(&path, &chunks[0]), vec![0, 1, 2, 3]);
    assert_eq!(chunk_i32_at(&path, &chunks[1]), vec![4, 5, 6, 7]);
}

// ---- legacy v1 B-tree -------------------------------------------------------

#[test]
#[cfg(target_endian = "little")]
fn c_legacy_btree_v1_classifies_and_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v1.h5");
    {
        // The 1.8 format uses a v1 B-tree for every chunked dataset.
        let file = c_file(&path, LibraryVersion::V18, LibraryVersion::V18);
        let ds = file
            .new_dataset::<i32>()
            .chunk((4,))
            .shape((8,))
            .create("d")
            .unwrap();
        ds.write(&(0..8).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::BTreeV1));
    assert!(!ChunkIndex::BTreeV1.supports_inplace_append());

    let mut chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 2);
    chunks.sort_by_key(|c| c.offset().to_vec());
    assert_eq!(chunk_i32_at(&path, &chunks[0]), vec![0, 1, 2, 3]);
    assert_eq!(chunk_i32_at(&path, &chunks[1]), vec![4, 5, 6, 7]);
    // Pure whole-dataset read agrees with the reference library.
    assert_eq!(
        ds.read::<i32>().unwrap(),
        dataset::read_libhdf5::<i32>(&path, "d")
    );
}

// ---- filters ----------------------------------------------------------------

#[test]
fn c_shuffle_then_deflate_pipeline() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("filters.h5");
    {
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .shuffle()
            .deflate(6)
            .chunk((16,))
            .shape((64,))
            .create("d")
            .unwrap();
        ds.write(&(0..64).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();

    let pipeline = ds.filter_pipeline().unwrap();
    let ids: Vec<FilterId> = pipeline.iter().map(|flt| flt.id()).collect();
    assert_eq!(
        ids,
        vec![FilterId::Shuffle, FilterId::Deflate],
        "shuffle (2) then deflate (1), in write order"
    );
    assert_eq!(
        ds.filters().unwrap(),
        vec![FilterId::Shuffle, FilterId::Deflate]
    );

    let shuffle = pipeline
        .iter()
        .find(|flt| flt.id() == FilterId::Shuffle)
        .unwrap();
    let deflate = pipeline
        .iter()
        .find(|flt| flt.id() == FilterId::Deflate)
        .unwrap();
    assert_eq!(
        deflate.parameters(),
        FilterParameters::Deflate(DeflateLevel::Six)
    );
    assert_eq!(
        shuffle.parameters(),
        FilterParameters::Shuffle(NonZeroU32::new(4).unwrap())
    );
    assert_eq!(deflate.client_data(), vec![6], "deflate level");
    assert_eq!(shuffle.client_data(), vec![4], "shuffle element size (i32)");
    assert_eq!(
        u32::from(shuffle.flags()),
        libhdf5_sys::h5z::H5Z_FLAG_OPTIONAL
    );
    assert_eq!(
        u32::from(deflate.flags()),
        libhdf5_sys::h5z::H5Z_FLAG_OPTIONAL
    );
    // The reference wrapper records filters as OPTIONAL (filter-flags bit 0),
    // "the same way h5py does it", so a reader may skip one it lacks. Our
    // `is_optional` reflects that faithfully — unlike the pure writer, which
    // writes them mandatory (see the pure `deflate_pipeline_details` test).
    assert!(
        shuffle.is_optional() && deflate.is_optional(),
        "h5py/metno mark filters optional"
    );
    for c in ds.chunks().unwrap() {
        assert_eq!(c.filter_mask().raw_bits(), 0);
    }
}

// ---- v2 B-tree ---------------------------------------------------------------

#[test]
#[cfg(target_endian = "little")]
fn c_btree_v2_unfiltered_enumerates_multi_level_tree() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v2.h5");
    let values = (0..24 * 24).collect::<Vec<i32>>();
    {
        // Two unlimited dimensions select a v2 B-tree chunk index. The 144 chunks exceed one
        // 2-KiB type-10 leaf, so the reference library writes internal nodes as well.
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .chunk((2, 2))
            .shape((Extent::resizable(24), Extent::resizable(24)))
            .create("d")
            .unwrap();
        ds.write_raw(&values).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::BTreeV2));
    assert!(matches!(
        ds.layout().unwrap(),
        Layout::Chunked {
            index: ChunkIndex::BTreeV2,
            ..
        }
    ));

    let mut chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 144);
    chunks.sort_by_key(|chunk| chunk.offset().to_vec());
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk.storage_size() == 16 && chunk.filter_mask().raw_bits() == 0)
    );
    assert_eq!(chunks[0].offset(), &[0, 0]);
    assert_eq!(chunk_i32_at(&path, &chunks[0]), vec![0, 1, 24, 25]);
    assert_eq!(chunks[143].offset(), &[22, 22]);
    assert_eq!(chunk_i32_at(&path, &chunks[143]), vec![550, 551, 574, 575]);
    assert_eq!(
        ds.read::<i32>().unwrap(),
        dataset::read_libhdf5::<i32>(&path, "d")
    );
}

#[test]
fn c_btree_v2_filtered_reads_type_11_records() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v2_filtered.h5");
    let values = vec![7i32; 40 * 40];
    {
        // The filtered v2 B-tree uses client type 11. One hundred records are enough to force
        // internal nodes with the reference library's 2-KiB B-tree node size.
        let file = c_file(&path, LibraryVersion::V110, LibraryVersion::latest());
        let ds = file
            .new_dataset::<i32>()
            .chunk((4, 4))
            .deflate(6)
            .shape((Extent::resizable(40), Extent::resizable(40)))
            .create("d")
            .unwrap();
        ds.write_raw(&values).unwrap();
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::BTreeV2));
    let chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 100);
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk.filter_mask().raw_bits() == 0)
    );
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk.storage_size() > 0 && chunk.storage_size() < 4 * 4 * 4)
    );
    assert_eq!(ds.read::<i32>().unwrap(), values);
    assert_eq!(
        ds.read::<i32>().unwrap(),
        dataset::read_libhdf5::<i32>(&path, "d")
    );
}
