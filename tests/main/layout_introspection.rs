//! Pure-Rust tests for the public chunk-layout and filter introspection API
//! (issue #149): `Dataset::layout`, `chunk_index`, `chunks`, and
//! `filter_pipeline`, plus the `ChunkIndex::supports_inplace_append` helper.
//!
//! The pure writer emits *contiguous* (never compact) storage for unchunked
//! data and picks the chunk index from the shape: unlimited maxshape ->
//! extensible array, a single chunk -> single-chunk, otherwise fixed array. The
//! `Compact` and legacy `BTreeV1` variants are exercised against
//! reference-C-library files in `crates/crosscheck/tests/main/layout_introspection.rs`.

use hdf5_pure::DatasetCreateProperties;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::FilterDisposition;
use hdf5_pure::FilterId;
use hdf5_pure::FormatError;
use hdf5_pure::PartialEdgeFiltering;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    Chunk, ChunkIndex, ContiguousStorage, Dataset, File, FileBuilder, Filter, Layout, MaxExtent,
};

#[rstest::rstest]
#[case::btree_v1(ChunkIndex::BTreeV1, false)]
#[case::single_chunk(ChunkIndex::SingleChunk, true)]
#[case::implicit(ChunkIndex::Implicit, false)]
#[case::fixed_array(ChunkIndex::FixedArray, true)]
#[case::extensible_array(ChunkIndex::ExtensibleArray, true)]
#[case::btree_v2(ChunkIndex::BTreeV2, false)]
fn index_kind_reports_inplace_append_capability(
    #[case] index: ChunkIndex,
    #[case] supported: bool,
) {
    assert_eq!(index.supports_inplace_append(), supported);
}

#[rstest::rstest]
#[case::single_chunk(ChunkIndex::SingleChunk, MaxExtent::fixed(4).unwrap(), false)]
#[case::fixed_array(ChunkIndex::FixedArray, MaxExtent::fixed(8).unwrap(), false)]
#[case::extensible_array(ChunkIndex::ExtensibleArray, MaxExtent::unlimited(), false)]
#[case::unallocated_fixed_array(ChunkIndex::FixedArray, MaxExtent::fixed(8).unwrap(), true)]
#[case::unallocated_extensible_array(ChunkIndex::ExtensibleArray, MaxExtent::unlimited(), true)]
fn capable_indexes_append_within_the_maximum(
    #[case] index: ChunkIndex,
    #[case] maximum: MaxExtent,
    #[case] unallocated: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("capability.h5");
    let mut builder = FileBuilder::new();
    let target = builder.create_dataset("d");
    if unallocated {
        target.with_unallocated_storage_for::<i32>(&[0]);
    } else {
        target.with_data::<i32>(&[1]);
    }
    target.with_chunks(&[4]).with_maxshape(&[maximum]);
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let mut target = file.dataset("d").unwrap();
    assert_eq!(target.chunk_index().unwrap(), Some(index));
    assert!(index.supports_inplace_append());
    assert_eq!(target.maxshape().unwrap(), Some(vec![maximum]));
    assert_eq!(target.chunks().unwrap().is_empty(), unallocated);
    target.append(&[2_i32, 3]).unwrap();
    let expected = if unallocated {
        vec![2, 3]
    } else {
        vec![1, 2, 3]
    };
    assert_eq!(target.read::<i32>().unwrap(), expected);
    assert_eq!(target.shape().unwrap(), [expected.len() as u64]);
    if !maximum.is_unlimited() {
        let error = target.append(&[4_i32; 8]).unwrap_err();
        let Error::AppendInPlaceUnsupported(reason) = error else {
            panic!("expected AppendInPlaceUnsupported, got {error:?}");
        };
        assert_eq!(
            reason,
            "append exceeds the dataset's maximum first dimension"
        );
        assert_eq!(target.read::<i32>().unwrap(), expected);
        assert_eq!(target.shape().unwrap(), [expected.len() as u64]);
    }
    drop(target);
    file.close().unwrap();
    directory.close().unwrap();
}

#[rstest::rstest]
#[case::two_byte_max(65_535)]
#[case::three_byte_min(65_536)]
#[case::cell_ranger(80_000)]
#[case::larger(131_072)]
fn chunk_dimensions_at_and_above_the_two_byte_limit_preserve_values(#[case] chunk: u64) {
    let values: Vec<i32> = (0..200_000).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&values)
        .with_chunks(&[chunk])
        .with_maxshape(&[MaxExtent::unlimited()]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.shape().unwrap(), vec![200_000]);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![chunk]));
    assert_eq!(dataset.read::<i32>().unwrap(), values);
}

fn open(f: &File, name: &str) -> Dataset {
    f.dataset(name).unwrap()
}

/// Chunk offsets returned by `chunks()`, sorted for order-independent asserts.
fn sorted_offsets(ds: &Dataset) -> Vec<Vec<u64>> {
    let mut offs: Vec<Vec<u64>> = ds
        .chunks()
        .unwrap()
        .into_iter()
        .map(|c| c.offset().to_vec())
        .collect();
    offs.sort();
    offs
}

// ---- contiguous -------------------------------------------------------------

#[test]
fn contiguous_fixed_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("contig.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..12).collect::<Vec<_>>())
            .with_shape(&[12]);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    match ds.layout().unwrap() {
        Layout::Contiguous { storage, size } => {
            assert_eq!(size, 12 * 4, "12 i32 elements");
            assert!(
                matches!(storage, ContiguousStorage::Allocated(a) if a.get() != 0),
                "allocated address"
            );
        }
        other => panic!("expected contiguous, got {other:?}"),
    }
    assert!(!ds.is_chunked());
    assert_eq!(ds.chunk_index().unwrap(), None);
    let error = ds.chunks().unwrap_err();
    assert!(
        matches!(&error, Error::Format(FormatError::ChunkedReadError(reason)) if reason == "chunk enumeration requires a chunked dataset"),
        "{error:?}"
    );
    assert!(ds.filter_pipeline().unwrap().is_empty());
    assert!(ds.filters().unwrap().is_empty());
}

// ---- chunked index kinds ----------------------------------------------------

#[test]
fn chunked_single_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("single.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_chunks(&[8]); // one chunk covers the whole dataset
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    assert_eq!(
        ds.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![8],
            index: ChunkIndex::SingleChunk,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert_eq!(ds.chunk_index().unwrap(), Some(ChunkIndex::SingleChunk));
    assert!(ChunkIndex::SingleChunk.supports_inplace_append());

    let chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].offset(), &[0]);
    assert_eq!(
        chunks[0].storage_size(),
        8 * 4,
        "unfiltered chunk byte size"
    );
    assert_eq!(chunks[0].filter_mask().raw_bits(), 0);
    assert!(chunks[0].address().get() != 0);
    drop(ds);
    f.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn chunked_fixed_array() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("fixed.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_chunks(&[4]); // 2 chunks, fixed shape -> fixed array
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    assert_eq!(
        ds.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert!(ChunkIndex::FixedArray.supports_inplace_append());

    let chunks = ds.chunks().unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(sorted_offsets(&ds), vec![vec![0], vec![4]]);
    for c in &chunks {
        assert_eq!(c.storage_size(), 4 * 4);
        assert_eq!(c.filter_mask().raw_bits(), 0);
        assert!(c.address().get() != 0);
    }
    // Distinct chunk addresses.
    assert_ne!(chunks[0].address(), chunks[1].address());
    drop(ds);
    f.close().unwrap();
    dir.close().unwrap();
}

/// The oracle is the file's own bytes: an address left in the stored frame
/// points 512 bytes short of the chunk, at plausible data.
#[test]
fn chunk_addresses_of_a_userblock_file_are_absolute() {
    const USERBLOCK: u64 = 512;
    const CHUNK_ELEMS: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("userblock.h5");
    let values: Vec<i32> = (0..8).collect();
    {
        let mut b = FileBuilder::new();
        b.with_userblock(UserblockSize::try_from(USERBLOCK).unwrap());
        b.create_dataset("d")
            .with_data::<i32>(&values)
            .with_shape(&[values.len() as u64])
            .with_chunks(&[CHUNK_ELEMS as u64]);
        b.write(&p).unwrap();
    }
    let bytes = std::fs::read(&p).unwrap();

    let f = File::open(&p).unwrap();
    let chunks = open(&f, "d").chunks().unwrap();

    assert_eq!(chunks.len(), 2);
    for c in &chunks {
        assert!(
            c.address().get() >= USERBLOCK,
            "a chunk cannot lie inside the userblock: {c:?}"
        );
        let start = usize::try_from(c.address().get()).unwrap();
        let stored: Vec<i32> = bytes[start..start + usize::try_from(c.storage_size()).unwrap()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let first = usize::try_from(c.offset()[0]).unwrap();
        assert_eq!(
            stored,
            values[first..first + CHUNK_ELEMS],
            "the bytes at the reported address are the chunk's own: {c:?}"
        );
    }
}

#[test]
fn chunked_extensible_array_supports_append() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("ea.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_maxshape(&[MaxExtent::unlimited()]) // unlimited -> extensible array
            .with_chunks(&[4]);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    let index = ds.chunk_index().unwrap().unwrap();
    assert_eq!(index, ChunkIndex::ExtensibleArray);
    assert!(
        index.supports_inplace_append(),
        "extensible array is the appendable index"
    );
    assert!(matches!(
        ds.layout().unwrap(),
        Layout::Chunked {
            index: ChunkIndex::ExtensibleArray,
            ..
        }
    ));
    assert_eq!(ds.chunks().unwrap().len(), 2);
}

// ---- filters ----------------------------------------------------------------

#[test]
fn deflate_pipeline_details() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("deflate.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..8).collect::<Vec<_>>())
            .with_shape(&[8])
            .with_chunks(&[4])
            .with_deflate(DeflateLevel::Six);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    let pipeline = ds.filter_pipeline().unwrap();
    assert_eq!(pipeline.len(), 1);
    let deflate = &pipeline[0];
    assert_eq!(deflate.id(), FilterId::Deflate, "deflate filter id");
    assert_eq!(deflate.client_data(), vec![6], "compression level");
    assert!(!deflate.is_optional());
    assert_eq!(
        ds.filters().unwrap(),
        vec![FilterId::Deflate],
        "lightweight id list agrees"
    );

    for c in ds.chunks().unwrap() {
        assert!(c.storage_size() > 0);
        assert_eq!(
            c.filter_mask().raw_bits(),
            0,
            "all filters applied to every chunk"
        );
    }
}

#[test]
fn shuffle_then_deflate_pipeline_order() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("shuffle_deflate.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..64).collect::<Vec<_>>())
            .with_shape(&[64])
            .with_chunks(&[16])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    let ids: Vec<FilterId> = ds
        .filter_pipeline()
        .unwrap()
        .iter()
        .map(Filter::id)
        .collect();
    assert_eq!(
        ids,
        vec![FilterId::Shuffle, FilterId::Deflate],
        "shuffle (2) then deflate (1), in write order"
    );
    assert_eq!(
        ds.filters().unwrap(),
        vec![FilterId::Shuffle, FilterId::Deflate]
    );
    for flt in ds.filter_pipeline().unwrap() {
        assert!(!flt.is_optional());
    }
}

// ---- unallocated + invariants ----------------------------------------------

#[test]
fn unallocated_extensible_has_no_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("empty_ea.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&[]) // empty
            .with_shape(&[0])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[8]);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    // Still classified as a chunked/extensible dataset...
    assert!(matches!(
        ds.layout().unwrap(),
        Layout::Chunked {
            index: ChunkIndex::ExtensibleArray,
            ..
        }
    ));
    // ...but no storage is allocated, so no chunks (Ok, not Err).
    assert_eq!(ds.chunks().unwrap(), vec![]);
}

#[test]
fn layout_chunk_shape_agrees_with_chunk_shape_accessor() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("agree.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..20).collect::<Vec<_>>())
            .with_shape(&[20])
            .with_chunks(&[6]);
        b.write(&p).unwrap();
    }

    let f = File::open(&p).unwrap();
    let ds = open(&f, "d");

    let Layout::Chunked { chunk_shape, .. } = ds.layout().unwrap() else {
        panic!("expected chunked");
    };
    assert_eq!(Some(chunk_shape), ds.chunk_shape().unwrap());
    assert!(ds.is_chunked());
}

#[test]
fn chunks_retain_their_own_pipeline_after_the_dataset_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pipelines.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("first")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_shuffle()
        .with_fletcher32();
    builder
        .create_dataset("second")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .with_deflate(DeflateLevel::Six)
        .with_fletcher32();
    builder.write(&path).unwrap();
    let (first, second) = {
        let file = File::open(&path).unwrap();
        (
            file.dataset("first").unwrap().chunks().unwrap(),
            file.dataset("second").unwrap().chunks().unwrap(),
        )
    };
    let first_view = first[0].filters();
    let second_view = second[0].filters();
    assert_eq!(
        first_view
            .dispositions()
            .map(|(filter, _)| filter.id())
            .collect::<Vec<_>>(),
        [FilterId::Shuffle, FilterId::Fletcher32]
    );
    assert_eq!(
        second_view
            .dispositions()
            .map(|(filter, _)| filter.id())
            .collect::<Vec<_>>(),
        [FilterId::Deflate, FilterId::Fletcher32]
    );
    assert!(
        first_view
            .dispositions()
            .all(|(_, state)| state == FilterDisposition::Applied)
    );
    assert_eq!(first_view.filter(2), None);
}

#[test]
fn contiguous_unallocated_dataset_reports_unallocated_storage() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_unallocated_storage_for::<i32>(&[6]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::Unallocated,
            size: 24,
        }
    );
    assert!(!dataset.is_chunked());
    assert_eq!(dataset.chunk_shape().unwrap(), None);
    assert_eq!(dataset.chunk_index().unwrap(), None);
}

#[test]
fn contiguous_external_storage_dataset_reports_external_storage() {
    use test_util::data_layout;
    use test_util::dataspace;
    use test_util::datatype;
    use test_util::image::Image;
    use test_util::link_message::HardLink;
    use test_util::object_header::v2::Header;
    use test_util::object_header::{Message, MessageType};
    use test_util::superblock::v2::Superblock;
    use test_util::widths::Widths;

    let mut image = Image::starting_with(&[0; 64]);
    let shape = dataspace::v2(
        1,
        dataspace::Flags::NONE,
        dataspace::Kind::SIMPLE,
        &[4],
        None,
    );
    let mut external_body = vec![1, 0, 0, 0];
    external_body.extend_from_slice(&0_u16.to_le_bytes());
    external_body.extend_from_slice(&0_u16.to_le_bytes());
    external_body.extend_from_slice(&u64::MAX.to_le_bytes());
    let dataset = image.append(
        &Header::new()
            .messages([
                Message::new(MessageType::DATASPACE, &shape),
                Message::new(MessageType::DATATYPE, &datatype::f64_le()),
                Message::new(
                    MessageType::DATA_LAYOUT,
                    &data_layout::contiguous(u64::MAX, 32),
                ),
                Message::new(MessageType::EXTERNAL_DATA_FILES, &external_body),
            ])
            .build(),
    );
    let root = image.append(
        &Header::new()
            .message(Message::new(
                MessageType::LINK,
                &HardLink::new("d", dataset as u64).build(Widths::EIGHT),
            ))
            .build(),
    );
    image.place(
        0,
        &Superblock::new(Widths::EIGHT)
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );

    let file = File::from_bytes(image.build()).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::External,
            size: 32,
        }
    );
    assert_eq!(dataset.chunk_shape().unwrap(), None);
    assert_eq!(dataset.chunk_index().unwrap(), None);
}

#[rstest::rstest]
#[case::apply(PartialEdgeFiltering::Apply)]
#[case::skip(PartialEdgeFiltering::Skip)]
fn chunked_layout_reports_partial_edge_filtering(#[case] filtering: PartialEdgeFiltering) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[1, 2, 3, 4, 5])
        .with_create_properties(
            DatasetCreateProperties::new()
                .with_chunks(&[4])
                .with_deflate(DeflateLevel::Six)
                .with_partial_edge_filtering(filtering),
        );
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: filtering,
        }
    );
}

#[test]
fn staged_datasets_report_consistent_layout_chunk_shape_and_chunk_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_layout.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_dataset("contiguous", |b| {
            b.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    file.root()
        .create_dataset("single", |b| {
            b.with_data::<i32>(&[1, 2, 3]).with_chunks(&[4]);
        })
        .unwrap();
    file.root()
        .create_dataset("fixed_skip", |b| {
            b.with_data::<i32>(&[1, 2, 3, 4, 5]).with_create_properties(
                DatasetCreateProperties::new()
                    .with_chunks(&[4])
                    .with_deflate(DeflateLevel::Six)
                    .with_partial_edge_filtering(PartialEdgeFiltering::Skip),
            );
        })
        .unwrap();
    file.root()
        .create_dataset("extensible", |b| {
            b.with_data::<i32>(&[1, 2])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    file.root()
        .create_dataset("unallocated_chunked", |b| {
            b.with_unallocated_storage_for::<i32>(&[4])
                .with_chunks(&[4]);
        })
        .unwrap();

    let contiguous = file.dataset("contiguous").unwrap();
    assert!(!contiguous.is_chunked());
    assert_eq!(contiguous.chunk_shape().unwrap(), None);
    assert_eq!(contiguous.chunk_index().unwrap(), None);
    assert_eq!(
        contiguous.layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::Unallocated,
            size: 12,
        }
    );

    let single = file.dataset("single").unwrap();
    assert!(single.is_chunked());
    assert_eq!(single.chunk_shape().unwrap(), Some(vec![4]));
    assert_eq!(single.chunk_index().unwrap(), Some(ChunkIndex::SingleChunk));
    assert_eq!(
        single.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::SingleChunk,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );

    let fixed_skip = file.dataset("fixed_skip").unwrap();
    assert!(fixed_skip.is_chunked());
    assert_eq!(fixed_skip.chunk_shape().unwrap(), Some(vec![4]));
    assert_eq!(
        fixed_skip.chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    assert_eq!(
        fixed_skip.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: PartialEdgeFiltering::Skip,
        }
    );

    let extensible = file.dataset("extensible").unwrap();
    assert!(extensible.is_chunked());
    assert_eq!(extensible.chunk_shape().unwrap(), Some(vec![4]));
    assert_eq!(
        extensible.chunk_index().unwrap(),
        Some(ChunkIndex::ExtensibleArray)
    );
    assert_eq!(
        extensible.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::ExtensibleArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );

    let unallocated_chunked = file.dataset("unallocated_chunked").unwrap();
    assert!(unallocated_chunked.is_chunked());
    assert_eq!(unallocated_chunked.chunk_shape().unwrap(), Some(vec![4]));
    assert_eq!(
        unallocated_chunked.chunk_index().unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    assert_eq!(
        unallocated_chunked.layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );

    drop((
        contiguous,
        single,
        fixed_skip,
        extensible,
        unallocated_chunked,
    ));
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert!(matches!(
        reopened.dataset("contiguous").unwrap().layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::Allocated(_),
            size: 12,
        }
    ));
    assert_eq!(
        reopened.dataset("single").unwrap().layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::SingleChunk,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert_eq!(
        reopened.dataset("fixed_skip").unwrap().layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: PartialEdgeFiltering::Skip,
        }
    );
    assert_eq!(
        reopened.dataset("extensible").unwrap().layout().unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::ExtensibleArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    assert_eq!(
        reopened
            .dataset("unallocated_chunked")
            .unwrap()
            .layout()
            .unwrap(),
        Layout::Chunked {
            chunk_shape: vec![4],
            index: ChunkIndex::FixedArray,
            partial_edge_filtering: PartialEdgeFiltering::Apply,
        }
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn chunk_getters_and_filter_view_cover_inline_and_five_dimensional_datasets() {
    let mut builder = FileBuilder::new();
    let values_5d: Vec<i32> = (0..32).collect();
    builder
        .create_dataset("d2")
        .with_data::<i32>(&[1, 2, 3, 4, 5, 6, 7, 8])
        .with_shape(&[2, 4])
        .with_chunks(&[1, 2])
        .with_deflate(DeflateLevel::Six);
    builder
        .create_dataset("d5")
        .with_data::<i32>(&values_5d)
        .with_shape(&[2, 2, 2, 2, 2])
        .with_chunks(&[1, 2, 2, 2, 2])
        .with_deflate(DeflateLevel::Six);

    let file = File::from_bytes(builder.finish().unwrap()).unwrap();

    let mut chunks_2d = file.dataset("d2").unwrap().chunks().unwrap();
    chunks_2d.sort_by(|a, b| a.offset().cmp(b.offset()));
    assert_eq!(
        chunks_2d.iter().map(Chunk::offset).collect::<Vec<_>>(),
        vec![&[0, 0][..], &[0, 2], &[1, 0], &[1, 2]]
    );
    assert_eq!(chunks_2d[0].filters(), chunks_2d[1].filters());
    assert!(!chunks_2d[0].filters().bypasses_pipeline());
    assert_eq!(chunks_2d[0].filters().uninterpreted_bits(), 0);
    let (filter, disposition) = chunks_2d[0].filters().filter(0).unwrap();
    assert_eq!(filter.id(), FilterId::Deflate);
    assert_eq!(disposition, FilterDisposition::Applied);

    let mut chunks_5d = file.dataset("d5").unwrap().chunks().unwrap();
    chunks_5d.sort_by(|a, b| a.offset().cmp(b.offset()));
    assert_eq!(chunks_5d.len(), 2);
    assert_eq!(chunks_5d[0].offset(), &[0, 0, 0, 0, 0]);
    assert_eq!(chunks_5d[1].offset(), &[1, 0, 0, 0, 0]);
    assert_ne!(chunks_5d[0].address(), chunks_5d[1].address());
    assert!(chunks_5d[0].storage_size() > 0);
    assert_eq!(chunks_5d[0].filter_mask().raw_bits(), 0);
    assert_eq!(chunks_5d[0].filters(), chunks_5d[1].filters());
    assert_eq!(
        file.dataset("d5").unwrap().read::<i32>().unwrap(),
        values_5d
    );
}
