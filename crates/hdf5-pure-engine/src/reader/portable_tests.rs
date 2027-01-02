use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::FixedAscii;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::DataLayout;
use rstest::rstest;

use super::sync::Shared;
#[cfg(feature = "std")]
use super::{Attribute, Dataset, DatasetAccessProperties, Group, Object};
use super::{File, FileAccessProperties};
use crate::LinkPhaseChange;
use crate::chunk_cache::ChunkCacheConfig;
use crate::creation_order::CreationOrder;
use crate::edit::{PersistedFreeSpacePolicy, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_create_properties::FileCreateProperties;
use crate::image::InMemoryBackend;
use crate::layout_info::{Filter, FilterParameters};
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::writer::FileBuilder;

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
#[case::source_cached(OpenMode::SourceCached)]
fn from_bytes_and_from_source_read_groups_datasets_typed_elements_and_attributes(
    #[case] mode: OpenMode,
) {
    let bytes = sample_image();
    assert!(super::is_hdf5_bytes(&bytes));

    let file = open_image(bytes, mode).unwrap();
    let root = file.root();
    assert_eq!(root.groups().unwrap(), vec!["sensors"]);
    assert_eq!(root.datasets().unwrap(), vec!["tags", "chunks"]);
    assert_eq!(
        super::attrs_map(root.attrs().unwrap()),
        BTreeMap::from([
            (
                String::from("title"),
                AttrValue::String(String::from("portable"))
            ),
            (String::from("version"), AttrValue::I64(2)),
        ])
    );

    let sensors = file.group("sensors").unwrap();
    assert_eq!(
        super::attrs_map(sensors.attrs().unwrap()),
        BTreeMap::from([(String::from("count"), AttrValue::I32(2))])
    );

    let readings = file.dataset("sensors/readings").unwrap();
    assert_eq!(readings.read::<f64>().unwrap(), vec![1.5, 2.5, 3.5]);
    assert_eq!(readings.fill_value::<f64>().unwrap(), Some(-1.0));
    assert_eq!(
        super::attrs_map(readings.attrs().unwrap()),
        BTreeMap::from([(String::from("unit"), AttrValue::String(String::from("m/s")))])
    );

    let tags = file.dataset("tags").unwrap();
    assert_eq!(
        tags.read::<FixedAscii<4>>().unwrap(),
        vec![
            FixedAscii::<4>::new("ab").unwrap(),
            FixedAscii::<4>::new("xyz").unwrap(),
        ]
    );

    let chunks = file.dataset("chunks").unwrap();
    assert_eq!(chunks.read::<i32>().unwrap(), vec![10, 20, 30, 40, 50, 60]);

    if matches!(mode, OpenMode::SourceCached) {
        let stats = file.metadata_cache_stats().unwrap();
        assert!(stats.reads() > 0);
    } else {
        assert!(file.metadata_cache_stats().is_none());
    }
}

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
fn invalid_inputs_and_wrong_object_kinds_return_exact_errors(#[case] mode: OpenMode) {
    let invalid = b"not an hdf5 file".to_vec();
    assert!(!super::is_hdf5_bytes(&invalid));
    let signature_err = open_image(invalid, mode).unwrap_err();
    assert!(
        matches!(signature_err, Error::Format(FormatError::SignatureNotFound)),
        "{signature_err:?}"
    );

    let valid = sample_image();
    let truncated_len = valid.len() - 1;
    let truncated_err = open_image(valid[..truncated_len].to_vec(), mode).unwrap_err();
    let Error::Format(FormatError::TruncatedFile {
        expected_eof,
        actual_len,
    }) = truncated_err
    else {
        panic!("expected TruncatedFile, got {truncated_err:?}");
    };
    assert_eq!(expected_eof, valid.len() as u64);
    assert_eq!(actual_len, truncated_len as u64);

    let file = open_image(valid, mode).unwrap();

    let missing_dataset = file.dataset("missing").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = missing_dataset else {
        panic!("expected PathNotFound, got {missing_dataset:?}");
    };
    assert_eq!(path, "missing");

    let missing_group = file.group("missing").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = missing_group else {
        panic!("expected PathNotFound, got {missing_group:?}");
    };
    assert_eq!(path, "missing");

    let not_dataset = file.dataset("sensors").unwrap_err();
    let Error::NotADataset(path) = not_dataset else {
        panic!("expected NotADataset, got {not_dataset:?}");
    };
    assert_eq!(path, "sensors");

    let not_group = file.group("chunks").unwrap_err();
    let Error::NotAGroup(path) = not_group else {
        panic!("expected NotAGroup, got {not_group:?}");
    };
    assert_eq!(path, "chunks");
}

#[test]
fn editing_session_advances_revisions_refreshes_handle_caches_and_seals_on_close() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("samples")
        .with_data(&[1_i32, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    let group = builder.create_group("grp");
    group.create_dataset("values").with_data(&[10_i32, 20]);
    let initial = builder.finish().unwrap();

    let engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let file = File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap();

    let mut samples = file.dataset("samples").unwrap();
    let samples_clone = samples.clone();
    let grp = file.group("grp").unwrap();
    let values = file.dataset("grp/values").unwrap();

    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);

    samples.append(&[5_i32, 6]).unwrap();
    assert_eq!(file.inner.content_revision(), 1);
    assert_eq!(file.inner.address_revision(), 0);
    assert_eq!(samples.read::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(samples_clone.read::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);

    let mut appender = samples.buffered_appender().unwrap();
    appender.append(&[7_i32, 8, 9, 10]).unwrap();
    assert_eq!(appender.buffered_elements(), 2);
    appender.finish().unwrap();
    assert_eq!(
        samples_clone.read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );

    let before_relocate_content = file.inner.content_revision();
    let before_relocate_addr = file.inner.address_revision();
    grp.create_dataset("added", |dataset| {
        dataset.with_data(&[42_i32, 43]);
    })
    .unwrap();
    file.commit().unwrap();
    assert!(file.inner.content_revision() > before_relocate_content);
    assert!(file.inner.address_revision() > before_relocate_addr);
    assert_eq!(grp.datasets().unwrap(), vec!["values", "added"]);
    assert_eq!(
        file.dataset("grp/added").unwrap().read::<i32>().unwrap(),
        vec![42, 43]
    );
    assert_eq!(values.read::<i32>().unwrap(), vec![10, 20]);

    let surviving = file.clone();
    file.close_weak().unwrap();

    let err = surviving.commit().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = surviving.sync().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = grp.create_group("after_close").unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = samples.append(&[10_i32]).unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = samples.buffered_appender().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    assert_eq!(
        samples.read::<i32>().unwrap(),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
    assert_eq!(values.read::<i32>().unwrap(), vec![10, 20]);

    surviving.close().unwrap();
    let err = samples.read::<i32>().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = values.read::<i32>().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
}

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
#[case::source_cached(OpenMode::SourceCached)]
fn strong_and_weak_close_behave_consistently_across_portable_backends(#[case] mode: OpenMode) {
    let bytes = sample_image();
    let expected_size = bytes.len() as u64;
    let file = open_image(bytes, mode).unwrap();
    let surviving = file.clone();
    let chunks = file.dataset("chunks").unwrap();

    assert_eq!(chunks.read::<i32>().unwrap(), vec![10, 20, 30, 40, 50, 60]);
    assert!(chunks.chunk_cache_stats().cached_chunks() > 0);
    let chunk_source = file.raw_chunk_source().unwrap();
    assert_eq!(chunk_source.address_map(), file.address_map());

    file.close_weak().unwrap();
    assert_eq!(chunks.read::<i32>().unwrap(), vec![10, 20, 30, 40, 50, 60]);
    assert_eq!(surviving.file_size(), expected_size);
    let err = surviving.clone().close_weak().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    surviving.clone().close().unwrap();
    assert_eq!(surviving.file_size(), expected_size);
    assert_eq!(surviving.metadata_cache_stats(), None);
    let err = surviving.raw_chunk_source().err().unwrap();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = surviving.clone().close().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = surviving.close_weak().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = chunks.shape().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = chunks.read::<i32>().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let stats = chunks.chunk_cache_stats();
    assert!(!stats.index_loaded());
    assert_eq!(stats.cached_chunks(), 0);
    assert_eq!(stats.cached_bytes(), 0);
}

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
fn immutable_read_only_cached_whole_reads_skip_backend_lock_and_reject_strong_close(
    #[case] mode: OpenMode,
) {
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    let file = open_image(builder.finish().unwrap(), mode).unwrap();
    let dataset = file.dataset("chunks").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let warm_stats = dataset.chunk_cache_stats();
    assert_eq!(warm_stats.hits(), 0);
    assert_eq!(warm_stats.misses(), 3);
    assert_eq!(warm_stats.cached_chunks(), 3);
    dataset.reset_chunk_cache_stats();

    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        let after_decoded = dataset.chunk_cache_stats();
        assert_eq!(after_decoded.hits(), 3);
        assert_eq!(after_decoded.misses(), 0);
        assert_eq!(after_decoded.evictions(), 0);
        assert_eq!(after_decoded.rejections(), 0);

        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
        let after_raw = dataset.chunk_cache_stats();
        assert_eq!(after_raw.hits(), 6);
        assert_eq!(after_raw.misses(), 0);
        assert_eq!(after_raw.evictions(), 0);
        assert_eq!(after_raw.rejections(), 0);
    });

    file.clone().close_weak().unwrap();
    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        assert_eq!(dataset.read_raw().unwrap(), expected_raw);
    });
    assert_eq!(dataset.chunk_cache_stats().hits(), 12);

    file.close().unwrap();
    let decoded_err = dataset.read::<i32>().unwrap_err();
    assert!(matches!(decoded_err, Error::FileClosed), "{decoded_err:?}");
    let raw_err = dataset.read_raw().unwrap_err();
    assert!(matches!(raw_err, Error::FileClosed), "{raw_err:?}");
    assert_eq!(dataset.chunk_cache_stats().hits(), 12);
}

#[rstest]
#[case::bytes(MetadataOpenMode::Bytes)]
#[case::source_uncached(MetadataOpenMode::SourceUncached)]
#[case::edit(MetadataOpenMode::Edit)]
fn warm_inline_metadata_queries_skip_backend_lock_and_return_file_closed_after_strong_close(
    #[case] mode: MetadataOpenMode,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&[1_i32, 2, 3, 4, 5, 6])
        .with_chunks(&[3]);
    let bytes = builder.finish().unwrap();
    let file = match mode {
        MetadataOpenMode::Bytes => File::from_bytes(bytes).unwrap(),
        MetadataOpenMode::Edit => {
            let engine = WriteEngine::open_storage(
                InMemoryBackend::from_vec(bytes),
                MetadataCacheConfig::default(),
                PersistedFreeSpacePolicy::Strict,
            )
            .unwrap();
            File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap()
        }
        MetadataOpenMode::SourceUncached => File::from_source(BytesSource::new(bytes)).unwrap(),
    };
    let dataset = file.dataset("chunks").unwrap();

    let expected_datatype = dataset.datatype().unwrap();
    let expected_shape = dataset.shape().unwrap();
    let expected_layout = dataset.data_layout().unwrap();
    assert_eq!(expected_datatype, Datatype::i32());
    assert_eq!(expected_shape, vec![6]);
    let DataLayout::Chunked {
        chunk_dimensions, ..
    } = &expected_layout
    else {
        panic!("expected chunked layout, got {expected_layout:?}");
    };
    assert_eq!(chunk_dimensions.as_slice(), &[3, 4]);

    file.inner.backend.write_with(|_| {
        assert_eq!(dataset.datatype().unwrap(), expected_datatype);
        assert_eq!(dataset.shape().unwrap(), expected_shape);
        assert_eq!(dataset.data_layout().unwrap(), expected_layout);
    });

    file.close().unwrap();
    let datatype_err = dataset.datatype().unwrap_err();
    assert!(
        matches!(datatype_err, Error::FileClosed),
        "{datatype_err:?}"
    );
    let shape_err = dataset.shape().unwrap_err();
    assert!(matches!(shape_err, Error::FileClosed), "{shape_err:?}");
    let layout_err = dataset.data_layout().unwrap_err();
    assert!(matches!(layout_err, Error::FileClosed), "{layout_err:?}");
}

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
fn immutable_read_only_miss_fallbacks_preserve_values_and_chunk_cache_stats(
    #[case] mode: OpenMode,
) {
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    builder.create_dataset("contiguous").with_data(&expected);
    let image = builder.finish().unwrap();

    let open_with = |cache: ChunkCacheConfig| {
        let properties = FileAccessProperties::new().with_chunk_cache(cache);
        match mode {
            OpenMode::Bytes => File::from_bytes_with_options(image.clone(), properties).unwrap(),
            OpenMode::SourceUncached => {
                File::from_source_with_options(BytesSource::new(image.clone()), properties).unwrap()
            }
            OpenMode::SourceCached => File::from_source_with_options(
                BytesSource::new(image.clone()),
                properties.with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
            )
            .unwrap(),
        }
    };

    let partial_file = open_with(ChunkCacheConfig::new().with_max_slots(1));
    let partial = partial_file.dataset("chunks").unwrap();
    assert_eq!(partial.shape().unwrap(), [12]);
    assert_eq!(partial.read::<i32>().unwrap(), expected);
    let first = partial.chunk_cache_stats();
    assert_eq!(
        (
            first.hits(),
            first.misses(),
            first.evictions(),
            first.rejections(),
            first.cached_chunks(),
        ),
        (0, 3, 0, 2, 1)
    );
    partial.reset_chunk_cache_stats();
    assert_eq!(partial.read::<i32>().unwrap(), expected);
    let second = partial.chunk_cache_stats();
    assert_eq!(
        (
            second.hits(),
            second.misses(),
            second.evictions(),
            second.rejections(),
        ),
        (1, 2, 0, 2)
    );
    partial.reset_chunk_cache_stats();
    assert_eq!(partial.read_raw().unwrap(), expected_raw);
    let raw_stats = partial.chunk_cache_stats();
    assert_eq!(
        (
            raw_stats.hits(),
            raw_stats.misses(),
            raw_stats.evictions(),
            raw_stats.rejections(),
        ),
        (1, 2, 0, 2)
    );

    let disabled_file = open_with(ChunkCacheConfig::disabled());
    let disabled = disabled_file.dataset("chunks").unwrap();
    assert_eq!(disabled.read::<i32>().unwrap(), expected);
    disabled.reset_chunk_cache_stats();
    assert_eq!(disabled.read::<i32>().unwrap(), expected);
    let disabled_decoded = disabled.chunk_cache_stats();
    assert_eq!(
        (
            disabled_decoded.hits(),
            disabled_decoded.misses(),
            disabled_decoded.evictions(),
            disabled_decoded.rejections(),
            disabled_decoded.oversize_chunks(),
        ),
        (0, 3, 0, 0, 0)
    );
    disabled.reset_chunk_cache_stats();
    assert_eq!(disabled.read_raw().unwrap(), expected_raw);
    let disabled_raw = disabled.chunk_cache_stats();
    assert_eq!(
        (
            disabled_raw.hits(),
            disabled_raw.misses(),
            disabled_raw.evictions(),
            disabled_raw.rejections(),
            disabled_raw.oversize_chunks(),
        ),
        (0, 3, 0, 0, 0)
    );

    let oversize_file = open_with(ChunkCacheConfig::new().with_max_bytes(4));
    let oversize = oversize_file.dataset("chunks").unwrap();
    assert_eq!(oversize.read::<i32>().unwrap(), expected);
    oversize.reset_chunk_cache_stats();
    assert_eq!(oversize.read::<i32>().unwrap(), expected);
    let oversize_decoded = oversize.chunk_cache_stats();
    assert_eq!(
        (
            oversize_decoded.hits(),
            oversize_decoded.misses(),
            oversize_decoded.oversize_chunks(),
        ),
        (0, 0, 3)
    );
    oversize.reset_chunk_cache_stats();
    assert_eq!(oversize.read_raw().unwrap(), expected_raw);
    let oversize_raw = oversize.chunk_cache_stats();
    assert_eq!(
        (
            oversize_raw.hits(),
            oversize_raw.misses(),
            oversize_raw.oversize_chunks(),
        ),
        (0, 0, 3)
    );

    let contiguous = partial_file.dataset("contiguous").unwrap();
    assert_eq!(contiguous.read::<i32>().unwrap(), expected);
    assert_eq!(contiguous.read::<i32>().unwrap(), expected);
    assert_eq!(contiguous.read_raw().unwrap(), expected_raw);
}

#[rstest]
#[case::disabled(ChunkCacheConfig::disabled(), false, 0, 0, 3)]
#[case::index_disabled(ChunkCacheConfig::new().with_index_cache(false), false, 3, 3, 0)]
#[case::zero_max_bytes(ChunkCacheConfig::new().with_max_bytes(0), true, 0, 0, 3)]
#[case::zero_max_slots(ChunkCacheConfig::new().with_max_slots(0), true, 0, 0, 3)]
fn immutable_read_only_disabled_chunk_cache_fallbacks_preserve_stats_and_reject_strong_close(
    #[case] cache: ChunkCacheConfig,
    #[case] index_loaded: bool,
    #[case] cached_chunks: usize,
    #[case] hits: u64,
    #[case] misses: u64,
    #[values(OpenMode::Bytes, OpenMode::SourceUncached)] mode: OpenMode,
) {
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunks")
        .with_data(&expected)
        .with_chunks(&[4]);
    let image = builder.finish().unwrap();
    let properties = FileAccessProperties::new().with_chunk_cache(cache);
    let file = match mode {
        OpenMode::Bytes => File::from_bytes_with_options(image, properties).unwrap(),
        OpenMode::SourceUncached => {
            File::from_source_with_options(BytesSource::new(image), properties).unwrap()
        }
        OpenMode::SourceCached => File::from_source_with_options(
            BytesSource::new(image),
            properties.with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
        )
        .unwrap(),
    };
    let dataset = file.dataset("chunks").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    dataset.reset_chunk_cache_stats();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    let decoded_stats = dataset.chunk_cache_stats();
    assert_eq!(
        (
            decoded_stats.index_loaded(),
            decoded_stats.cached_chunks(),
            decoded_stats.hits(),
            decoded_stats.misses(),
            decoded_stats.evictions(),
            decoded_stats.rejections(),
            decoded_stats.oversize_chunks(),
        ),
        (index_loaded, cached_chunks, hits, misses, 0, 0, 0)
    );

    dataset.reset_chunk_cache_stats();
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);
    let raw_stats = dataset.chunk_cache_stats();
    assert_eq!(
        (
            raw_stats.index_loaded(),
            raw_stats.cached_chunks(),
            raw_stats.hits(),
            raw_stats.misses(),
            raw_stats.evictions(),
            raw_stats.rejections(),
            raw_stats.oversize_chunks(),
        ),
        (index_loaded, cached_chunks, hits, misses, 0, 0, 0)
    );

    file.clone().close_weak().unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);

    file.close().unwrap();
    let decoded_err = dataset.read::<i32>().unwrap_err();
    assert!(matches!(decoded_err, Error::FileClosed), "{decoded_err:?}");
    let raw_err = dataset.read_raw().unwrap_err();
    assert!(matches!(raw_err, Error::FileClosed), "{raw_err:?}");
}

#[rstest]
#[case::bytes(OpenMode::Bytes)]
#[case::source_uncached(OpenMode::SourceUncached)]
fn immutable_read_only_contiguous_fallback_preserves_values_through_weak_close_and_rejects_strong_close(
    #[case] mode: OpenMode,
) {
    let expected: Vec<i32> = (0..12).collect();
    let expected_raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut builder = FileBuilder::new();
    builder.create_dataset("contiguous").with_data(&expected);
    let file = open_image(builder.finish().unwrap(), mode).unwrap();
    let dataset = file.dataset("contiguous").unwrap();

    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);

    file.clone().close_weak().unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(dataset.read_raw().unwrap(), expected_raw);

    file.close().unwrap();
    let decoded_err = dataset.read::<i32>().unwrap_err();
    assert!(matches!(decoded_err, Error::FileClosed), "{decoded_err:?}");
    let raw_err = dataset.read_raw().unwrap_err();
    assert!(matches!(raw_err, Error::FileClosed), "{raw_err:?}");
}

#[test]
fn dataset_is_chunked_reports_chunked_storage_for_stored_and_staged_datasets() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("contiguous").with_data(&[1_i32, 2]);
    builder
        .create_dataset("chunked")
        .with_data(&[1_i32, 2, 3, 4])
        .with_chunks(&[2]);
    let engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(builder.finish().unwrap()),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let file = File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap();

    assert!(!file.dataset("contiguous").unwrap().is_chunked());
    assert!(file.dataset("chunked").unwrap().is_chunked());

    let staged_contiguous = file
        .root()
        .create_dataset("staged_contiguous", |dataset| {
            dataset.with_data(&[5_i32, 6]);
        })
        .unwrap();
    let staged_chunked = file
        .root()
        .create_dataset("staged_chunked", |dataset| {
            dataset.with_data(&[5_i32, 6, 7, 8]).with_chunks(&[2]);
        })
        .unwrap();
    assert!(!staged_contiguous.is_chunked());
    assert!(staged_chunked.is_chunked());
}

#[test]
fn dataset_filter_pipeline_returns_stored_and_staged_filters_in_order() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("unfiltered")
        .with_data(&[1_u32, 2])
        .with_chunks(&[2]);
    builder
        .create_dataset("filtered")
        .with_data(&[1_u32, 2, 3, 4])
        .with_chunks(&[2])
        .with_shuffle()
        .with_fletcher32();
    let engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(builder.finish().unwrap()),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let file = File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap();

    assert_eq!(
        file.dataset("unfiltered")
            .unwrap()
            .filter_pipeline()
            .unwrap(),
        Vec::<Filter>::new()
    );

    let stored = file.dataset("filtered").unwrap().filter_pipeline().unwrap();
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].id(), FilterId::Shuffle);
    assert_eq!(
        stored[0].parameters(),
        FilterParameters::Shuffle(NonZeroU32::new(4).unwrap())
    );
    assert_eq!(stored[0].client_data(), &[4]);
    assert_eq!(stored[1].id(), FilterId::Fletcher32);
    assert_eq!(stored[1].parameters(), FilterParameters::Fletcher32);
    assert_eq!(stored[1].client_data(), &[]);

    let staged_dataset = file
        .root()
        .create_dataset("staged_filtered", |dataset| {
            dataset
                .with_data(&[1_u32, 2, 3, 4])
                .with_chunks(&[2])
                .with_shuffle()
                .with_fletcher32();
        })
        .unwrap();
    let staged = staged_dataset.filter_pipeline().unwrap();
    assert_eq!(staged.len(), 2);
    assert_eq!(staged[0].id(), FilterId::Shuffle);
    assert_eq!(
        staged[0].parameters(),
        FilterParameters::Shuffle(NonZeroU32::new(4).unwrap())
    );
    assert_eq!(staged[0].recorded_name(), None);
    assert_eq!(staged[0].client_data(), &[]);
    assert_eq!(staged[1].id(), FilterId::Fletcher32);
    assert_eq!(staged[1].parameters(), FilterParameters::Fletcher32);
    assert_eq!(staged[1].recorded_name(), None);
    assert_eq!(staged[1].client_data(), &[]);

    file.commit().unwrap();
    assert_eq!(staged_dataset.filter_pipeline().unwrap(), stored);
}

#[rstest]
#[case::bytes(MetadataOpenMode::Bytes)]
#[case::source_uncached(MetadataOpenMode::SourceUncached)]
#[case::edit(MetadataOpenMode::Edit)]
fn file_create_properties_round_trips_and_rejects_closed_handle_in_no_std(
    #[case] mode: MetadataOpenMode,
) {
    let expected = FileCreateProperties::new()
        .with_offset_width(OffsetWidth::Four)
        .with_length_width(LengthWidth::Two)
        .with_userblock(UserblockSize::MIN)
        .with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(16)
                .with_page_size(FileSpacePageSize::try_from(8192).unwrap())
                .build(),
        )
        .with_root_group_link_phase_change(LinkPhaseChange::from_constants::<12, 4>())
        .with_root_group_link_creation_order(CreationOrder::Indexed);

    let mut builder = FileBuilder::new();
    builder.with_create_properties(expected);
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    let bytes = builder.finish().unwrap();

    let file = match mode {
        MetadataOpenMode::Bytes => File::from_bytes(bytes).unwrap(),
        MetadataOpenMode::SourceUncached => File::from_source(BytesSource::new(bytes)).unwrap(),
        MetadataOpenMode::Edit => {
            let engine = WriteEngine::open_storage(
                InMemoryBackend::from_vec(bytes),
                MetadataCacheConfig::default(),
                PersistedFreeSpacePolicy::Strict,
            )
            .unwrap();
            File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap()
        }
    };

    let read = file.create_properties().unwrap();
    assert_eq!(read, expected);

    let mut rebuilt = FileBuilder::new();
    rebuilt.with_create_properties(read);
    rebuilt
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    let reopened = File::from_bytes(rebuilt.finish().unwrap()).unwrap();
    assert_eq!(reopened.create_properties().unwrap(), read);

    let closed_handle = file.clone();
    file.close().unwrap();
    let closed_err = closed_handle.create_properties().unwrap_err();
    assert!(matches!(closed_err, Error::FileClosed), "{closed_err:?}");
}

#[test]
fn committed_revision_tracks_only_committed_layout_changes() {
    let mut source_builder = FileBuilder::new();
    source_builder
        .create_dataset("copied_src")
        .with_data(&[99_i32]);
    let copy_source = File::from_bytes(source_builder.finish().unwrap()).unwrap();

    let mut builder = FileBuilder::new();
    builder.set_attr("existing", AttrValue::I32(1));
    builder
        .create_dataset("log")
        .with_data(&[1_i32, 2])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.create_dataset("plain").with_data(&[10_i32, 20]);
    builder
        .create_dataset("staged_append")
        .with_data(&[3_i32, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.create_group("doomed");
    let initial = builder.finish().unwrap();

    let engine = WriteEngine::open_storage(
        InMemoryBackend::from_vec(initial),
        MetadataCacheConfig::default(),
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    let file = File::from_test_edit_session(engine, FileAccessProperties::new()).unwrap();
    let root = file.root();
    let mut log = file.dataset("log").unwrap();
    let mut plain = file.dataset("plain").unwrap();
    let mut staged_append = file.dataset("staged_append").unwrap();

    assert_eq!(file.inner.committed_revision(), 0);

    root.set_attr("staged_attr", AttrValue::I32(2)).unwrap();
    root.remove_attr("existing").unwrap();
    root.create_group("new_group").unwrap();
    root.create_dataset("new_ds", |ds| {
        ds.with_data(&[7_i32]);
    })
    .unwrap();
    root.delete("doomed").unwrap();
    plain.write(&[30_i32, 40]).unwrap();
    plain
        .write_staged(|ds| {
            ds.with_data(&[50_i32, 60]);
        })
        .unwrap();
    staged_append
        .append_staged(|append| {
            append.append(&[5_i32, 6]);
        })
        .unwrap();
    file.copy("plain", "plain_copy").unwrap();
    file.copy_from(&copy_source, "copied_src", "from_other")
        .unwrap();
    assert_eq!(file.inner.committed_revision(), 0);
    assert!(file.inner.address_revision() > 0);
    assert!(file.inner.content_revision() > 0);

    file.discard_staged_edits().unwrap();
    assert_eq!(file.inner.committed_revision(), 0);

    file.sync().unwrap();
    assert_eq!(file.inner.committed_revision(), 0);

    let before_append_content = file.inner.content_revision();
    log.append(&[3_i32, 4]).unwrap();
    assert_eq!(file.inner.content_revision(), before_append_content + 1);
    assert_eq!(file.inner.committed_revision(), 0);

    root.set_attr("committed_attr", AttrValue::I32(9)).unwrap();
    assert_eq!(file.inner.committed_revision(), 0);
    file.commit().unwrap();
    assert_eq!(file.inner.committed_revision(), 1);

    let surviving = file.clone();
    file.close_weak().unwrap();
    assert_eq!(surviving.inner.committed_revision(), 2);

    let closed_inner = Shared::clone(&surviving.inner);
    surviving.close().unwrap();
    assert_eq!(closed_inner.committed_revision(), 3);

    let read_only = open_image(sample_image(), OpenMode::Bytes).unwrap();
    let ro_clone = read_only.clone();
    assert_eq!(read_only.inner.committed_revision(), 0);
    read_only.close_weak().unwrap();
    assert_eq!(ro_clone.inner.committed_revision(), 0);
    let ro_inner = Shared::clone(&ro_clone.inner);
    ro_clone.close().unwrap();
    assert_eq!(ro_inner.committed_revision(), 1);
}

#[cfg(feature = "std")]
#[test]
fn reader_handles_and_properties_implement_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<File>();
    assert_send_sync::<Group>();
    assert_send_sync::<Dataset>();
    assert_send_sync::<Attribute>();
    assert_send_sync::<Object>();
    assert_send_sync::<FileAccessProperties>();
    assert_send_sync::<DatasetAccessProperties>();
}

fn open_image(bytes: Vec<u8>, mode: OpenMode) -> Result<File, Error> {
    match mode {
        OpenMode::Bytes => File::from_bytes(bytes),
        OpenMode::SourceCached => File::from_source_with_options(
            BytesSource::new(bytes),
            FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
        ),
        OpenMode::SourceUncached => File::from_source(BytesSource::new(bytes)),
    }
}

fn sample_image() -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.set_attr("version", AttrValue::I64(2));
    builder.set_attr("title", AttrValue::String(String::from("portable")));

    let sensors = builder.create_group("sensors");
    sensors.set_attr("count", AttrValue::I32(2));
    sensors
        .create_dataset("readings")
        .with_data(&[1.5_f64, 2.5, 3.5])
        .with_fill_value(-1.0_f64)
        .set_attr("unit", AttrValue::String(String::from("m/s")));

    let tags = [
        FixedAscii::<4>::new("ab").unwrap(),
        FixedAscii::<4>::new("xyz").unwrap(),
    ];
    builder.create_dataset("tags").with_data(&tags);
    builder
        .create_dataset("chunks")
        .with_data(&[10_i32, 20, 30, 40, 50, 60])
        .with_chunks(&[4]);
    builder.finish().unwrap()
}

#[derive(Clone, Copy)]
enum MetadataOpenMode {
    Bytes,
    Edit,
    SourceUncached,
}

#[derive(Clone, Copy)]
enum OpenMode {
    Bytes,
    SourceCached,
    SourceUncached,
}
