use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::fs;
use std::io::{self, ErrorKind};
use std::path::Path;

use ::test_util;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::EofAddress;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::{
    BTreeV2Header, BTreeV2Layout, ExtensibleArrayHeader, FractalHeapBlock, FractalHeapBlockLayout,
    SohmIndexHeader, SohmIndexKind, SohmTable, write,
};
use hdf5_pure_fs::__private::FileBackend;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::fractal_heap::{self, HeapSource};
use rstest::rstest;
use test_util::object_header::{Message, MessageFlags, MessageType as WireType, v2};
use test_util::sohm;
use test_util::temp;
use test_util::widths::Widths;
use test_util_hdf5::dataset::Unlimited;

use super::super::*;
use super::group_listings::Listing;
use super::shared_fill_value;
use crate::FileBuilder;
use crate::FileCreateProperties;
use crate::source::BytesSource;
use crate::swmr_source::{RefreshableSource, RefreshedSuperblock, SWMR_METADATA_READ_ATTEMPTS};

#[test]
fn swmr_refresh_bounds_read_bytes_and_calls_on_large_dataset() {
    const ELEMENTS: usize = 524_288;
    const CHUNK: usize = 4_096;

    let path = temp::temp_path("swmr-refresh-read-bytes.h5");
    let initial: Vec<i32> = (0..ELEMENTS as i32).collect();
    Unlimited::new("values", &initial, CHUNK as u64).pure_create(&path);
    drop(initial);

    let initial_file_len = fs::metadata(&path).unwrap().len();
    assert!(initial_file_len >= 2 * 1024 * 1024);

    let reads = Arc::new(ReadCounts::default());
    let backend = CountingSwmrBackend::new(FileBackend::open(&path).unwrap(), Arc::clone(&reads));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                FileAccessProperties::new(),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert!(
        file.inner
            .backend
            .read_with(|slot| matches!(slot.as_open(), Some(Backend::Swmr(_))))
    );
    assert_eq!(file.file_size(), initial_file_len);
    assert!(reads.bytes() > 0);
    assert!(
        reads.bytes() < 4_096,
        "initial SWMR open read {} bytes",
        reads.bytes()
    );

    let writer = File::open_swmr_writer(&path).unwrap();
    let appended: Vec<i32> = (ELEMENTS as i32..(ELEMENTS + CHUNK) as i32).collect();
    writer.dataset("values").unwrap().append(&appended).unwrap();
    writer.close().unwrap();

    let updated_file_len = fs::metadata(&path).unwrap().len();
    assert!(updated_file_len > initial_file_len);

    reads.reset();
    file.refresh().unwrap();

    let refresh_bytes = reads.bytes();
    let refresh_calls = reads.calls();
    assert!(refresh_bytes > 0);
    assert!(
        refresh_bytes < 4_096,
        "SWMR refresh read {refresh_bytes} bytes on a {updated_file_len}-byte file"
    );
    assert!(
        refresh_calls < 16,
        "SWMR refresh issued {refresh_calls} reads"
    );
    assert_eq!(file.file_size(), updated_file_len);
    assert_eq!(
        file.dataset("values").unwrap().shape().unwrap(),
        [(ELEMENTS + CHUNK) as u64]
    );
    assert_eq!(
        file.dataset("values")
            .unwrap()
            .read_rows::<i32>(ELEMENTS as u64..(ELEMENTS + CHUNK) as u64)
            .unwrap(),
        appended
    );
    file.close().unwrap();
}

#[rstest]
#[case::checksum_mismatch(SuperblockFault::ChecksumMismatch)]
#[case::truncated(SuperblockFault::Truncated)]
fn swmr_refresh_retries_transient_superblock_parse_failures(#[case] fault: SuperblockFault) {
    let path = temp::temp_path("swmr-refresh-transient-superblock.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (corrupt_bytes, _) = fault.corrupted_superblock_bytes(&path);
    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::CorruptPrefix {
            remaining: 3,
            corrupt_bytes,
        },
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..8).collect::<Vec<_>>()
    );
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("values")
        .unwrap()
        .append(&(8..16).collect::<Vec<i32>>())
        .unwrap();
    writer.close().unwrap();

    file.refresh().unwrap();
    assert_eq!(attempts.load(Ordering::Relaxed), 4);
    assert_eq!(file.inner.content_revision(), 1);
    assert_eq!(file.inner.address_revision(), 1);
    assert_eq!(file.inner.committed_revision(), 1);
    let after_stats = file.metadata_cache_stats().unwrap();
    assert_eq!(after_stats.entries(), 0);
    assert_eq!(after_stats.bytes(), 0);
    assert_eq!(after_stats.invalidations(), before_stats.entries() as u64);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..16).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[rstest]
#[case::checksum_mismatch(SuperblockFault::ChecksumMismatch)]
#[case::truncated(SuperblockFault::Truncated)]
fn swmr_refresh_preserves_previous_state_after_exhausted_superblock_parse_retries(
    #[case] fault: SuperblockFault,
) {
    let path = temp::temp_path("swmr-refresh-exhausted-superblock.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (corrupt_bytes, expected_error) = fault.corrupted_superblock_bytes(&path);
    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::CorruptPrefix {
            remaining: usize::MAX,
            corrupt_bytes,
        },
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..8).collect::<Vec<_>>()
    );

    let before_size = file.file_size();
    let before_eof = file.superblock().eof_address();
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);

    let err = file.refresh().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(attempts.load(Ordering::Relaxed), 100);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock().eof_address(), before_eof);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);
    assert_eq!(file.inner.committed_revision(), 0);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..8).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[test]
fn swmr_refresh_preserves_previous_state_on_metadata_io_error() {
    let path = temp::temp_path("swmr-refresh-io-error.h5");
    Unlimited::new("values", &(0..8).collect::<Vec<i32>>(), 4).pure_create(&path);

    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::IoError,
        attempts: Arc::clone(&attempts),
    };
    let properties =
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20));
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(backend, properties, OpenTarget::path(&path)).unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..8).collect::<Vec<_>>()
    );

    let before_size = file.file_size();
    let before_eof = file.superblock().eof_address();
    let before_stats = file.metadata_cache_stats().unwrap();

    let err = file.refresh().unwrap_err();
    let Error::Io(io_err) = err else {
        panic!("expected Error::Io, got {err:?}");
    };
    assert_eq!(io_err.kind(), ErrorKind::PermissionDenied);
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock().eof_address(), before_eof);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_open_retries_transient_superblock_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-open-transient-superblock.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        SuperblockFault::CHECKSUM_OFFSET,
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    if cached {
        let stats = file.metadata_cache_stats().unwrap();
        assert!(stats.invalidations() >= 3);
        assert!(stats.entries() > 0);
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..16).collect::<Vec<_>>()
    );
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_open_exhausts_retries_on_persistent_superblock_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-open-exhausted-superblock.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let expected_error = corrupted_checksum_error(&path, SuperblockFault::CHECKSUM_OFFSET);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        SuperblockFault::CHECKSUM_OFFSET,
        usize::MAX,
        Arc::clone(&fault_reads),
    );
    let Err(err) = FileInner::open_swmr_source(
        backend,
        swmr_access_properties(cached),
        OpenTarget::path(&path),
    ) else {
        panic!("expected Error::Format({expected_error:?}), got Ok");
    };
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 100);
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_dataset_read_retries_transient_chunk_index_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-read-transient-chunk-index.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let checksum_offset = extensible_array_header_checksum_offset(&path);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        checksum_offset,
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        (0..16).collect::<Vec<_>>()
    );
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    if cached {
        let after_retry = file.metadata_cache_stats().unwrap();
        assert!(after_retry.invalidations() >= 3);
        assert!(after_retry.entries() > 0);
        assert_eq!(
            file.dataset("values").unwrap().read::<i32>().unwrap(),
            (0..16).collect::<Vec<_>>()
        );
        assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
        assert!(file.metadata_cache_stats().unwrap().hits() > after_retry.hits());
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_object_header_read_retries_transient_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-read-transient-object-header.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let checksum_offset = dataset_object_header_checksum_offset(&path, "values");
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        checksum_offset,
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(file.dataset("values").unwrap().shape().unwrap(), vec![16]);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    if cached {
        let stats = file.metadata_cache_stats().unwrap();
        assert!(stats.invalidations() >= 3);
        assert!(stats.entries() > 0);
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_dereference_retries_a_transient_target_header_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-dereference.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data(&[1i32, 2]);
    builder
        .create_dataset("references")
        .with_path_references(&["values"]);
    builder.write(&path).unwrap();
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        dataset_object_header_checksum_offset(&path, "values"),
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let objects = file.dataset("references").unwrap().dereference().unwrap();
    let [Object::Dataset(values)] = objects.as_slice() else {
        panic!("expected one dataset, got {objects:?}");
    };
    assert_eq!(values.read::<i32>().unwrap(), [1, 2]);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    drop(objects);
    file.close().unwrap();
}

#[rstest]
fn swmr_group_listing_retries_only_the_child_header_with_a_transient_checksum_mismatch(
    #[values(
        Listing::Datasets,
        Listing::Groups,
        Listing::IterDatasets,
        Listing::IterGroups,
        Listing::NamedDatatypes
    )]
    listing: Listing,
    #[values(false, true)] cached: bool,
) {
    let path = temp::temp_path("swmr-group-listing.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("first").with_data(&[1i32]);
    builder.create_dataset("second").with_data(&[2i32]);
    builder.write(&path).unwrap();
    let first_reads = Arc::new(AtomicUsize::new(0));
    let second_reads = Arc::new(AtomicUsize::new(0));
    let first = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        dataset_object_header_checksum_offset(&path, "first"),
        0,
        Arc::clone(&first_reads),
    );
    let backend = ReadFaultBackend::flip_byte(
        first,
        dataset_object_header_checksum_offset(&path, "second"),
        3,
        Arc::clone(&second_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let expected: &[&str] = match listing {
        Listing::Datasets | Listing::IterDatasets => &["first", "second"],
        Listing::Groups | Listing::IterGroups | Listing::NamedDatatypes => &[],
    };
    assert_eq!(listing.names(&file.root()).unwrap(), expected);
    assert_eq!(first_reads.load(Ordering::Relaxed), 1);
    assert_eq!(second_reads.load(Ordering::Relaxed), 4);
    file.close().unwrap();
}

#[rstest]
#[case::persistent(usize::MAX, 100)]
#[case::transient(3, 4)]
fn swmr_dataset_read_retries_a_shared_fill_value_checksum_mismatch_before_ignoring_it(
    #[case] failures: usize,
    #[case] expected_reads: usize,
    #[values(false, true)] cached: bool,
) {
    let path = temp::temp_path("swmr-read-shared-fill-value.h5");
    shared_fill_value::write_shared_fill_value(&path);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        dataset_object_header_checksum_offset(&path, "defaults"),
        failures,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(fault_reads.load(Ordering::Relaxed), expected_reads);
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_reads_after_exhausted_retries_of_a_shared_fill_value_return_the_fill_value(
    #[case] cached: bool,
) {
    let path = temp::temp_path("swmr-unallocated-shared-fill-value.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage(Datatype::i32(), &[3])
        .with_fill_value(5i32);
    builder
        .create_dataset("defaults")
        .with_data(&[1i32])
        .with_fill_value(7i32);
    let mut bytes = builder.finish().unwrap();
    shared_fill_value::share_message(&mut bytes, WireType::FILL_VALUE, "values", "defaults");
    fs::write(&path, bytes).unwrap();
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        dataset_object_header_checksum_offset(&path, "defaults"),
        100,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let dataset = file.dataset("values").unwrap();
    let error = dataset.read::<i32>().unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::UnreadableFillValue)),
        "{error:?}"
    );
    assert_eq!(fault_reads.load(Ordering::Relaxed), 100);
    assert_eq!(dataset.read::<i32>().unwrap(), [7, 7, 7]);
    assert_eq!(dataset.read::<i32>().unwrap(), [7, 7, 7]);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 101);
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_dataset_read_exhausts_retries_on_persistent_chunk_index_checksum_mismatch(
    #[case] cached: bool,
) {
    let path = temp::temp_path("swmr-read-exhausted-chunk-index.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let checksum_offset = extensible_array_header_checksum_offset(&path);
    let expected_error = corrupted_checksum_error(&path, checksum_offset);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        checksum_offset,
        usize::MAX,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let err = file.dataset("values").unwrap().read::<i32>().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 100);
    if cached {
        let stats = file.metadata_cache_stats().unwrap();
        assert_eq!(stats.entries(), 0);
        assert!(stats.invalidations() >= 100);
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_open_retries_transient_sohm_table_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-open-transient-sohm.h5");
    let offsets = write_v3_file_with_sohm_table(&path);

    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        offsets.sohm_checksum,
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let table = file.inner.sohm_table.as_deref().expect("SOHM table loaded");
    assert_eq!(
        table,
        &SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << WireType::DATATYPE.0,
                min_message_size: 8,
                list_max: 4,
                btree_min: 2,
                message_count: 0,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: None,
            }],
        }
    );
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    if cached {
        let stats = file.metadata_cache_stats().unwrap();
        assert!(stats.invalidations() >= 3);
        assert!(stats.entries() > 0);
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    file.close().unwrap();
}

#[rstest]
#[case::uncached(false)]
#[case::cached(true)]
fn swmr_open_retries_transient_extension_checksum_mismatch(#[case] cached: bool) {
    let path = temp::temp_path("swmr-open-transient-extension.h5");
    let offsets = write_v3_file_with_sohm_table(&path);

    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        offsets.extension_checksum,
        3,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert!(file.inner.sohm_table.is_some());
    assert_eq!(fault_reads.load(Ordering::Relaxed), 4);
    if cached {
        let stats = file.metadata_cache_stats().unwrap();
        assert!(stats.invalidations() >= 3);
        assert!(stats.entries() > 0);
    } else {
        assert_eq!(file.metadata_cache_stats(), None);
    }
    file.close().unwrap();
}

#[rstest]
#[case::extension(true)]
#[case::sohm_table(false)]
fn swmr_open_exhausts_retries_on_persistent_extension_or_sohm_checksum_mismatch(
    #[case] corrupt_extension: bool,
    #[values(false, true)] cached: bool,
) {
    let path = temp::temp_path("swmr-open-exhausted-extension-sohm.h5");
    let offsets = write_v3_file_with_sohm_table(&path);
    let offset = if corrupt_extension {
        offsets.extension_checksum
    } else {
        offsets.sohm_checksum
    };
    let expected_error = corrupted_checksum_error(&path, offset);

    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        offset,
        usize::MAX,
        Arc::clone(&fault_reads),
    );
    let Err(err) = FileInner::open_swmr_source(
        backend,
        swmr_access_properties(cached),
        OpenTarget::path(&path),
    ) else {
        panic!("expected Error::Format({expected_error:?}), got Ok");
    };
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(fault_reads.load(Ordering::Relaxed), 100);
}

#[rstest]
#[case::extension(true)]
#[case::sohm_table(false)]
fn swmr_refresh_retries_transient_extension_or_sohm_checksum_mismatch(
    #[case] corrupt_extension: bool,
) {
    let path = temp::temp_path("swmr-refresh-transient-extension-sohm.h5");
    let offsets = write_v3_file_with_sohm_table(&path);
    let offset = if corrupt_extension {
        offsets.extension_checksum
    } else {
        offsets.sohm_checksum
    };

    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode: FaultMode::FlipOnRefresh {
            remaining: 3,
            offset,
        },
        attempts: Arc::clone(&attempts),
    };
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(true),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_stats.entries() > 0);
    let before_sohm = file.inner.sohm_table.clone();

    file.refresh().unwrap();

    assert_eq!(attempts.load(Ordering::Relaxed), 4);
    assert_eq!(file.inner.content_revision(), 1);
    assert_eq!(file.inner.address_revision(), 1);
    assert_eq!(file.inner.sohm_table, before_sohm);
    let after_stats = file.metadata_cache_stats().unwrap();
    assert_eq!(after_stats.entries(), 0);
    assert_eq!(after_stats.invalidations(), before_stats.entries() as u64);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    file.close().unwrap();
}

#[derive(Clone, Copy)]
enum RefreshExtensionFault {
    ExtensionChecksum,
    InvalidSohmSignature,
    MetadataCacheImage,
    SohmChecksum,
}

#[rstest]
#[case::extension_checksum(RefreshExtensionFault::ExtensionChecksum, 100)]
#[case::sohm_checksum(RefreshExtensionFault::SohmChecksum, 100)]
#[case::metadata_cache_image(RefreshExtensionFault::MetadataCacheImage, 1)]
#[case::invalid_sohm_signature(RefreshExtensionFault::InvalidSohmSignature, 1)]
fn swmr_refresh_preserves_previous_state_on_invalid_extension_or_sohm(
    #[case] fault: RefreshExtensionFault,
    #[case] expected_attempts: usize,
) {
    let path = temp::temp_path("swmr-refresh-invalid-extension-sohm.h5");
    let offsets = write_v3_file_with_sohm_table(&path);
    let (mode, expected_error) = match fault {
        RefreshExtensionFault::ExtensionChecksum => (
            FaultMode::FlipOnRefresh {
                remaining: usize::MAX,
                offset: offsets.extension_checksum,
            },
            corrupted_checksum_error(&path, offsets.extension_checksum),
        ),
        RefreshExtensionFault::SohmChecksum => (
            FaultMode::FlipOnRefresh {
                remaining: usize::MAX,
                offset: offsets.sohm_checksum,
            },
            corrupted_checksum_error(&path, offsets.sohm_checksum),
        ),
        RefreshExtensionFault::MetadataCacheImage => {
            let mut corrupt = fs::read(&path).unwrap();
            let original = File::from_bytes(corrupt.clone()).unwrap();
            let mut block = original.superblock().clone();
            original.close().unwrap();
            let extension_offset = corrupt.len();
            let extension = v2::Header::new()
                .message(
                    Message::new(WireType::METADATA_CACHE_IMAGE, &[0; 16])
                        .with_flags(MessageFlags::FAIL_IF_UNKNOWN_ALWAYS),
                )
                .build();
            corrupt.extend_from_slice(&extension);
            block.set_superblock_extension_address(Some(RelativeAddress::new(
                u64::try_from(extension_offset).unwrap(),
            )));
            block.set_eof_address(EofAddress::new(u64::try_from(corrupt.len()).unwrap()));
            let header = write::Superblock::new(&block).unwrap().to_bytes().unwrap();
            corrupt[..header.len()].copy_from_slice(&header);
            (
                FaultMode::CorruptPrefix {
                    remaining: usize::MAX,
                    corrupt_bytes: corrupt,
                },
                FormatError::UnsupportedMessage(WireType::METADATA_CACHE_IMAGE.0),
            )
        }
        RefreshExtensionFault::InvalidSohmSignature => {
            let mut corrupt = fs::read(&path).unwrap();
            corrupt[usize::try_from(offsets.table_offset).unwrap()] = 0;
            (
                FaultMode::CorruptPrefix {
                    remaining: usize::MAX,
                    corrupt_bytes: corrupt,
                },
                FormatError::InvalidSohmTableSignature,
            )
        }
    };

    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = FaultySwmrBackend {
        inner: FileBackend::open(&path).unwrap(),
        mode,
        attempts: Arc::clone(&attempts),
    };
    let mut file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(true),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    let before_size = file.file_size();
    let before_superblock = file.superblock().clone();
    let before_format = file.inner.image_format();
    let before_sohm = file.inner.sohm_table.clone();
    let before_stats = file.metadata_cache_stats().unwrap();
    assert!(before_sohm.is_some());
    assert!(before_stats.entries() > 0);

    let err = file.refresh().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({expected_error:?}), got {err:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(attempts.load(Ordering::Relaxed), expected_attempts);
    assert_eq!(file.file_size(), before_size);
    assert_eq!(file.superblock(), &before_superblock);
    assert_eq!(file.inner.image_format(), before_format);
    assert_eq!(file.inner.sohm_table, before_sohm);
    assert_eq!(file.metadata_cache_stats().unwrap(), before_stats);
    assert_eq!(file.inner.content_revision(), 0);
    assert_eq!(file.inner.address_revision(), 0);
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    file.close().unwrap();
}

#[test]
fn swmr_post_open_read_stops_on_first_io_error() {
    let path = temp::temp_path("swmr-post-open-io-error.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (index_address, _) = extensible_array_header_address(&path);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::io_error(
        FileBackend::open(&path).unwrap(),
        index_address,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(true),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let err = file.dataset("values").unwrap().read::<i32>().unwrap_err();
    let Error::Format(FormatError::Source(message)) = err else {
        panic!("expected FormatError::Source, got {err:?}");
    };
    assert_eq!(message, "injected metadata read failure");
    assert_eq!(fault_reads.load(Ordering::Relaxed), 1);
    file.close().unwrap();
}

#[test]
fn swmr_post_open_read_stops_on_first_invalid_extensible_array_signature() {
    let path = temp::temp_path("swmr-post-open-invalid-signature.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let (index_address, _) = extensible_array_header_address(&path);
    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        index_address,
        usize::MAX,
        Arc::clone(&fault_reads),
    );
    let file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                backend,
                swmr_access_properties(true),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let err = file.dataset("values").unwrap().read::<i32>().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::InvalidExtensibleArraySignature)
        ),
        "{err:?}"
    );
    assert_eq!(fault_reads.load(Ordering::Relaxed), 1);
    file.close().unwrap();
}

#[test]
fn swmr_open_stops_on_first_io_error() {
    let path = temp::temp_path("swmr-open-io-error.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let fault_reads = Arc::new(AtomicUsize::new(0));
    let backend = ReadFaultBackend::io_error(
        FileBackend::open(&path).unwrap(),
        0,
        Arc::clone(&fault_reads),
    );
    let Err(err) = FileInner::open_swmr_source(
        backend,
        swmr_access_properties(true),
        OpenTarget::path(&path),
    ) else {
        panic!("expected FormatError::Source, got Ok");
    };
    let Error::Format(FormatError::Source(message)) = err else {
        panic!("expected FormatError::Source, got {err:?}");
    };
    assert_eq!(message, "injected metadata read failure");
    assert_eq!(fault_reads.load(Ordering::Relaxed), 1);
}

#[test]
fn non_swmr_opens_stop_on_first_checksum_mismatch() {
    let path = temp::temp_path("non-swmr-checksum-no-retry.h5");
    Unlimited::new("values", &(0..16).collect::<Vec<i32>>(), 4).pure_create(&path);

    let superblock_error = corrupted_checksum_error(&path, SuperblockFault::CHECKSUM_OFFSET);
    let open_reads = Arc::new(AtomicUsize::new(0));
    let open_source = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        SuperblockFault::CHECKSUM_OFFSET,
        1,
        Arc::clone(&open_reads),
    );
    let Err(err) = File::from_source(open_source) else {
        panic!("expected Error::Format({superblock_error:?}), got Ok");
    };
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({superblock_error:?}), got {err:?}");
    };
    assert_eq!(format_err, superblock_error);
    assert_eq!(open_reads.load(Ordering::Relaxed), 1);

    let index_checksum_offset = extensible_array_header_checksum_offset(&path);
    let index_error = corrupted_checksum_error(&path, index_checksum_offset);
    let read_faults = Arc::new(AtomicUsize::new(0));
    let read_source = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        index_checksum_offset,
        1,
        Arc::clone(&read_faults),
    );
    let from_source =
        File::from_source_with_options(read_source, swmr_access_properties(true)).unwrap();
    let err = from_source
        .dataset("values")
        .unwrap()
        .read::<i32>()
        .unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({index_error:?}), got {err:?}");
    };
    assert_eq!(format_err, index_error);
    assert_eq!(read_faults.load(Ordering::Relaxed), 1);
    from_source.close().unwrap();

    let mut corrupt_index = fs::read(&path).unwrap();
    corrupt_index[usize::try_from(index_checksum_offset).unwrap()] ^= 0xff;
    let corrupt_index_path = temp::temp_path("non-swmr-corrupt-index.h5");
    fs::write(&corrupt_index_path, &corrupt_index).unwrap();

    let from_bytes = File::from_bytes(corrupt_index).unwrap();
    let err = from_bytes
        .dataset("values")
        .unwrap()
        .read::<i32>()
        .unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({index_error:?}), got {err:?}");
    };
    assert_eq!(format_err, index_error);
    from_bytes.close().unwrap();

    let opened = File::open(&corrupt_index_path).unwrap();
    let err = opened.dataset("values").unwrap().read::<i32>().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({index_error:?}), got {err:?}");
    };
    assert_eq!(format_err, index_error);
    opened.close().unwrap();

    let rw = File::open_rw(&corrupt_index_path).unwrap();
    let err = rw.dataset("values").unwrap().read::<i32>().unwrap_err();
    let Error::Format(format_err) = err else {
        panic!("expected Error::Format({index_error:?}), got {err:?}");
    };
    assert_eq!(format_err, index_error);
    rw.close().unwrap();
}

#[rstest]
#[case::btree_internal(DenseLinkFaultTarget::BTreeInternal)]
#[case::btree_leaf(DenseLinkFaultTarget::BTreeLeaf)]
#[case::heap_indirect_block(DenseLinkFaultTarget::HeapIndirectBlock)]
fn swmr_links_retries_transient_checksum_mismatch_without_skipping_and_fuses_on_terminal_failure(
    #[case] target: DenseLinkFaultTarget,
) {
    let path = temp::temp_path("swmr-dense-links-retry.h5");
    let count = 200usize;
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V110);
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_root_group_link_creation_order(CreationOrder::Indexed),
    );
    for index in 0..count {
        builder
            .create_dataset(&format!("item_{index:03}"))
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    builder.write(&path).unwrap();

    let flip_offset = dense_root_checksum_offset(&path, target);
    let expected_orders: Vec<u64> = (0..count as u64).collect();

    let transient_reads = Arc::new(AtomicUsize::new(0));
    let transient_backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        flip_offset,
        1,
        Arc::clone(&transient_reads),
    );
    let transient_file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                transient_backend,
                swmr_access_properties(false),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let orders: Vec<u64> = transient_file
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|entry| entry.unwrap().creation_order().unwrap())
        .collect();
    assert_eq!(orders, expected_orders);
    assert!(transient_reads.load(Ordering::Relaxed) >= 2);
    transient_file.close().unwrap();

    let permanent_reads = Arc::new(AtomicUsize::new(0));
    let permanent_backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        flip_offset,
        usize::MAX,
        Arc::clone(&permanent_reads),
    );
    let permanent_file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                permanent_backend,
                swmr_access_properties(false),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let mut links = permanent_file
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap();
    let mut terminal_error = None;
    for entry in links.by_ref() {
        if let Err(error) = entry {
            terminal_error = Some(error);
            break;
        }
    }
    assert!(
        matches!(
            terminal_error,
            Some(Error::Format(FormatError::ChecksumMismatch { .. }))
        ),
        "{terminal_error:?}"
    );
    assert_eq!(
        permanent_reads.load(Ordering::Relaxed),
        usize::try_from(SWMR_METADATA_READ_ATTEMPTS).unwrap()
    );
    assert!(links.next().is_none());
    assert!(links.next().is_none());
    assert_eq!(links.size_hint(), (0, Some(0)));
    drop(links);
    permanent_file.close().unwrap();
}

#[rstest]
#[case::heap_indirect_block(DenseAttrFaultTarget::HeapIndirectBlock)]
#[case::committed_datatype_header(DenseAttrFaultTarget::CommittedDatatypeHeader)]
fn swmr_dense_attrs_retries_transient_checksum_mismatch_and_fuses_on_exhaustion(
    #[case] target: DenseAttrFaultTarget,
    #[values(false, true)] cached: bool,
) {
    const COUNT: usize = 200;

    let path = temp::temp_path("swmr-dense-attrs-retry.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V110);
    builder.commit_datatype("shared_i64", Datatype::i64());
    for index in 0..COUNT {
        let name = format!("attr_{index:03}");
        let value = AttrValue::I64(i64::try_from(index * 7 + 1).unwrap());
        if (20..30).contains(&index) {
            builder.set_attr_committed(&name, value, "shared_i64");
        } else {
            builder.set_attr(&name, value);
        }
    }
    builder.write(&path).unwrap();

    let clean = File::open(&path).unwrap();
    let expected: Vec<(String, i64)> = clean
        .root()
        .attrs()
        .unwrap()
        .map(|item| {
            let attr = item.unwrap();
            let AttrValue::I64(value) = attr.value().unwrap() else {
                panic!("expected I64 for {}", attr.name());
            };
            (attr.name().to_owned(), value)
        })
        .collect();
    clean.close().unwrap();
    assert_eq!(expected.len(), COUNT);

    let flip_offset = dense_root_attr_checksum_offset(&path, target);
    let expected_error = corrupted_checksum_error(&path, flip_offset);
    let reads_per_attempt = match target {
        DenseAttrFaultTarget::CommittedDatatypeHeader => 2,
        DenseAttrFaultTarget::HeapIndirectBlock => 1,
    };

    let transient_reads = Arc::new(AtomicUsize::new(0));
    let transient_backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        flip_offset,
        3 * reads_per_attempt,
        Arc::clone(&transient_reads),
    );
    let transient_file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                transient_backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let observed: Vec<(String, i64)> = transient_file
        .root()
        .attrs()
        .unwrap()
        .map(|item| {
            let attr = item.unwrap();
            let AttrValue::I64(value) = attr.value().unwrap() else {
                panic!("expected I64 for {}", attr.name());
            };
            (attr.name().to_owned(), value)
        })
        .collect();
    assert_eq!(observed, expected);
    match target {
        DenseAttrFaultTarget::CommittedDatatypeHeader => {
            assert_eq!(
                transient_reads.load(Ordering::Relaxed),
                4 * reads_per_attempt
            );
        }
        DenseAttrFaultTarget::HeapIndirectBlock => {
            assert!(transient_reads.load(Ordering::Relaxed) >= 4 * reads_per_attempt);
        }
    }
    if cached {
        assert!(
            transient_file
                .metadata_cache_stats()
                .unwrap()
                .invalidations()
                >= 3
        );
    }
    transient_file.close().unwrap();

    let permanent_reads = Arc::new(AtomicUsize::new(0));
    let permanent_backend = ReadFaultBackend::flip_byte(
        FileBackend::open(&path).unwrap(),
        flip_offset,
        usize::MAX,
        Arc::clone(&permanent_reads),
    );
    let permanent_file = File {
        inner: Arc::new(
            FileInner::open_swmr_source(
                permanent_backend,
                swmr_access_properties(cached),
                OpenTarget::path(&path),
            )
            .unwrap(),
        ),
    };
    let mut attrs = permanent_file.root().attrs().unwrap();
    let mut yielded = Vec::new();
    let mut terminal_error = None;
    for item in attrs.by_ref() {
        match item {
            Ok(attr) => {
                let AttrValue::I64(value) = attr.value().unwrap() else {
                    panic!("expected I64 for {}", attr.name());
                };
                yielded.push((attr.name().to_owned(), value));
            }
            Err(error) => {
                terminal_error = Some(error);
                break;
            }
        }
    }
    match target {
        DenseAttrFaultTarget::CommittedDatatypeHeader => {
            assert_eq!(yielded.len(), 20);
            assert_eq!(yielded.as_slice(), &expected[..20]);
        }
        DenseAttrFaultTarget::HeapIndirectBlock => {
            assert!(yielded.is_empty());
        }
    }
    let Some(Error::Format(format_err)) = terminal_error else {
        panic!("expected Error::Format({expected_error:?}), got {terminal_error:?}");
    };
    assert_eq!(format_err, expected_error);
    assert_eq!(
        permanent_reads.load(Ordering::Relaxed),
        usize::try_from(SWMR_METADATA_READ_ATTEMPTS).unwrap() * reads_per_attempt
    );
    assert_eq!(attrs.len(), 0);
    assert!(attrs.is_empty());
    assert_eq!(attrs.size_hint(), (0, Some(0)));
    assert!(attrs.next().is_none());
    assert!(attrs.next().is_none());
    assert!(attrs.next_back().is_none());
    drop(attrs);
    permanent_file.close().unwrap();
}

#[test]
fn swmr_writer_weak_close_preserves_committed_revision() {
    let path = temp::temp_path("swmr-writer-weak-close-committed-rev.h5");
    Unlimited::new("values", &(0..4).collect::<Vec<i32>>(), 4).pure_create(&path);

    let writer = File::open_swmr_writer(&path).unwrap();
    writer
        .dataset("values")
        .unwrap()
        .append(&(4..8).collect::<Vec<i32>>())
        .unwrap();
    assert_eq!(writer.inner.committed_revision(), 0);

    let surviving = writer.clone();
    writer.close_weak().unwrap();
    assert_eq!(surviving.inner.committed_revision(), 0);

    let inner = Arc::clone(&surviving.inner);
    surviving.close().unwrap();
    assert_eq!(inner.committed_revision(), 1);
}

#[derive(Clone, Copy)]
enum DenseAttrFaultTarget {
    CommittedDatatypeHeader,
    HeapIndirectBlock,
}

fn dense_root_attr_checksum_offset(path: &Path, target: DenseAttrFaultTarget) -> u64 {
    let bytes = fs::read(path).unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let root_address = file.root().header_address().unwrap();
    let (heap_address, committed_address) = file
        .inner
        .with_read_section(|section| {
            let header = section.parse_header(root_address)?;
            let info = section.messages(&header).attribute_info()?.unwrap();
            let committed = section.resolve_path(&ObjectPath::parse("shared_i64")?)?;
            Ok((info.fractal_heap_address().unwrap(), committed))
        })
        .unwrap();
    let widths = file.widths();
    let addresses = file.address_map();
    file.close().unwrap();

    match target {
        DenseAttrFaultTarget::CommittedDatatypeHeader => {
            object_header_checksum_offset(path, committed_address)
        }
        DenseAttrFaultTarget::HeapIndirectBlock => {
            let physical = PhysicalBytes::new(&bytes, addresses);
            let stored = physical.stored().unwrap();
            let heap_source = HeapSource::resident(stored);
            let (heap_header, _) =
                fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)
                    .unwrap();
            let block_layout = FractalHeapBlockLayout::new(
                &heap_header,
                widths.offsets,
                widths.lengths,
                heap_address,
            )
            .unwrap();
            let FractalHeapBlock::Indirect(indirect) = block_layout.root().unwrap().unwrap() else {
                panic!("expected indirect root block");
            };
            let indirect_phys = addresses.to_physical(indirect.address()).unwrap();
            indirect
                .at(indirect_phys)
                .unwrap()
                .parse_range()
                .end()
                .get()
                - 4
        }
    }
}

#[derive(Clone, Copy)]
enum DenseLinkFaultTarget {
    BTreeInternal,
    BTreeLeaf,
    HeapIndirectBlock,
}

fn dense_root_checksum_offset(path: &Path, target: DenseLinkFaultTarget) -> u64 {
    let bytes = fs::read(path).unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let root_address = file.root().header_address().unwrap();
    let (heap_address, creation_btree_address) = file
        .inner
        .with_read_section(|section| {
            let header = section.parse_header(root_address)?;
            let info = section.messages(&header).link_info()?.unwrap();
            Ok((
                info.fractal_heap_address().unwrap(),
                info.creation_order_index().defined_address().unwrap(),
            ))
        })
        .unwrap();
    let widths = file.widths();
    let addresses = file.address_map();
    file.close().unwrap();

    match target {
        DenseLinkFaultTarget::BTreeInternal => {
            let btree_physical = addresses.to_physical(creation_btree_address).unwrap().get();
            let btree_header =
                BTreeV2Header::parse_at(&bytes, usize::try_from(btree_physical).unwrap(), widths)
                    .unwrap();
            assert!(btree_header.depth >= 1);
            let layout = BTreeV2Layout::new(&btree_header, widths.offsets).unwrap();
            let root_node = layout.root().unwrap();
            let root_phys = addresses.to_physical(root_node.address()).unwrap().get();
            root_phys + root_node.encoded_len().unwrap().to_u64() - 1
        }
        DenseLinkFaultTarget::BTreeLeaf => {
            let btree_physical = addresses.to_physical(creation_btree_address).unwrap().get();
            let btree_header =
                BTreeV2Header::parse_at(&bytes, usize::try_from(btree_physical).unwrap(), widths)
                    .unwrap();
            let layout = BTreeV2Layout::new(&btree_header, widths.offsets).unwrap();
            let mut node = layout.root().unwrap();
            loop {
                let phys = addresses.to_physical(node.address()).unwrap().get();
                let view = node
                    .parse(&bytes[usize::try_from(phys).unwrap()..])
                    .unwrap();
                let Some(child) = view.child(0).unwrap() else {
                    break;
                };
                node = child;
            }
            let leaf_phys = addresses.to_physical(node.address()).unwrap().get();
            leaf_phys + node.encoded_len().unwrap().to_u64() - 1
        }
        DenseLinkFaultTarget::HeapIndirectBlock => {
            let physical = PhysicalBytes::new(&bytes, addresses);
            let stored = physical.stored().unwrap();
            let heap_source = HeapSource::resident(stored);
            let (heap_header, _) =
                fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)
                    .unwrap();
            let block_layout = FractalHeapBlockLayout::new(
                &heap_header,
                widths.offsets,
                widths.lengths,
                heap_address,
            )
            .unwrap();
            let FractalHeapBlock::Indirect(indirect) = block_layout.root().unwrap().unwrap() else {
                panic!("expected indirect root block");
            };
            let phys = addresses.to_physical(indirect.address()).unwrap();
            let range = indirect.at(phys).unwrap().parse_range();
            range.end().get() - 1
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SuperblockFault {
    ChecksumMismatch,
    Truncated,
}

impl SuperblockFault {
    fn corrupted_superblock_bytes(self, path: &Path) -> (Vec<u8>, FormatError) {
        let mut bytes = fs::read(path).unwrap();
        assert!(bytes.len() >= Self::SUPERBLOCK_LEN);
        match self {
            Self::ChecksumMismatch => {
                bytes.truncate(Self::SUPERBLOCK_LEN);
                let computed = u32::from_le_bytes(*bytes.last_chunk().unwrap());
                bytes[Self::SUPERBLOCK_LEN - 4] ^= 0xff;
                let expected = u32::from_le_bytes(*bytes.last_chunk().unwrap());
                (bytes, FormatError::ChecksumMismatch { expected, computed })
            }
            Self::Truncated => {
                bytes.truncate(Self::TRUNCATED_LEN);
                (
                    bytes,
                    FormatError::UnexpectedSourceEof {
                        expected: Self::SUPERBLOCK_LEN as u64,
                        available: Self::TRUNCATED_LEN as u64,
                    },
                )
            }
        }
    }

    // A version 3 superblock with 8-byte offsets and lengths is 48 bytes.
    const SUPERBLOCK_LEN: usize = 48;
    // Past the 15-byte candidate prefix and shorter than the 48-byte superblock.
    const TRUNCATED_LEN: usize = 30;
    const CHECKSUM_OFFSET: u64 = (Self::SUPERBLOCK_LEN - 4) as u64;
}

fn swmr_access_properties(cached: bool) -> FileAccessProperties {
    if cached {
        FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(1 << 20))
    } else {
        FileAccessProperties::new()
    }
}

fn extensible_array_header_address(path: &Path) -> (u64, FormatWidths) {
    let file = File::open(path).unwrap();
    let widths = file.widths();
    let layout = file.dataset("values").unwrap().data_layout().unwrap();
    let DataLayout::Chunked { index, .. } = layout else {
        panic!("expected chunked layout, got {layout:?}");
    };
    let stored = index.address().expect("chunk index address is defined");
    let physical = file.address_map().to_physical(stored).unwrap().get();
    file.close().unwrap();
    (physical, widths)
}

fn extensible_array_header_checksum_offset(path: &Path) -> u64 {
    let (address, widths) = extensible_array_header_address(path);
    address + u64::try_from(ExtensibleArrayHeader::serialized_size(widths) - 4).unwrap()
}

pub(super) fn dataset_object_header_checksum_offset(path: &Path, dataset_path: &str) -> u64 {
    let file = File::open(path).unwrap();
    let address = file
        .dataset(dataset_path)
        .unwrap()
        .header_address()
        .unwrap();
    file.close().unwrap();
    object_header_checksum_offset(path, address)
}

fn object_header_checksum_offset(path: &Path, address: u64) -> u64 {
    let file = File::open(path).unwrap();
    let mut chunk_end = None;
    file.with_opened_source(|source| {
        hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
            &SourceReader::new(source),
            file.access_mode(),
            PhysicalAddress::new(address),
            file.widths(),
            file.base_address(),
            MessageFilter::All,
            &mut |chunk| {
                if chunk_end.is_none() {
                    chunk_end = Some(chunk.allocation().end().get());
                }
            },
        )
        .unwrap();
    });
    file.close().unwrap();
    chunk_end.expect("object header has chunk 0") - 4
}

fn corrupted_checksum_error(path: &Path, checksum_offset: u64) -> FormatError {
    let bytes = fs::read(path).unwrap();
    let offset = usize::try_from(checksum_offset).unwrap();
    let mut raw: [u8; 4] = bytes[offset..offset + 4].try_into().unwrap();
    let computed = u32::from_le_bytes(raw);
    raw[0] ^= 0xff;
    let expected = u32::from_le_bytes(raw);
    FormatError::ChecksumMismatch { expected, computed }
}

struct SohmFixtureOffsets {
    table_offset: u64,
    sohm_checksum: u64,
    extension_checksum: u64,
}

fn write_v3_file_with_sohm_table(path: &Path) -> SohmFixtureOffsets {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3, 4]);
    let mut bytes = builder.finish().unwrap();
    let original = File::from_bytes(bytes.clone()).unwrap();
    let mut block = original.superblock().clone();
    original.close().unwrap();

    let table = sohm::table(
        &[sohm::Index {
            kind: sohm::Kind::LIST,
            message_type_flags: 1 << WireType::DATATYPE.0,
            min_message_size: 8,
            list_max: 4,
            btree_min: 2,
            message_count: 0,
            index_address: None,
            heap_address: None,
        }],
        Widths::EIGHT,
    );
    let table_offset = bytes.len();
    bytes.extend_from_slice(&table);

    let extension_offset = bytes.len();
    let extension = v2::Header::new()
        .message(Message::new(
            WireType::SHARED_MESSAGE_TABLE,
            &sohm::table_message(u64::try_from(table_offset).unwrap(), 1, Widths::EIGHT),
        ))
        .message(Message::nil(32))
        .build();
    bytes.extend_from_slice(&extension);

    block.set_superblock_extension_address(Some(RelativeAddress::new(
        u64::try_from(extension_offset).unwrap(),
    )));
    block.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let header = write::Superblock::new(&block).unwrap().to_bytes().unwrap();
    bytes[..header.len()].copy_from_slice(&header);
    fs::write(path, &bytes).unwrap();
    SohmFixtureOffsets {
        table_offset: u64::try_from(table_offset).unwrap(),
        sohm_checksum: u64::try_from(table_offset + table.len() - 4).unwrap(),
        extension_checksum: u64::try_from(extension_offset + extension.len() - 4).unwrap(),
    }
}

#[derive(Default)]
struct ReadCounts {
    calls: AtomicU64,
    bytes: AtomicU64,
}

impl ReadCounts {
    fn record(&self, len: usize) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
    }

    fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
        self.bytes.store(0, Ordering::Relaxed);
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
}

struct CountingSwmrBackend {
    inner: FileBackend,
    counts: Arc<ReadCounts>,
}

impl CountingSwmrBackend {
    fn new(inner: FileBackend, counts: Arc<ReadCounts>) -> Self {
        Self { inner, counts }
    }
}

impl Source for CountingSwmrBackend {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.counts.record(buf.len());
        self.inner.read_at(offset, buf)
    }
}

impl RefreshableSource for CountingSwmrBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        let counts = Arc::clone(&self.counts);
        self.inner.try_refresh_len(|view| {
            let counting = CountingView {
                inner: view,
                counts: &counts,
            };
            validate(&counting)
        })
    }
}

struct CountingView<'a> {
    inner: &'a dyn Source,
    counts: &'a ReadCounts,
}

impl Source for CountingView<'_> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.counts.record(buf.len());
        self.inner.read_at(offset, buf)
    }
}

enum FaultMode {
    CorruptPrefix {
        remaining: usize,
        corrupt_bytes: Vec<u8>,
    },
    FlipOnRefresh {
        remaining: usize,
        offset: u64,
    },
    IoError,
}

struct FaultySwmrBackend {
    inner: FileBackend,
    mode: FaultMode,
    attempts: Arc<AtomicUsize>,
}

impl Source for FaultySwmrBackend {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }
}

impl RefreshableSource for FaultySwmrBackend {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        self.attempts.fetch_add(1, Ordering::Relaxed);
        match &mut self.mode {
            FaultMode::CorruptPrefix {
                remaining,
                corrupt_bytes,
            } if *remaining > 0 => {
                *remaining -= 1;
                let source = BytesSource::new(corrupt_bytes.as_slice());
                Ok(validate(&source))
            }
            FaultMode::FlipOnRefresh { remaining, offset } if *remaining > 0 => {
                *remaining -= 1;
                let target = *offset;
                self.inner.try_refresh_len(|view| {
                    let flipped = FlipByteView {
                        inner: view,
                        target,
                    };
                    validate(&flipped)
                })
            }
            FaultMode::CorruptPrefix { .. } | FaultMode::FlipOnRefresh { .. } => {
                self.inner.try_refresh_len(validate)
            }
            FaultMode::IoError => Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "injected stat failure",
            )),
        }
    }
}

struct FlipByteView<'a> {
    inner: &'a dyn Source,
    target: u64,
}

impl Source for FlipByteView<'_> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)?;
        let end = offset.saturating_add(buf.len() as u64);
        if self.target >= offset && self.target < end {
            buf[usize::try_from(self.target - offset).unwrap()] ^= 0xff;
        }
        Ok(())
    }
}

enum ReadFault {
    FlipByte { offset: u64, failures: usize },
    IoErrorAt { offset: u64 },
}

struct ReadFaultBackend<S = FileBackend> {
    inner: S,
    fault: ReadFault,
    fault_reads: Arc<AtomicUsize>,
}

impl<S> ReadFaultBackend<S> {
    fn flip_byte(inner: S, offset: u64, failures: usize, fault_reads: Arc<AtomicUsize>) -> Self {
        Self {
            inner,
            fault: ReadFault::FlipByte { offset, failures },
            fault_reads,
        }
    }

    fn io_error(inner: S, offset: u64, fault_reads: Arc<AtomicUsize>) -> Self {
        Self {
            inner,
            fault: ReadFault::IoErrorAt { offset },
            fault_reads,
        }
    }
}

impl<S: Source> Source for ReadFaultBackend<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        let end = offset.saturating_add(buf.len() as u64);
        match &self.fault {
            ReadFault::FlipByte {
                offset: target,
                failures,
            } => {
                self.inner.read_at(offset, buf)?;
                if *target >= offset && *target < end {
                    let read_index = self.fault_reads.fetch_add(1, Ordering::Relaxed);
                    if read_index < *failures {
                        buf[usize::try_from(*target - offset).unwrap()] ^= 0xff;
                    }
                }
                Ok(())
            }
            ReadFault::IoErrorAt { offset: target } => {
                if *target >= offset && *target < end {
                    self.fault_reads.fetch_add(1, Ordering::Relaxed);
                    return Err(FormatError::Source("injected metadata read failure".into()));
                }
                self.inner.read_at(offset, buf)
            }
        }
    }
}

impl<S: RefreshableSource> RefreshableSource for ReadFaultBackend<S> {
    fn try_refresh(
        &mut self,
        validate: &mut dyn FnMut(&dyn Source) -> Result<RefreshedSuperblock, Error>,
    ) -> io::Result<Result<RefreshedSuperblock, Error>> {
        self.inner.try_refresh(validate)
    }
}
