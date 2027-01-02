use core::fmt::Debug;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::ChunkCacheConfig;
use hdf5_pure::Datatype;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FixedAscii;
use hdf5_pure::H5Element;
use hdf5_pure::MessageType as ParsedMessageType;
use hdf5_pure::{
    File, FileAccessProperties, FileBuilder, FileSpaceStrategy, MaxExtent, SyncPolicy,
};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexFields;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;
use test_util::allocation;
use test_util::object_header::v2;
use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::file_space;

#[test]
fn repeated_partial_replacements_retain_bounded_session_memory() {
    let directory = tempfile::tempdir().unwrap();
    let short = measure_partial_replacements(
        &directory.path().join("short-retirement.h5"),
        64,
        "short_retirement_memory",
    );
    let long = measure_partial_replacements(
        &directory.path().join("long-retirement.h5"),
        1024,
        "long_retirement_memory",
    );
    assert!(short.blocks > 64, "{short}");
    assert!(long.blocks > short.blocks, "{long}");
    assert!(long.bytes >= 1024 * 4096 * 8, "{long}");
    assert!(
        long.live_bytes <= short.live_bytes + 4096,
        "retained append memory grew with replacements: {short}; {long}"
    );
    assert!(
        long.peak_bytes <= short.peak_bytes + 16_384,
        "peak append memory grew with replacements: {short}; {long}"
    );
}

fn measure_partial_replacements(
    path: &Path,
    count: usize,
    region: &'static str,
) -> allocation::Measured {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder
        .create_dataset("d")
        .with_data::<i32>(&[1])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4096]);
    builder.write(path).unwrap();
    let file = File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[1_i32]).unwrap();
    let ((), measured) = allocation::measure(region, || {
        for _ in 0..count {
            dataset.append(&[1_i32]).unwrap();
        }
    });
    assert_eq!(dataset.read::<i32>().unwrap(), vec![1; count + 2]);
    drop(dataset);
    file.close().unwrap();
    measured
}

#[rstest]
#[case::flat(FileSpaceStrategy::FsmAggr, "flat")]
#[case::page(FileSpaceStrategy::Page, "page")]
fn persistent_append_memory_is_bounded_as_data_and_session_duration_grow(
    #[case] strategy: FileSpaceStrategy,
    #[case] region: &str,
    #[values(false, true)] active: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let PersistentAppendMemory {
        first: small_first,
        warm: small,
    } = measure_persistent_appends(
        &directory.path().join("small.h5"),
        strategy,
        active,
        32,
        16,
        &format!("{region}_{active}_small"),
    );
    let PersistentAppendMemory {
        first: large_first,
        warm: large,
    } = measure_persistent_appends(
        &directory.path().join("large.h5"),
        strategy,
        active,
        8192,
        512,
        &format!("{region}_{active}_large"),
    );
    let PersistentAppendMemory {
        first: deferred, ..
    } = measure_persistent_appends(
        &directory.path().join("deferred.h5"),
        strategy,
        active,
        0,
        16,
        &format!("{region}_{active}_deferred"),
    );
    assert!(
        large_first.live_bytes <= small_first.live_bytes + 8192,
        "{small_first}; {large_first}"
    );
    assert!(
        large_first.peak_bytes <= small_first.peak_bytes + 32 * 1024,
        "{small_first}; {large_first}"
    );
    assert!(
        large_first.bytes <= small_first.bytes + 64 * 1024,
        "{small_first}; {large_first}"
    );
    assert!(
        deferred.live_bytes <= small_first.live_bytes + 8192,
        "{small_first}; {deferred}"
    );
    assert!(
        deferred.peak_bytes <= small_first.peak_bytes + 32 * 1024,
        "{small_first}; {deferred}"
    );
    let (control, positive) =
        allocation::measure(&format!("{region}_{active}_dataset_copy_control"), || {
            vec![7_i32; 8192 * 64]
        });
    assert!(positive.blocks > 0, "{positive}");
    assert!(positive.live_bytes >= 8192 * 64 * 4, "{positive}");
    assert!(
        positive.peak_bytes > small.peak_bytes + 32 * 1024,
        "{positive}; {small}"
    );
    assert!(
        positive.peak_bytes > small_first.peak_bytes + 32 * 1024,
        "{positive}; {small_first}"
    );
    assert!(
        positive.live_bytes > small_first.live_bytes + 8192,
        "{positive}; {small_first}"
    );
    drop(control);
    assert!(large.blocks > small.blocks * 8, "{small}; {large}");
    assert!(large.bytes >= 512 * 64 * 4, "{large}");
    assert!(large.live_bytes < 32 * 1024, "{large}");
    assert!(
        large.live_bytes <= small.live_bytes + 8192,
        "{small}; {large}"
    );
    assert!(
        large.peak_bytes <= small.peak_bytes + 32 * 1024,
        "{small}; {large}"
    );
    assert!(
        large.bytes / 512 <= small.bytes / 16 + 16 * 1024,
        "{small}; {large}"
    );
}

/// Allocations during the first append and a subsequent append loop.
struct PersistentAppendMemory {
    /// Includes dataset lookup, appender construction, and retained handles after the first append.
    first: allocation::Measured,
    /// Includes repeated fixed batches and unrelated attribute commits with an active appender.
    warm: allocation::Measured,
}

/// Measures first and repeated 256-byte appends into an interior free hole.
///
/// Excludes fixture creation, file opening, free-section queries, and value
/// checks from both regions. The persistence threshold is 4096 bytes, and the free-section count
/// is bounded before and after the loop. The separate copy control allocates the large dataset's
/// payload and exceeds the permitted peak and retained-memory growth.
fn measure_persistent_appends(
    path: &Path,
    strategy: FileSpaceStrategy,
    active: bool,
    chunks: usize,
    appends: usize,
    region: &str,
) -> PersistentAppendMemory {
    const CHUNK: usize = 64;
    let initial = chunks * CHUNK;
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(4096)
        })
        .with_page_size(FileSpacePageSize::try_from(8192).unwrap()),
    );
    let target = builder.create_dataset("d");
    if initial == 0 {
        target.with_unallocated_storage(Datatype::i32(), &[0]);
    } else {
        target.with_data::<i32>(&vec![7; initial]);
    }
    target
        .with_chunks(&[CHUNK as u64])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("scratch")
        .with_data::<u8>(&vec![3; 2 * 1024 * 1024]);
    builder
        .create_dataset("ceiling")
        .with_data::<u8>(&vec![9; 8192]);
    builder.write(path).unwrap();
    let options = FileAccessProperties::new()
        .with_chunk_cache(ChunkCacheConfig::disabled())
        .with_sync_policy(SyncPolicy::OnClose);
    let file = File::open_rw_with_options(path, options).unwrap();
    file.root().delete("scratch").unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    if initial == 0 {
        assert_resource_index_unallocated(path);
    }
    let file = File::open_rw_with_options(path, options).unwrap();
    let ((mut dataset, mut buffer), first) =
        allocation::measure(&format!("{region}_first"), || {
            let mut dataset = file.dataset("d").unwrap();
            let mut buffer =
                active.then(|| file.dataset("d").unwrap().into_buffered_appender().unwrap());
            if let Some(buffer) = &mut buffer {
                buffer.append(&[7; CHUNK]).unwrap();
                buffer.flush().unwrap();
            } else {
                dataset.append(&[7; CHUNK]).unwrap();
            }
            (dataset, buffer)
        });
    assert!(first.blocks > 0, "{first}");
    assert!(first.bytes >= (CHUNK * 4) as u64, "{first}");
    assert!(first.live_bytes > 0, "{first}");
    let initialized = file.dataset("d").unwrap();
    assert_eq!(initialized.chunks().unwrap().len(), chunks + 1);
    assert_eq!(initialized.read::<i32>().unwrap(), vec![7; initial + CHUNK]);
    drop(initialized);
    let sections = file.reusable_free_sections().unwrap().section_count();
    assert!(sections <= 16, "sections before appends: {sections}");
    let length = std::fs::metadata(path).unwrap().len();
    let ((), measured) = allocation::measure(region, || {
        for round in 0..appends {
            if let Some(buffer) = &mut buffer {
                buffer.append(&[7; CHUNK]).unwrap();
                buffer.flush().unwrap();
                if (round + 1) % 16 == 0 {
                    file.dataset("ceiling")
                        .unwrap()
                        .set_attr("cycle", AttrValue::I32(i32::try_from(round + 1).unwrap()))
                        .unwrap();
                    file.commit().unwrap();
                }
            } else {
                dataset.append(&[7; CHUNK]).unwrap();
            }
            if (round + 1) % 8 == 0 {
                file.sync().unwrap();
            }
        }
    });
    assert!(measured.blocks >= appends as u64, "{measured}");
    assert!(measured.bytes >= (appends * CHUNK * 4) as u64, "{measured}");
    assert!(
        file.reusable_free_sections().unwrap().section_count() <= 16,
        "sections: {sections} -> {}",
        file.reusable_free_sections().unwrap().section_count()
    );
    assert!(std::fs::metadata(path).unwrap().len() <= length + 64 * 1024);
    assert_eq!(
        dataset.read::<i32>().unwrap(),
        vec![7; initial + (appends + 1) * CHUNK]
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read::<u8>().unwrap(),
        vec![9; 8192]
    );
    if let Some(buffer) = buffer {
        buffer.finish().unwrap();
        assert_eq!(
            test_util_hdf5::attr::attrs_map(file.dataset("ceiling").unwrap().attrs().unwrap())["cycle"],
            AttrValue::I32(i32::try_from(appends).unwrap())
        );
    }
    drop(dataset);
    file.close().unwrap();
    let file = File::open(path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![7; initial + (appends + 1) * CHUNK]
    );
    PersistentAppendMemory {
        first,
        warm: measured,
    }
}

fn assert_resource_index_unallocated(path: &Path) {
    let file = File::open(path).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.shape().unwrap(), [0]);
    let widths = FormatWidths::from_sizes(
        file.superblock().offset_size().get(),
        file.superblock().length_size().get(),
    )
    .unwrap();
    drop(dataset);
    drop(file);
    let bytes = std::fs::read(path).unwrap();
    let mut candidates = test_util::bytes::signature_offsets(&bytes, v2::SIGNATURE)
        .into_iter()
        .filter_map(|header_at| {
            hdf5_pure_metadata::__private::object_header::parse(
                &bytes,
                AccessMode::ReadOnly,
                header_at,
                widths,
            )
            .unwrap()
            .messages
            .into_iter()
            .find(|message| {
                message.msg_type == ParsedMessageType::DATA_LAYOUT
                    && matches!(
                        DataLayout::decode_prefix(&message.data, widths)
                            .unwrap()
                            .into_value()
                            .into_layout(),
                        DataLayout::Chunked {
                            index: ChunkIndexLayout::ExtensibleArray { .. },
                            ..
                        }
                    )
            })
            .map(|message| (header_at, message.data))
        })
        .collect::<Vec<_>>();
    assert_eq!(candidates.len(), 1);
    let (_, layout) = candidates.pop().unwrap();
    let (original, fields) = DataLayout::decode_prefix(&layout, widths)
        .unwrap()
        .into_value()
        .into_parts();
    assert!(matches!(
        original,
        DataLayout::Chunked {
            index: ChunkIndexLayout::ExtensibleArray { address: None, .. },
            ..
        }
    ));
    let Some(ChunkIndexFields::ExtensibleArray(field)) = fields else {
        panic!("expected Extensible Array address field");
    };
    assert_eq!(&layout[field.range()], &[u8::MAX; 8]);
}

#[rstest]
#[case::byte_arrays([0u8, 127, 128, 255, 42, 19, 5], "bounded_byte_array_append")]
#[case::ascii(FixedAscii::<7>::new("abcdefg").unwrap(), "bounded_ascii_append")]
fn fixed_element_appends_bound_memory_to_one_batch<T>(
    #[case] value: T,
    #[case] region: &str,
    #[values(2_097_152, 4_194_304)] count: usize,
) where
    T: H5Element + Debug + PartialEq,
{
    const MAX_PEAK_BYTES: u64 = 5 * 1_024 * 1_024;
    let region = format!("{region}_{count}");
    let values = vec![value; count];
    let (copied, control) =
        allocation::measure(&format!("{region}_copy_control"), || values.clone());
    assert_eq!(copied, values);
    let payload = size_of_val(values.as_slice()) as u64;
    assert!(control.peak_bytes >= payload, "{control}");
    drop(copied);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bounded-fixed.h5");
    Unlimited::new("values", &values[..1], 4_096).pure_create(&path);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    let mut target = file.dataset("values").unwrap();
    target.append::<T>(&[]).unwrap();
    let ((), measured) = allocation::measure(&region, || target.append(&values).unwrap());
    assert!(measured.bytes >= payload, "{measured}");
    assert!(measured.peak_bytes < MAX_PEAK_BYTES, "{measured}");
    assert!(
        measured.peak_bytes < control.peak_bytes,
        "append: {measured}; copy: {control}"
    );
    let mut expected = vec![value];
    expected.extend_from_slice(&values);
    assert_eq!(target.shape().unwrap(), [expected.len() as u64]);
    assert_eq!(target.read::<T>().unwrap(), expected);
    drop(target);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<T>().unwrap(),
        expected
    );
}

#[test]
fn byte_array_appends_borrow_input_instead_of_packing_a_full_batch() {
    const COUNT: usize = 262_144;
    allocation::assert_profiler_active("byte_array_append_profiler_control", 4_096);
    let values = vec![[0u8, 127, 128, 255, 42, 19, 5]; COUNT];
    let directory = tempfile::tempdir().unwrap();
    let measure_append = |name, typed| {
        let path = directory.path().join(name);
        Unlimited::new("values", &values[..0], 4_096).pure_create(&path);
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut target = file.dataset("values").unwrap();
        target.append(&values[..4_096]).unwrap();
        let ((), measured) = allocation::measure(name, || {
            if typed {
                target.append(&values).unwrap();
            } else {
                let packed = values.clone();
                target.append(&packed).unwrap();
            }
        });
        let mut expected = values[..4_096].to_vec();
        expected.extend_from_slice(&values);
        assert_eq!(target.shape().unwrap(), [expected.len() as u64]);
        assert_eq!(target.read::<[u8; 7]>().unwrap(), expected);
        drop(target);
        file.close().unwrap();
        let file = File::open(&path).unwrap();
        assert_eq!(
            file.dataset("values").unwrap().read::<[u8; 7]>().unwrap(),
            expected
        );
        measured
    };
    let borrowed = measure_append("borrowed_byte_append", true);
    let packed = measure_append("packed_byte_append", false);
    let payload = (COUNT * 7) as u64;
    assert!(borrowed.bytes >= payload, "{borrowed}");
    assert!(borrowed.peak_bytes < payload * 5 / 2, "{borrowed}");
    assert!(
        packed.bytes >= borrowed.bytes + payload,
        "borrowed: {borrowed}; packed: {packed}"
    );
    assert!(
        packed.peak_bytes >= borrowed.peak_bytes + payload / 2,
        "borrowed: {borrowed}; packed: {packed}"
    );
}

/// One in-place append allocates on the order of its own batch, not of the
/// dataset it grows.
///
/// This is the write path that runs many times over one file, so a per-call cost
/// that scales with what is already there is what turns a long append loop
/// quadratic. The measurement is of the *last* append, onto a dataset already
/// several hundred times the batch, so a term in the dataset's size cannot hide
/// in a term in the batch's.
#[test]
fn one_append_costs_its_batch_not_the_dataset() {
    const CHUNK_ELEMS: u64 = 512;
    const BATCH_BYTES: usize = CHUNK_ELEMS as usize * 8;
    const WARMUP_APPENDS: usize = 512;
    const DATASET_BYTES: usize = (WARMUP_APPENDS + 1) * BATCH_BYTES;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("growing.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("t")
        .with_data::<f64>(&[0.0f64; CHUNK_ELEMS as usize])
        .with_shape(&[CHUNK_ELEMS])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMS]);
    builder.write(&path).unwrap();

    let batch: Vec<f64> = (0..CHUNK_ELEMS).map(|i| i as f64).collect();
    {
        // One barrier at close, not one per append: an `fsync` apiece
        // would make this test's runtime, not its allocations, the thing to look
        // at (see `.config/nextest.toml`, which fails the run on either).
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut ds = file.dataset("t").unwrap();
        for _ in 0..WARMUP_APPENDS {
            ds.append(&batch).unwrap();
        }

        let ((), measured) = allocation::measure("append_in_place", || ds.append(&batch).unwrap());

        // The batch's own bytes are staged inside this measurement, so their size
        // is a floor a measurement of nothing cannot reach.
        assert!(
            measured.bytes >= BATCH_BYTES as u64,
            "the appended batch is not in this append's own measurement, so the \
             bounds below are measuring something other than the append: {measured}"
        );

        // Measured at 14 KiB and 28 allocations for a 4 KiB batch onto a 2 MiB
        // dataset: the batch staged and written, and the chunk index and object
        // header around it. The same append measured against datasets of 17,
        // 513 and 4,097 chunks costs 13.4, 14.3 and 15.3 KiB and 28 allocations
        // throughout. The growth is in the index's *depth*, not its size, so
        // eight batches' worth is a ceiling with room in it, and anything
        // proportional to the dataset (512 batches here) is far above it.
        assert!(
            measured.bytes < (BATCH_BYTES * 8) as u64,
            "one append must allocate on the order of its {BATCH_BYTES}-byte batch, \
             not of the {DATASET_BYTES}-byte dataset it grows: measured {measured}"
        );
        assert!(
            measured.blocks < 128,
            "one append must cost a bounded number of allocations, whatever the \
             dataset's size: measured {measured}"
        );
    }

    // The session is closed before reading: an open read-write file holds a lock
    // that a second open rejects on Windows.
    let file = File::open(&path).unwrap();
    let back = file.dataset("t").unwrap().read::<f64>().unwrap();
    // The dataset it was written with, plus the warmup appends and the measured
    // one.
    let mut expected = vec![0.0; CHUNK_ELEMS as usize];
    expected.extend(batch.repeat(WARMUP_APPENDS + 1));
    assert_eq!(back, expected);
}

/// Repeated staged appends do not retain memory per commit (issue #412).
///
/// A staged append relocates: the commit writes the new chunks, rebuilds the
/// dataset's chunk index and moves its object header. The report was that a
/// process doing this in a loop grew without bound, which would mean each commit
/// left something behind, such as a vacated index the engine still held or a batch it did
/// not release. On the bounded engine a commit holds only what it is building,
/// so what is live after a run of commits must not scale with their number, and
/// the peak of that run must be the scratch of *one* commit, not the sum
/// of them.
#[test]
fn repeated_staged_append_commits_retain_nothing_per_commit() {
    const DATASETS: usize = 4;
    const CHUNK_ELEMS: u64 = 512;
    const BATCH_BYTES: usize = CHUNK_ELEMS as usize * 8;
    const WARMUP_COMMITS: usize = 128;
    const MEASURED_COMMITS: usize = 64;
    const APPENDED_BYTES: usize = MEASURED_COMMITS * DATASETS * BATCH_BYTES;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("growing.h5");
    let batch = write_growing_fixture(&path, DATASETS, CHUNK_ELEMS);
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        for round in 0..WARMUP_COMMITS {
            commit_one_batch_per_dataset(&file, DATASETS, &batch);
            if (round + 1) % 16 == 0 {
                file.sync().unwrap();
            }
        }

        let ((), measured) = allocation::measure("staged_append_commits", || {
            for round in 0..MEASURED_COMMITS {
                commit_one_batch_per_dataset(&file, DATASETS, &batch);
                if (round + 1) % 16 == 0 {
                    file.sync().unwrap();
                }
            }
        });

        // Every batch is staged inside this region, so their sum is a floor a
        // measurement of nothing cannot reach.
        assert!(
            measured.bytes >= APPENDED_BYTES as u64,
            "the appended batches are not in the commits' own measurement, so the \
             bounds below are measuring something other than the commits: {measured}"
        );

        // Measured at 0 to 8 KiB live after 64 commits. A commit that kept even
        // one batch per dataset would leave 64 times this ceiling behind. One
        // that kept its rebuilt index would leave far more.
        assert!(
            measured.live_bytes < (2 * DATASETS * BATCH_BYTES) as u64,
            "{MEASURED_COMMITS} staged-append commits must not retain memory in \
             proportion to their number: measured {measured}"
        );

        // Measured at 115 KiB against 1 MiB appended. The peak is one commit's
        // scratch (four batches, the four rebuilt indexes and headers), and it
        // grows with the datasets' chunk count (218 KiB and 353 KiB after 512 and
        // 1024 warm-up commits), never with the number of commits measured. A run
        // that carried anything from one commit into the next would peak at the
        // sum of what it appended, above this ceiling four times over.
        assert!(
            measured.peak_bytes < (APPENDED_BYTES / 4) as u64,
            "the peak over {MEASURED_COMMITS} staged-append commits must be one \
             commit's scratch, not the {APPENDED_BYTES} bytes they appended \
             together: measured {measured}"
        );
    }

    // The session is closed before reading: an open read-write file holds a lock
    // that a second open rejects on Windows.
    assert_growing_fixture_contents(
        &path,
        DATASETS,
        CHUNK_ELEMS,
        WARMUP_COMMITS + MEASURED_COMMITS,
    );
}

/// `datasets` rank-1 unlimited f64 datasets of one `chunk_elems` chunk each, and
/// the batch the tests above append to them.
fn write_growing_fixture(path: &Path, datasets: usize, chunk_elems: u64) -> Vec<f64> {
    let mut builder = FileBuilder::new();
    let initial = vec![0.0f64; chunk_elems as usize];
    for i in 0..datasets {
        builder
            .create_dataset(&format!("d{i}"))
            .with_data::<f64>(&initial)
            .with_shape(&[chunk_elems])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[chunk_elems]);
    }
    builder.write(path).unwrap();
    (0..chunk_elems).map(|i| i as f64).collect()
}

/// One staged append of `batch` onto each dataset, then one commit: the loop
/// issue #412 describes.
fn commit_one_batch_per_dataset(file: &File, datasets: usize, batch: &[f64]) {
    for i in 0..datasets {
        file.dataset(&format!("d{i}"))
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(batch);
            })
            .unwrap();
    }
    file.commit().unwrap();
}

/// Checks every dataset's shape and complete initial and appended values.
fn assert_growing_fixture_contents(path: &Path, datasets: usize, chunk_elems: u64, commits: usize) {
    let file = File::open(path).unwrap();
    for i in 0..datasets {
        let dataset = file.dataset(&format!("d{i}")).unwrap();
        let mut expected = vec![0.0; chunk_elems as usize];
        let batch: Vec<_> = (0..chunk_elems).map(|index| index as f64).collect();
        expected.extend(batch.repeat(commits));
        assert_eq!(dataset.shape().unwrap(), &[expected.len() as u64]);
        assert_eq!(dataset.read::<f64>().unwrap(), expected);
    }
}
