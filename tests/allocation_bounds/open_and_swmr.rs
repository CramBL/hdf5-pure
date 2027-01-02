use hdf5_pure::{
    AttrValue, CreationOrder, File, FileAccessProperties, FileBuilder, FileCreateProperties,
    FileSpaceSettings, IterationOrder, Link, LinkPhaseChange, MaxExtent, SyncPolicy,
};
use test_util::allocation;
use test_util::bytes as test_bytes;
use test_util::fractal_heap::DIRECT_BLOCK_SIGNATURE;

/// Opening one child of a group costs the group's header, not one allocation per
/// child in it.
///
/// A group stores its children as one Link message each, and a lookup used to
/// build an entry with an owned name for every one of them before returning the
/// matching entry: 2,084 allocations and 310 KiB to open a single dataset
/// out of 1,024, paid again on the next open. That is what makes walking a group
/// quadratic in its size, and this is the rule that keeps the walk linear
/// (issue #228).
///
/// Three measurements, because the lookup is reached by three routes that are
/// separate code: a path from the file and a name within an opened group over
/// positioned I/O (`File::open`), and a path over an in-memory image
/// (`File::from_bytes`). Each route resolves through its own lookup path, so a
/// bound on one does not cover the other.
#[test]
fn opening_one_child_does_not_allocate_per_child_of_the_group() {
    const OBJECTS: usize = 1024;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("many.h5");
    let mut builder = FileBuilder::new();
    for i in 0..OBJECTS {
        builder
            .create_dataset(&format!("d{i:05}"))
            .with_data::<i32>(&[i as i32]);
    }
    builder.write(&path).unwrap();

    // The last child written, so the scan passes every link before it: the worst
    // case for a lookup that stops at its match, and the one where a per-child
    // cost cannot hide behind an early hit.
    let last = format!("d{:05}", OBJECTS - 1);
    let file = File::open(&path).unwrap();
    let buffered = File::from_bytes(std::fs::read(&path).unwrap()).unwrap();

    let (by_path, path_measured) =
        allocation::measure("child_by_path", || file.dataset(&last).unwrap());
    let (by_name, name_measured) =
        allocation::measure("child_by_name", || file.root().dataset(&last).unwrap());
    let (buffered_by_path, buffered_measured) =
        allocation::measure("child_by_path_buffered", || {
            buffered.dataset(&last).unwrap()
        });

    for (what, measured) in [
        ("by path", path_measured),
        ("in the group", name_measured),
        ("by path in a buffered file", buffered_measured),
    ] {
        // Measured at 18 allocations: the group's header, the opened dataset's
        // header, and its handful of messages. One per link is 1,026, and the
        // bound sits between the two, not near either.
        assert!(
            measured.blocks < (OBJECTS / 8) as u64,
            "opening one child {what} must not allocate per child of the group: \
             measured {measured} in a {OBJECTS}-child group"
        );

        // The other axis, which the count cannot see: the group's header is read
        // whole (about 30 stored bytes per child, so ~30 KiB here) because the
        // links must be scanned, but nothing may allocate several times over it.
        // The per-child entries this replaced cost ten times the header.
        assert!(
            measured.bytes < (OBJECTS * 128) as u64,
            "opening one child {what} must allocate about its group's header, not \
             a multiple of it: measured {measured} in a {OBJECTS}-child group"
        );

        // The handle each call returned (including its parsed object header) is
        // in this measurement, so its size is a floor a measurement of nothing
        // cannot reach.
        assert!(
            measured.live_bytes >= 128,
            "the handle this open returned is not in its own measurement, so the \
             bounds above are bounding something other than the open: {measured}"
        );
    }

    // Every handle must still be the right dataset.
    assert_eq!(by_path.read::<i32>().unwrap(), vec![(OBJECTS - 1) as i32]);
    assert_eq!(by_name.read::<i32>().unwrap(), vec![(OBJECTS - 1) as i32]);
    assert_eq!(
        buffered_by_path.read::<i32>().unwrap(),
        vec![(OBJECTS - 1) as i32]
    );
}

/// Verifies that opening and appending to a persisting FSM file keeps resident and peak memory
/// well below the file size, contrasted against a whole-file read control (issue #389).
#[test]
fn open_rw_of_a_persisting_fsm_file_does_not_allocate_the_file() {
    // 16 MiB in 32 KiB chunks, persisting its free-space managers under the
    // default FsmAggr strategy: the ordinary growing file of issue #389.
    const CHUNK_ELEMS: usize = 4096;
    const CHUNKS: usize = 512;
    const APPENDS: usize = 4;
    const BATCH_BYTES: u64 = (CHUNK_ELEMS * 8) as u64;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fsm.h5");
    let data: Vec<u64> = (0..(CHUNK_ELEMS * CHUNKS) as u64).collect();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    builder
        .create_dataset("samples")
        .with_data::<u64>(&data)
        .with_shape(&[data.len() as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK_ELEMS as u64]);
    builder.write(&path).unwrap();
    drop(data);

    let file_len = std::fs::metadata(&path).unwrap().len();
    let batch: Vec<u64> = (0..CHUNK_ELEMS as u64).collect();

    // One barrier at close, not one per append. This test measures
    // allocations, not `fsync` cadence.
    let access = FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose);

    let (file, bounded) = allocation::measure("bounded_open_rw_of_a_large_file", || {
        let file = File::open_rw_with_options(&path, access).unwrap();
        let mut ds = file.dataset("samples").unwrap();
        for _ in 0..APPENDS {
            ds.append(&batch).unwrap();
        }
        drop(ds);
        file
    });
    file.close().unwrap();
    let reopened = File::open(&path).unwrap();
    let dataset = reopened.dataset("samples").unwrap();
    let mut expected: Vec<_> = (0..(CHUNK_ELEMS * CHUNKS) as u64).collect();
    expected.extend(batch.repeat(APPENDS));
    assert_eq!(dataset.shape().unwrap(), &[expected.len() as u64]);
    assert_eq!(dataset.read::<u64>().unwrap(), expected);
    reopened.close().unwrap();

    // The appended batches are staged inside this measurement, so their bytes are
    // a floor a measurement of nothing cannot reach, and the session itself is
    // returned from the region, so its retained allocations are in `live_bytes`.
    assert!(
        bounded.bytes >= BATCH_BYTES * APPENDS as u64,
        "the appended batches are not in this measurement, so the ceilings below \
         are bounding something other than the session: {bounded}"
    );
    assert!(
        bounded.blocks > 0,
        "no allocation was recorded for the open at all, so this region saw none \
         of the work it names: {bounded}"
    );

    // A bounded session holds metadata plus the current append batch, independent of file length.
    assert!(
        bounded.live_bytes < file_len / 16,
        "a bounded session must not retain a copy of the {file_len}-byte file: \
         {bounded}"
    );
    assert!(
        bounded.peak_bytes < file_len / 8,
        "a bounded session must not build a copy of the {file_len}-byte file even \
         transiently: {bounded}"
    );

    let (whole_file, control) =
        allocation::measure("whole_file_copy_control", || std::fs::read(&path).unwrap());
    assert_eq!(
        whole_file.len() as u64,
        std::fs::metadata(&path).unwrap().len()
    );
    assert!(
        control.live_bytes > file_len,
        "whole-file read control must exceed {file_len} bytes: {control}"
    );
    drop(whole_file);
}

#[test]
fn file_open_bounds_memory_without_buffering_the_file() {
    const ELEMENTS: usize = 512 * 1024;
    const PAYLOAD_BYTES: u64 = (ELEMENTS * size_of::<f64>()) as u64;

    let data: Vec<f64> = (0..ELEMENTS).map(|index| index as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("positioned_open.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<f64>(&data)
        .with_shape(&[ELEMENTS as u64])
        .with_chunks(&[1024]);
    builder.write(&path).unwrap();
    drop(data);

    let (opened, measured) =
        allocation::measure("file_open_positioned", || File::open(&path).unwrap());
    assert!(opened.file_size() >= PAYLOAD_BYTES);
    assert_eq!(
        opened.dataset("values").unwrap().shape().unwrap(),
        [ELEMENTS as u64]
    );
    opened.close().unwrap();

    let (in_memory, control) = allocation::measure("file_open_in_memory_control", || {
        File::from_bytes(std::fs::read(&path).unwrap()).unwrap()
    });
    assert!(in_memory.file_size() >= PAYLOAD_BYTES);
    in_memory.close().unwrap();

    assert!(control.live_bytes >= PAYLOAD_BYTES, "{control}");
    assert!(control.peak_bytes >= PAYLOAD_BYTES, "{control}");
    assert!(measured.blocks > 0, "{measured}");
    assert!(measured.peak_bytes < 64 * 1024, "{measured}");
    assert!(measured.live_bytes < 16 * 1024, "{measured}");
}

#[test]
fn file_open_swmr_and_refresh_bound_memory_without_buffering_the_file() {
    const ELEMENTS: usize = 512 * 1024;
    const CHUNK: usize = 1024;
    const PAYLOAD_BYTES: u64 = (ELEMENTS * size_of::<f64>()) as u64;

    let data: Vec<f64> = (0..ELEMENTS).map(|index| index as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("positioned_swmr.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<f64>(&data)
        .with_shape(&[ELEMENTS as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK as u64]);
    builder.write(&path).unwrap();
    drop(data);

    let (mut reader, opened_measured) = allocation::measure("file_open_swmr_positioned", || {
        File::open_swmr(&path).unwrap()
    });
    assert!(reader.file_size() >= PAYLOAD_BYTES);
    assert_eq!(
        reader.dataset("values").unwrap().shape().unwrap(),
        [ELEMENTS as u64]
    );

    let appended: Vec<f64> = (ELEMENTS..ELEMENTS + CHUNK)
        .map(|index| index as f64)
        .collect();
    let writer = File::open_swmr_writer(&path).unwrap();
    writer.dataset("values").unwrap().append(&appended).unwrap();
    writer.close().unwrap();

    let ((), refresh_measured) = allocation::measure("file_refresh_swmr_positioned", || {
        reader.refresh().unwrap();
    });
    assert_eq!(
        reader.dataset("values").unwrap().shape().unwrap(),
        [(ELEMENTS + CHUNK) as u64]
    );
    assert_eq!(
        reader
            .dataset("values")
            .unwrap()
            .read_rows::<f64>(ELEMENTS as u64..(ELEMENTS + CHUNK) as u64)
            .unwrap(),
        appended
    );
    reader.close().unwrap();

    let (in_memory, control) = allocation::measure("file_open_swmr_in_memory_control", || {
        File::from_bytes(std::fs::read(&path).unwrap()).unwrap()
    });
    assert!(in_memory.file_size() >= PAYLOAD_BYTES);
    in_memory.close().unwrap();

    assert!(control.live_bytes >= PAYLOAD_BYTES, "{control}");
    assert!(control.peak_bytes >= PAYLOAD_BYTES, "{control}");
    assert!(opened_measured.blocks > 0, "{opened_measured}");
    assert!(opened_measured.peak_bytes < 64 * 1024, "{opened_measured}");
    assert!(opened_measured.live_bytes < 16 * 1024, "{opened_measured}");
    assert!(refresh_measured.bytes < 64 * 1024, "{refresh_measured}");
    assert!(
        refresh_measured.peak_bytes < 64 * 1024,
        "{refresh_measured}"
    );
    assert!(
        refresh_measured.live_bytes < 16 * 1024,
        "{refresh_measured}"
    );
}

#[test]
fn swmr_writer_keeps_memory_bounded_on_large_file_and_appends() {
    const CHUNK_ELEMS: u64 = 1024;
    const INITIAL_CHUNKS: usize = 2048;
    const APPEND_BATCHES: usize = 16;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large_swmr_writer.h5");
    {
        let seed = vec![1.0_f64; (CHUNK_ELEMS as usize) * INITIAL_CHUNKS];
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("values")
            .with_data::<f64>(&seed)
            .with_shape(&[CHUNK_ELEMS * INITIAL_CHUNKS as u64])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[CHUNK_ELEMS]);
        builder.write(&path).unwrap();
    }
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert!(file_len >= 16 * 1024 * 1024, "file_len={file_len}");

    let batch: Vec<f64> = (0..CHUNK_ELEMS).map(|value| value as f64).collect();
    let mut reader = File::open_swmr(&path).unwrap();

    let (writer, measured) = allocation::measure("swmr_writer_large_file_appends", || {
        let writer = File::open_swmr_writer_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut dataset = writer.dataset("values").unwrap();
        for _ in 0..APPEND_BATCHES {
            dataset.append(&batch).unwrap();
        }
        drop(dataset);
        writer
    });

    assert!(measured.blocks > 0, "{measured}");
    assert!(
        measured.bytes >= (APPEND_BATCHES as u64) * CHUNK_ELEMS * 8,
        "{measured}"
    );
    assert!(measured.live_bytes < file_len / 16, "{measured}");
    assert!(measured.peak_bytes < file_len / 8, "{measured}");
    writer.close().unwrap();

    reader.refresh().unwrap();
    let expected_len = CHUNK_ELEMS * (INITIAL_CHUNKS + APPEND_BATCHES) as u64;
    let dataset = reader.dataset("values").unwrap();
    assert_eq!(dataset.shape().unwrap(), [expected_len]);
    assert_eq!(
        dataset
            .read_rows::<f64>(expected_len - CHUNK_ELEMS..expected_len)
            .unwrap(),
        batch
    );
    drop(dataset);
    reader.close().unwrap();
}

#[test]
fn open_rw_oversize_checksummed_dense_group_bounds_peak_allocations() {
    let dir = tempfile::tempdir().unwrap();
    let [measured_512k, measured_2m] = [
        (512 * 1024, "open_rw_oversize_checksummed_dense_group_512k"),
        (
            2 * 1024 * 1024,
            "open_rw_oversize_checksummed_dense_group_2m",
        ),
    ]
    .map(|(block_size, region)| {
        let path = dir.path().join(format!("dense_{block_size}.h5"));
        std::fs::write(
            &path,
            test_util::modern::dense_group_with_checksummed_direct_block(block_size),
        )
        .unwrap();

        let ((file, first, tail), measured) = allocation::measure_with_control(region, 64, || {
            let file = File::open_rw(&path).unwrap();
            let first = file.dataset("first").unwrap();
            let tail = file.dataset("tail").unwrap();
            (file, first, tail)
        });
        assert_eq!(first.read::<i32>().unwrap(), [42]);
        assert_eq!(tail.read::<i32>().unwrap(), [99]);
        drop(first);
        drop(tail);
        file.close().unwrap();
        measured
    });

    for (block_size, measured) in [
        (512 * 1024u64, measured_512k),
        (2 * 1024 * 1024u64, measured_2m),
    ] {
        assert!(measured.blocks > 0, "{measured}");
        assert!(measured.bytes >= block_size, "{measured}");
        assert!(measured.live_bytes >= 128, "{measured}");
        assert!(measured.peak_bytes < 256 * 1024, "{measured}");
    }
    assert!(
        measured_2m.peak_bytes <= measured_512k.peak_bytes + 16 * 1024,
        "512 KiB: {measured_512k}; 2 MiB: {measured_2m}"
    );
}

#[test]
fn group_link_lookup_bounds_name_allocations() {
    const NAME_LEN: usize = 4096;

    let absent_name = "a".repeat(NAME_LEN);
    let mut short_builder = FileBuilder::new();
    short_builder.create_dataset("alpha").with_data(&[1_i32]);
    let short_file = File::from_bytes(short_builder.finish().unwrap()).unwrap();
    let short_root = short_file.root();
    assert_eq!(
        short_root.link("alpha").unwrap().unwrap().name().as_str(),
        Ok("alpha")
    );

    let (absent, absent_measured) = allocation::measure("group_link_absent_long_name", || {
        short_root.link(&absent_name).unwrap()
    });
    assert_eq!(absent, None);
    assert!(absent_measured.blocks > 0, "{absent_measured}");
    assert!(absent_measured.bytes < 1024, "{absent_measured}");
    drop(short_root);
    short_file.close().unwrap();

    let present_name = "p".repeat(NAME_LEN);
    let mut long_builder = FileBuilder::new();
    long_builder
        .create_dataset(&present_name)
        .with_data(&[1_i32]);
    let long_file = File::from_bytes(long_builder.finish().unwrap()).unwrap();
    let long_root = long_file.root();
    assert_eq!(
        long_root
            .link(&present_name)
            .unwrap()
            .unwrap()
            .name()
            .as_str(),
        Ok(present_name.as_str())
    );

    let (present, present_measured) = allocation::measure("group_link_present_long_name", || {
        long_root.link(&present_name).unwrap()
    });
    let present = present.expect("present link");
    assert_eq!(present.name().as_str(), Ok(present_name.as_str()));
    assert!(
        present_measured.live_bytes >= NAME_LEN as u64,
        "{present_measured}"
    );
    assert!(
        present_measured.bytes < (NAME_LEN * 2 + 1024) as u64,
        "{present_measured}"
    );
    drop(long_root);
    long_file.close().unwrap();
}

#[test]
fn compact_and_tracked_links_in_order_sort_in_place() {
    const LINKS: usize = 256;

    let mut compact_builder = FileBuilder::new();
    compact_builder.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(LinkPhaseChange::from_constants::<512, 0>())
            .with_root_group_link_creation_order(CreationOrder::Tracked),
    );
    for index in 0..LINKS {
        let shuffled = (index * 73) % LINKS;
        compact_builder
            .create_dataset(&format!("item_{shuffled:04}"))
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    let compact_file = File::from_bytes(compact_builder.finish().unwrap()).unwrap();
    let compact_root = compact_file.root();
    assert_eq!(compact_root.links().unwrap().count(), LINKS);

    let (compact_native, compact_native_measured) =
        allocation::measure("compact_links_native_open", || {
            compact_root.links().unwrap()
        });
    assert_eq!(compact_native.count(), LINKS);

    let (compact_by_name, compact_name_measured) =
        allocation::measure("compact_links_name_open", || {
            compact_root.links_in_order(IterationOrder::Name).unwrap()
        });
    assert!(
        compact_name_measured.blocks <= compact_native_measured.blocks + 4,
        "name: {compact_name_measured}; native: {compact_native_measured}"
    );
    let compact_names: Vec<String> = compact_by_name
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    let expected_names: Vec<String> = (0..LINKS).map(|index| format!("item_{index:04}")).collect();
    assert_eq!(compact_names, expected_names);

    let (compact_creation, compact_creation_measured) =
        allocation::measure("compact_links_creation_order_open", || {
            compact_root
                .links_in_order(IterationOrder::CreationOrder)
                .unwrap()
        });
    let expected_creation_names: Vec<String> = (0..LINKS)
        .map(|index| format!("item_{:04}", (index * 73) % LINKS))
        .collect();
    let compact_creation_links: Vec<Link> = compact_creation.collect::<Result<_, _>>().unwrap();
    assert_eq!(compact_creation_links.len(), LINKS);
    assert_eq!(
        compact_creation_links
            .iter()
            .map(Link::creation_order)
            .collect::<Vec<_>>(),
        (0..LINKS as u64).map(Some).collect::<Vec<_>>()
    );
    assert_eq!(
        compact_creation_links
            .iter()
            .map(|link| link.name().as_str().unwrap().to_owned())
            .collect::<Vec<_>>(),
        expected_creation_names
    );
    assert!(
        compact_creation_measured.live_bytes >= (LINKS * size_of::<Link>()) as u64,
        "{compact_creation_measured}"
    );
    assert!(
        compact_creation_measured.blocks <= compact_native_measured.blocks + LINKS as u64 + 2,
        "creation: {compact_creation_measured}; native: {compact_native_measured}"
    );
    assert!(
        compact_creation_measured.bytes
            < compact_native_measured.bytes + compact_creation_measured.live_bytes + 4096,
        "creation: {compact_creation_measured}; native: {compact_native_measured}"
    );
    assert!(
        compact_creation_measured.peak_bytes
            < compact_native_measured.peak_bytes + compact_creation_measured.live_bytes + 4096,
        "creation: {compact_creation_measured}; native: {compact_native_measured}"
    );

    drop(compact_root);
    compact_file.close().unwrap();

    let mut dense_builder = FileBuilder::new();
    dense_builder.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_root_group_link_creation_order(CreationOrder::Tracked),
    );
    for index in 0..LINKS {
        let shuffled = (index * 73) % LINKS;
        dense_builder
            .create_dataset(&format!("item_{shuffled:04}"))
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    let dense_file = File::from_bytes(dense_builder.finish().unwrap()).unwrap();
    let dense_root = dense_file.root();
    assert_eq!(dense_root.links().unwrap().count(), LINKS);

    let (dense_by_name, dense_name_measured) =
        allocation::measure("dense_tracked_links_name_open", || {
            dense_root.links_in_order(IterationOrder::Name).unwrap()
        });
    assert_eq!(dense_by_name.count(), LINKS);

    let (dense_by_creation, dense_creation_measured) =
        allocation::measure("dense_tracked_links_creation_order_open", || {
            dense_root
                .links_in_order(IterationOrder::CreationOrder)
                .unwrap()
        });
    assert!(
        dense_creation_measured.blocks <= dense_name_measured.blocks + 2,
        "creation: {dense_creation_measured}; name: {dense_name_measured}"
    );
    assert!(
        dense_creation_measured.peak_bytes <= dense_name_measured.peak_bytes + 4096,
        "creation: {dense_creation_measured}; name: {dense_name_measured}"
    );
    let dense_creation_links: Vec<Link> = dense_by_creation.collect::<Result<_, _>>().unwrap();
    assert_eq!(
        dense_creation_links
            .iter()
            .map(Link::creation_order)
            .collect::<Vec<_>>(),
        (0..LINKS as u64).map(Some).collect::<Vec<_>>()
    );
    assert_eq!(
        dense_creation_links
            .iter()
            .map(|link| link.name().as_str().unwrap().to_owned())
            .collect::<Vec<_>>(),
        expected_creation_names
    );

    drop(dense_root);
    dense_file.close().unwrap();
}

#[test]
fn dense_attrs_streaming_bounds_peak_heap_to_one_attribute_and_direct_block_cache() {
    const PAYLOAD_ELEMENTS: usize = 2_048;
    const PAYLOAD_BYTES: u64 = (PAYLOAD_ELEMENTS * size_of::<f64>()) as u64;

    let dir = tempfile::tempdir().unwrap();
    let [measured_64, measured_192] = [
        (64usize, "dense_attrs_streaming_large_payloads_64"),
        (192usize, "dense_attrs_streaming_large_payloads_192"),
    ]
    .map(|(attr_count, region)| {
        let total_payload_bytes = (attr_count as u64) * PAYLOAD_BYTES;
        let path = dir.path().join(format!("dense_attrs_{attr_count}.h5"));
        let mut expected_checksum = 0.0f64;
        {
            let mut builder = FileBuilder::new();
            for index in 0..attr_count {
                let value = index as f64 + 1.0;
                expected_checksum += value * 2.0;
                builder.set_attr(
                    &format!("payload_{index:03}"),
                    AttrValue::F64Array(vec![value; PAYLOAD_ELEMENTS]),
                );
            }
            builder.write(&path).unwrap();
        }
        let direct_blocks =
            test_bytes::signature_offsets(&std::fs::read(&path).unwrap(), DIRECT_BLOCK_SIGNATURE)
                .len();
        assert!(direct_blocks > 1, "direct_blocks={direct_blocks}");

        let file = File::open(&path).unwrap();
        assert_eq!(file.metadata_cache_stats(), None);
        let root = file.root();

        let ((count, checksum), streaming) = allocation::measure(region, || {
            let mut count = 0usize;
            let mut checksum = 0.0f64;
            for item in root.attrs().unwrap() {
                let attr = item.unwrap();
                let AttrValue::F64Array(values) = attr.value().unwrap() else {
                    panic!("expected F64Array for {}", attr.name());
                };
                assert_eq!(values.len(), PAYLOAD_ELEMENTS);
                checksum += values[0] + values[PAYLOAD_ELEMENTS - 1];
                count += 1;
            }
            (count, checksum)
        });
        assert_eq!(count, attr_count);
        assert_eq!(checksum.to_bits(), expected_checksum.to_bits());
        assert!(streaming.blocks > 0, "{streaming}");
        assert!(streaming.bytes >= total_payload_bytes, "{streaming}");
        assert!(streaming.peak_bytes < 512 * 1024, "{streaming}");
        assert_eq!(streaming.live_bytes, 0, "{streaming}");

        if attr_count == 192 {
            let (collected, eager) =
                allocation::measure("dense_attrs_eager_large_payloads_192_control", || {
                    root.attrs()
                        .unwrap()
                        .map(|item| {
                            let attr = item.unwrap();
                            (attr.name().to_owned(), attr.value().unwrap())
                        })
                        .collect::<Vec<_>>()
                });
            assert_eq!(collected.len(), attr_count);
            assert!(eager.peak_bytes >= total_payload_bytes, "{eager}");
            assert!(eager.live_bytes >= total_payload_bytes, "{eager}");
            assert!(
                streaming.peak_bytes < eager.peak_bytes / 4,
                "streaming: {streaming}; eager: {eager}"
            );
            drop(collected);
        }

        drop(root);
        file.close().unwrap();
        streaming
    });

    assert!(
        measured_192.peak_bytes <= measured_64.peak_bytes + 16 * 1024,
        "64 attrs: {measured_64}; 192 attrs: {measured_192}"
    );
    dir.close().unwrap();
}
