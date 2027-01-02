use core::num::NonZeroU32;
use std::fs::File as StdFile;

use hdf5_pure::AttrValue;
use hdf5_pure::CharacterSet;
use hdf5_pure::CompoundTypeBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::MessageType as ParsedMessageType;
use hdf5_pure::StringPadding;
use hdf5_pure::{
    File, FileAccessProperties, FileBuilder, FileSpaceStrategy, MaxExtent, SyncPolicy,
};
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;
use test_util::allocation;
use test_util::object_header::Message;
use test_util::temp::TempPath;
use test_util::values::Xorshift32;
use test_util_hdf5::file_space;
use test_util_hdf5::storage;

/// Writing a chunked dataset costs a constant per chunk, and about one copy of
/// the data beyond the one the caller handed over.
///
/// The two bounds catch different things. The count catches a scratch `Vec` in
/// the per-chunk loop: the splitter kept three of them, one of which was a
/// coordinate vector no caller ever read. The byte bound catches a whole second
/// copy of the dataset, which is what the object-header sizing pass was making:
/// it built the entire data region to learn how long it would be, then dropped it
/// and built it again at the real address (issue #228).
#[test]
fn chunked_write_costs_a_constant_per_chunk() {
    const N0: usize = 1024 * 1024;
    const DATASET_BYTES: usize = N0 * 8;
    const CHUNK_ELEMS: u64 = 512;
    const CHUNKS: u64 = (N0 as u64) / CHUNK_ELEMS;

    const BLOCKS_PER_TWO_CHUNKS: u64 = 3;

    let data: Vec<f64> = (0..N0).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("write.h5");

    let ((), measured) = allocation::measure("chunked_write", || {
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("t")
            .with_data::<f64>(&data)
            .with_shape(&[N0 as u64])
            .with_chunks(&[CHUNK_ELEMS]);
        builder.write(&path).unwrap();
    });

    // The writer's own copy of the caller's data is in this measurement, so the
    // dataset's size is a floor a measurement of nothing cannot reach.
    assert!(
        measured.bytes >= DATASET_BYTES as u64,
        "the write's own copy of the data is not in this measurement, so the \
         bounds below are measuring something other than the write: {measured}"
    );

    // The bound includes the builder's staged elements, retained encoded chunks, and metadata.
    assert!(
        measured.bytes < (DATASET_BYTES * 7 / 2) as u64,
        "a chunked write may hold the dataset a small number of times over, not \
         one more: measured {measured} against a {DATASET_BYTES}-byte dataset"
    );

    // Measured at 1.06 allocations per chunk, and allowed half again. Two per
    // chunk (what this allowed first) is exactly what *one* restored scratch
    // `Vec` in the splitter loop costs, so a bound there absorbs the defect it
    // tests: the splitter kept three, and only restoring all three failed it.
    assert!(
        measured.blocks <= BLOCKS_PER_TWO_CHUNKS * CHUNKS / 2 + 256,
        "a chunked write must cost a small constant number of allocations per \
         chunk: measured {measured} over {CHUNKS} chunks, above the \
         {BLOCKS_PER_TWO_CHUNKS} per two chunks this bound allows"
    );

    // The file must still be the right file.
    let file = File::open(&path).unwrap();
    let back = file.dataset("t").unwrap().read::<f64>().unwrap();
    assert_eq!(back, data);
}

/// A filtered write builds one compressor, not one per chunk.
///
/// A zlib compressor holds ~300 KiB of hash tables, so building one per chunk
/// made writing this 8 MiB dataset allocate 743 MB, ninety times the data, and
/// by a wide margin the most expensive thing this crate did (issue #228). The
/// bound is on bytes because that is the axis a per-chunk codec moves. A count
/// bound alone would miss it, since the codec is a handful of allocations that
/// happen to be enormous.
#[test]
fn filtered_write_does_not_build_a_compressor_per_chunk() {
    const N0: usize = 1024 * 1024;
    const DATASET_BYTES: usize = N0 * 8;
    const CHUNK_ELEMS: u64 = 512;
    const CHUNKS: u64 = (N0 as u64) / CHUNK_ELEMS;

    let data: Vec<f64> = (0..N0).map(|i| i as f64).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deflate.h5");

    let ((), measured) = allocation::measure("filtered_write", || {
        let mut builder = FileBuilder::new();
        builder
            .create_dataset("t")
            .with_data::<f64>(&data)
            .with_shape(&[N0 as u64])
            .with_chunks(&[CHUNK_ELEMS])
            .with_deflate(DeflateLevel::Three);
        builder.write(&path).unwrap();
    });

    assert!(
        measured.bytes >= DATASET_BYTES as u64,
        "the write's own copy of the data is not in this measurement: {measured}"
    );

    // One compressor per chunk would be ~615 MiB here, seventy times this bound.
    assert!(
        measured.bytes < (DATASET_BYTES * 4) as u64,
        "a filtered write must build its compressor once, not per chunk: measured \
         {measured} against a {DATASET_BYTES}-byte dataset over {CHUNKS} chunks"
    );

    // The block limit also catches one allocation for each filter description per chunk.
    assert!(
        measured.blocks <= 7 * CHUNKS / 2 + 256,
        "filtered write allocated an extra block per chunk: {measured} over {CHUNKS} chunks"
    );

    let file = File::open(&path).unwrap();
    let back = file.dataset("t").unwrap().read::<f64>().unwrap();
    assert_eq!(back, data);
}

/// Writing variable-length strings copies the text into the heap collections it
/// has to end up in, and not into a per-element buffer on the way.
///
/// The writer is handed `&[&str]` and used to own each one before staging it: a
/// second copy of the whole payload, in one allocation per string: 4 MiB in
/// 32,768 blocks to write 4 MiB of text (issue #228). The count is the axis that
/// catches that defect, since a copy made one string at a time is one allocation
/// per string whatever it costs in bytes. The byte bound beside it is the one
/// that would still catch the same copy made in a single buffer.
#[test]
fn vlen_string_write_does_not_own_each_string_before_staging_it() {
    const N0: usize = 32 * 1024;
    const STR_LEN: usize = 128;
    const PAYLOAD_BYTES: usize = N0 * STR_LEN;

    // Built before the measurement: these are the caller's strings, and the
    // question is what the writer adds to them.
    let strings: Vec<String> = (0..N0).map(|i| format!("{i:0>STR_LEN$}")).collect();
    let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen.h5");

    let ((), measured) = allocation::measure("vlen_string_write", || {
        let mut builder = FileBuilder::new();
        builder.create_dataset("labels").with_vlen_strings(&refs);
        builder.write(&path).unwrap();
    });

    // The collections this write builds hold the payload, so its size is a floor
    // a measurement of nothing cannot reach.
    assert!(
        measured.bytes >= PAYLOAD_BYTES as u64,
        "the heap collections this write built are not in its own measurement, so \
         the bounds below are measuring something other than the write: {measured}"
    );

    // Measured at 104 allocations for 32,768 strings: the collections, the
    // reference vector, the file image and the object headers. One per string is
    // the defect.
    assert!(
        measured.blocks < (N0 / 8) as u64,
        "a variable-length string write must not allocate per string: measured \
         {measured} over {N0} strings"
    );

    // Measured at 1.57 copies of the payload: the heap collections it is written
    // into, and the file image assembled around them, with the 16-byte reference
    // per element beside those. One more whole copy (the caller's strings owned
    // before staging, however few allocations that took) is 2.8, and this bound
    // sits below it.
    assert!(
        measured.bytes < (PAYLOAD_BYTES * 2) as u64,
        "a variable-length string write may hold the payload about once, not one \
         time more: measured {measured} against a {PAYLOAD_BYTES}-byte payload"
    );

    // The file must still be the right file.
    let file = File::open(&path).unwrap();
    let back = file.dataset("labels").unwrap().read_string().unwrap();
    assert_eq!(back, strings);
}

/// Gathering writes does not copy what it has already gathered on every new one.
///
/// Chunks are placed one after another, so each new write starts exactly where
/// the last one ended. Merging that by building a fresh buffer and copying the
/// old one into it makes the gathering quadratic in the number of writes it
/// holds: filling the budget that way copies hundreds of megabytes to write one
/// (issue #288). Extending the pending run in place makes it linear.
///
/// Measured through one large append, not many small ones, because that
/// is what grows a single run to the whole gather budget: an append of this size
/// is split into one-megabyte batches, and within a batch the chunk writes are
/// contiguous and merge into one run that reaches the budget before it drains.
/// Many separate appends would not show it (each drains at its own barriers
/// while its run is still a few kilobytes), and a commit shows the same defect
/// but buries it under the header, link and index work that dominates at any
/// size worth measuring.
#[test]
fn gathering_writes_does_not_recopy_what_it_holds() {
    const CHUNK: usize = 512;
    const CHUNKS: usize = 1024;
    const RAW_BYTES: u64 = (CHUNK * CHUNKS * 8) as u64;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("buffered.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    builder
        .create_dataset("growing")
        .with_data::<f64>(&[1.0f64; CHUNK])
        .with_shape(&[CHUNK as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK as u64]);
    builder.write(&path).unwrap();

    // Built outside the region: this is the caller's buffer, not the library's.
    let batch: Vec<f64> = (0..CHUNK * CHUNKS).map(|i| (i % CHUNK) as f64).collect();
    // Scoped: a `Dataset` owns a handle on the session, so the session outlives
    // `file` itself and the append is only certainly on disk once both are gone.
    let measured = {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut ds = file.dataset("growing").unwrap();
        allocation::measure("gathered_append", || {
            ds.append(&batch).unwrap();
        })
        .1
    };

    // The appended data is in this measurement, so a measurement of nothing
    // cannot pass the ceiling below by default.
    assert!(
        measured.bytes >= RAW_BYTES,
        "the appended data is not in this measurement, so the bound below is \
         measuring something other than the append: {measured}"
    );

    // Measured at 5.2x the raw bytes when a pending run is extended in place, and
    // at 132x when each write rebuilds the run it lands in. The ceiling sits
    // between them with room on both sides, since the point is the scaling
    // curve, not one host's constant.
    assert!(
        measured.bytes < 32 * RAW_BYTES,
        "gathering must not recopy what it holds: measured {measured} against \
         {RAW_BYTES} bytes of appended data"
    );

    let file = File::open(&path).unwrap();
    let back = file.dataset("growing").unwrap().read::<f64>().unwrap();
    let mut expected = vec![1.0; CHUNK];
    expected.extend_from_slice(&batch);
    assert_eq!(back, expected);
}

/// A page buffer does not recopy what it holds when a write lands *inside* a run
/// it is already holding.
///
/// The companion to the bound above, through the configuration that reaches the
/// other fast path. `absorb` has two: extending a pending run at its end, which
/// one large append reaches by itself, and patching a write that falls wholly
/// inside a run already held, which needs a run grown to the byte budget and
/// then written into again. Only a buffer held *across* operations gets there
/// (every append here re-patches the object header and chunk index that the runs
/// before it left in the buffer), so the default gathering cannot bound this
/// path and this is the vehicle that can (issues #288 and #308).
#[test]
fn a_page_buffer_does_not_recopy_what_it_holds_across_operations() {
    const CHUNK: usize = 512;
    const APPENDS: usize = 256;
    const RAW_BYTES: u64 = (CHUNK * APPENDS * 8) as u64;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page_buffered.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::DEFAULT),
    );
    builder
        .create_dataset("growing")
        .with_data::<f64>(&[1.0f64; CHUNK])
        .with_shape(&[CHUNK as u64])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK as u64]);
    builder.write(&path).unwrap();

    // Built outside the region: this is the caller's buffer, not the library's.
    let batch: Vec<f64> = (0..CHUNK).map(|i| i as f64).collect();
    // Scoped: a `Dataset` owns a handle on the session, so the session outlives
    // `file` itself, and with a page buffer that is the difference between a
    // file with every append in it and one still holding them.
    let measured = {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new()
                .with_sync_policy(SyncPolicy::OnClose)
                .with_page_buffer_size(1 << 20),
        )
        .unwrap();
        let mut ds = file.dataset("growing").unwrap();
        allocation::measure("page_buffered_appends", || {
            for _ in 0..APPENDS {
                ds.append(&batch).unwrap();
            }
        })
        .1
    };

    // The appended data is in this measurement, so a measurement of nothing
    // cannot pass the ceiling below by default.
    assert!(
        measured.bytes >= RAW_BYTES,
        "the appended data is not in this measurement, so the bound below is \
         measuring something other than the appends: {measured}"
    );

    // Measured at 7.3x the raw bytes when a write inside a held run patches it in
    // place, and at 388x when each one rebuilds the run it lands in (7.7 MB
    // against 407 MB, to write one megabyte), nearly two orders of magnitude
    // apart, so this bound need not be tight to separate them.
    assert!(
        measured.bytes < 64 * RAW_BYTES,
        "a page buffer must not recopy what it holds: measured {measured} against \
         {RAW_BYTES} bytes of appended data"
    );

    let file = File::open(&path).unwrap();
    let back = file.dataset("growing").unwrap().read::<f64>().unwrap();
    let mut expected = vec![1.0; CHUNK];
    expected.extend(batch.repeat(APPENDS));
    assert_eq!(back, expected);
}

/// A write at least as large as the gather budget is issued directly.
///
/// Pending writes are flushed before the request is issued. This avoids copying
/// the entire payload into the gather buffer.
#[test]
fn a_write_larger_than_the_gather_budget_is_not_copied_into_it() {
    const ELEMS: usize = 2 * 1024 * 1024;
    const DATASET_BYTES: u64 = (ELEMS * 8) as u64;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big_commit.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("seed")
        .with_data::<f64>(&[1.0f64; 8])
        .with_shape(&[8]);
    builder.write(&path).unwrap();

    let data: Vec<f64> = (0..ELEMS).map(|i| i as f64).collect();
    let measured = {
        let file = File::open_rw(&path).unwrap();
        let root = file.root();
        let ((), m) = allocation::measure("big_staged_commit", || {
            root.create_dataset("big", |b| {
                b.with_data::<f64>(&data).with_shape(&[ELEMS as u64]);
            })
            .unwrap();
            file.commit().unwrap();
        });
        m
    };

    // The staged dataset is in this measurement, so a commit that did nothing
    // cannot reach this floor.
    assert!(
        measured.bytes >= DATASET_BYTES,
        "the staged dataset is not in this measurement: {measured}"
    );

    // Measured at 1.00x the dataset with the bypass and 2.00x without it: the
    // difference is exactly one more copy. Half again is ample headroom for the
    // headers and the link the commit also writes, and still nowhere near two.
    assert!(
        measured.bytes < DATASET_BYTES * 3 / 2,
        "a staged commit must not copy its data into the gather buffer as well: \
         measured {measured} against a {DATASET_BYTES}-byte dataset"
    );
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("big").unwrap();
    assert_eq!(dataset.shape().unwrap(), &[ELEMS as u64]);
    assert_eq!(dataset.read::<f64>().unwrap(), data);
    assert_eq!(
        file.dataset("seed").unwrap().read::<f64>().unwrap(),
        vec![1.0; 8]
    );
}

#[rstest]
#[case::streamed_flat(false, false, FileSpaceStrategy::None, "encoded_streamed_flat")]
#[case::buffered_flat(true, false, FileSpaceStrategy::None, "encoded_buffered_flat")]
#[case::streamed_page(false, false, FileSpaceStrategy::Page, "encoded_streamed_page")]
#[case::buffered_page(true, false, FileSpaceStrategy::Page, "encoded_buffered_page")]
#[case::streamed_deflate(false, true, FileSpaceStrategy::None, "encoded_streamed_deflate")]
#[case::buffered_deflate(true, true, FileSpaceStrategy::None, "encoded_buffered_deflate")]
#[case::streamed_page_deflate(
    false,
    true,
    FileSpaceStrategy::Page,
    "encoded_streamed_page_deflate"
)]
#[case::buffered_page_deflate(true, true, FileSpaceStrategy::Page, "encoded_buffered_page_deflate")]
fn encoded_chunk_finish_avoids_a_payload_sized_assembly_allocation(
    #[case] buffered: bool,
    #[case] filtered: bool,
    #[case] strategy: FileSpaceStrategy,
    #[case] region: &'static str,
) {
    const PAYLOAD: usize = 8 * 1024 * 1024;
    let data: Vec<_> = Xorshift32::new(NonZeroU32::new(0x9e37_79b9).unwrap())
        .take(PAYLOAD)
        .map(|value| value.to_le_bytes()[0])
        .collect();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    let dataset = builder.create_dataset("encoded");
    dataset.with_data::<u8>(&data).with_chunks(&[65_536]);
    if filtered {
        dataset.with_deflate(DeflateLevel::Three);
    }
    let destination = if buffered {
        OutputDestination::Buffered
    } else {
        let path = test_util::temp::temp_path("encoded");
        let file = StdFile::create(&path).unwrap();
        OutputDestination::Streamed { file, path }
    };
    let (output, measured) = allocation::measure(region, || destination.finish(builder));
    assert!(measured.bytes >= PAYLOAD as u64, "{measured}");
    let byte_budget = PAYLOAD * (if filtered { 21 } else { 6 } + 4 * usize::from(buffered)) / 4;
    let peak_budget = PAYLOAD * (if filtered { 10 } else { 6 } + 4 * usize::from(buffered)) / 4;
    assert!(
        measured.bytes < byte_budget as u64,
        "{measured} against {byte_budget} bytes"
    );
    assert!(
        measured.peak_bytes < peak_budget as u64,
        "{measured} against {peak_budget} bytes at peak"
    );
    let file = output.open();
    let dataset = file.dataset("encoded").unwrap();
    assert_eq!(dataset.shape().unwrap(), &[PAYLOAD as u64]);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![65_536]));
    assert_eq!(dataset.read_raw().unwrap(), data);
}

#[test]
fn writing_attributed_headers_has_bounded_allocations() {
    let mut builder = FileBuilder::new();
    let group = builder.create_group("group");
    group.set_attr("group_index", AttrValue::I32(17));
    group
        .create_dataset("data")
        .with_data::<i32>(&[3, 5, 8, 13])
        .with_chunks(&[2])
        .with_deflate(DeflateLevel::Three)
        .set_attr("dataset_index", AttrValue::I32(23));

    let (image, measured) = allocation::measure("attributed_headers", || builder.finish().unwrap());
    assert!(measured.live_bytes >= image.len() as u64, "{measured}");
    assert!(measured.blocks <= 206, "{measured}");

    let file = File::from_bytes(image).unwrap();
    let written_group = file.group("group").unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(written_group.attrs().unwrap())["group_index"],
        AttrValue::I32(17)
    );
    let dataset = written_group.dataset("data").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), [3, 5, 8, 13]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["dataset_index"],
        AttrValue::I32(23)
    );
}

#[rstest]
#[case::compact_inline("writer_compact_inline_attribute", 48_000, false, false)]
#[case::compact_committed("writer_compact_committed_attribute", 48_000, true, false)]
#[case::dense_inline("writer_dense_inline_attribute", 70_000, false, true)]
#[case::dense_committed("writer_dense_committed_attribute", 70_000, true, true)]
fn writing_large_attributes_has_bounded_allocations(
    #[case] region: &str,
    #[case] payload_len: u32,
    #[case] committed: bool,
    #[case] dense: bool,
) {
    let value = AttrValue::AsciiString("y".repeat(usize::try_from(payload_len).unwrap()));
    let mut builder = FileBuilder::new();
    if committed {
        builder.commit_datatype(
            "schema",
            Datatype::String(hdf5_pure::StringType::new(
                NonZeroU32::new(payload_len).unwrap(),
                StringPadding::NullPad,
                CharacterSet::Ascii,
            )),
        );
        builder.set_attr_committed("label", value.clone(), "schema");
    } else {
        builder.set_attr("label", value.clone());
    }

    let (image, measured) = allocation::measure(region, || builder.finish().unwrap());
    eprintln!("{region}: {measured}");
    let (block_budget, peak_budget) = if dense { (75, 225_000) } else { (40, 150_000) };
    assert!(measured.blocks <= block_budget, "{measured}");
    assert!(measured.bytes <= 300_000, "{measured}");
    assert!(measured.peak_bytes <= peak_budget, "{measured}");
    assert!(
        measured.live_bytes >= u64::try_from(image.len()).unwrap(),
        "{measured}"
    );
    assert_eq!(test_util::fractal_heap::has_fractal_heap(&image), dense);
    let file = File::from_bytes(image).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["label"],
        value
    );
}

#[test]
fn writing_a_large_referenced_datatype_has_bounded_allocations() {
    const MEMBER_COUNT: u32 = 512;
    const BYTE_BUDGET: u64 = 325 * 1024;
    let datatype: Datatype = (0..MEMBER_COUNT)
        .fold(CompoundTypeBuilder::new(), |builder, index| {
            builder.u32_field(format!("record_member_with_a_long_name_{index:03}"))
        })
        .build()
        .unwrap()
        .into();
    let data: Vec<_> = (0..MEMBER_COUNT).flat_map(u32::to_le_bytes).collect();
    let mut builder = FileBuilder::new();
    builder.commit_datatype("schema", datatype.clone());
    builder
        .create_dataset("typed")
        .with_raw_data(datatype.clone(), data.clone(), 1)
        .with_committed_datatype("schema");

    let (image, measured) =
        allocation::measure("referenced_datatype", || builder.finish().unwrap());
    assert!(measured.live_bytes >= image.len() as u64, "{measured}");
    assert!(measured.bytes < BYTE_BUDGET, "{measured}");

    let file = File::from_bytes(image.clone()).unwrap();
    let dataset = file.dataset("typed").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.read_raw().unwrap(), data);

    let address = storage::root_object_address(&file, &image, "schema");
    let superblock = file.superblock();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        usize::try_from(address.get()).unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
    )
    .unwrap();
    let [datatype, reference_count] = header.messages.as_slice() else {
        panic!("expected a datatype and a reference count");
    };
    assert_eq!(datatype.msg_type, ParsedMessageType::DATATYPE);
    assert!(datatype.data.len() > 16 * 1024);
    assert_eq!(
        reference_count.msg_type,
        ParsedMessageType::OBJECT_REFERENCE_COUNT
    );
    assert_eq!(reference_count.data, Message::reference_count(2).data);
}

enum OutputDestination {
    Buffered,
    Streamed { file: StdFile, path: TempPath },
}

impl OutputDestination {
    fn finish(self, builder: FileBuilder) -> WrittenOutput {
        match self {
            Self::Buffered => WrittenOutput::Buffered(builder.finish().unwrap()),
            Self::Streamed { file, path } => {
                builder.finish_to(file).unwrap();
                WrittenOutput::Streamed(path)
            }
        }
    }
}

enum WrittenOutput {
    Buffered(Vec<u8>),
    Streamed(TempPath),
}

impl WrittenOutput {
    fn open(&self) -> File {
        match self {
            Self::Buffered(bytes) => File::from_bytes(bytes.clone()).unwrap(),
            Self::Streamed(path) => File::open(path).unwrap(),
        }
    }
}
