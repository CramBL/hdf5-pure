use alloc::sync::Arc;
use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering;
use std::fs::OpenOptions;
use std::io::Seek as _;
use std::io::SeekFrom;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FixedArrayHeaderLocator;
use rstest::rstest;
use test_util::allocation;
use test_util::allocation::Measured;
use test_util::checksum;
use test_util::disk_log;
use test_util::disk_log::DiskOp;

use crate::File;
use crate::FileBuilder;
use crate::SyncPolicy;
use crate::edit::AppendOptions;
use crate::edit::AppendTarget;
use crate::edit::WriteEngine;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;

#[rstest]
#[case::one_chunk(1)]
#[case::batch(32)]
fn fixed_array_appends_bound_scratch_and_batch_metadata_io(#[case] chunks: u32) {
    let small = measure(1_024, chunks);
    let large = measure(65_536, chunks);
    assert!(
        large.peak_bytes <= small.peak_bytes + 4_096,
        "{small:?}; {large:?}"
    );
}

fn measure(entries: u64, chunks: u32) -> Measured {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bounded.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(entries * 4).unwrap()])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();
    let bytes = Arc::new(AtomicU64::new(0));
    let calls = Arc::new(AtomicU64::new(0));
    let mut engine =
        WriteEngine::open_prepared_counting(&path, Arc::clone(&bytes), Arc::clone(&calls))
            .unwrap()
            .into_engine();
    engine.set_sync_policy(SyncPolicy::OnClose);
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let target = ObjectPathBuf::parse("d").unwrap();
    engine.append_geometry(AppendTarget::Path(&target)).unwrap();
    let block = data_block(&engine);
    disk_log::start_write_ranges(2_048);
    let end = i32::try_from(chunks * 4).unwrap();
    let raw = (1..end).flat_map(i32::to_le_bytes).collect::<Vec<_>>();
    let region = format!("fixed_array_{entries}_{chunks}");
    let (result, measured) = allocation::measure(&region, || {
        engine.append_inplace_bytes(
            AppendTarget::Path(&target),
            AppendOptions::new(),
            None,
            &raw,
        )
    });
    result.unwrap();
    assert!(!disk_log::take_write_ranges().is_empty());
    assert_eq!(measured.live_bytes, 0, "{measured:?}");
    assert!(measured.peak_bytes < 32_768, "{measured:?}");
    assert!(measured.blocks > 0, "{measured:?}");
    let raw = (end..end * 2)
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    bytes.store(0, Ordering::Relaxed);
    calls.store(0, Ordering::Relaxed);
    disk_log::start();
    engine
        .append_inplace_bytes(
            AppendTarget::Path(&target),
            AppendOptions::new(),
            None,
            &raw,
        )
        .unwrap();
    let recording = disk_log::finish();
    let metadata = recording
        .operations
        .iter()
        .filter_map(|operation| match operation {
            DiskOp::Write { offset, bytes }
                if *offset < block.end().get()
                    && *offset + u64::try_from(bytes.len()).unwrap() > block.start().get() =>
            {
                Some(u64::try_from(bytes.len()).unwrap())
            }
            DiskOp::Write { .. } | DiskOp::SetLen(_) => None,
        })
        .collect::<Vec<_>>();
    let remaining_entries = 1_024 - u64::from(chunks);
    assert_eq!(
        metadata,
        [
            remaining_entries * u64::from(engine.context.widths().offsets.get())
                + u64::try_from(checksum::CHECKSUM).unwrap()
        ]
    );
    assert!(
        bytes.load(Ordering::Relaxed) < 65_536,
        "{entries}: {} bytes",
        bytes.load(Ordering::Relaxed)
    );
    assert!(
        calls.load(Ordering::Relaxed) < 80 + u64::from(chunks) * 2,
        "{entries}: {} calls",
        calls.load(Ordering::Relaxed)
    );
    bytes.store(0, Ordering::Relaxed);
    let control_region = format!("fixed_array_full_index_{entries}_{chunks}");
    let (control, control_measured) = allocation::measure(&control_region, || {
        engine
            .image()
            .read_exact_at(
                block.start().get(),
                usize::try_from(block.length()).unwrap(),
            )
            .unwrap()
    });
    assert_eq!(u64::try_from(control.len()).unwrap(), block.length());
    assert_eq!(bytes.load(Ordering::Relaxed), block.length());
    assert!(
        control_measured.peak_bytes >= block.length(),
        "{control_measured:?}"
    );
    assert!(control_measured.blocks > 0, "{control_measured:?}");
    if entries > 1_024 {
        assert!(control_measured.peak_bytes > 32_768, "{control_measured:?}");
    }
    drop(engine);
    let mut output = OpenOptions::new().write(true).open(&path).unwrap();
    output.seek(SeekFrom::Start(block.start().get())).unwrap();
    disk_log::start();
    disk_log::write_all(&mut output, block.start().get(), &control).unwrap();
    let control_recording = disk_log::finish();
    assert_eq!(
        control_recording.operations,
        [DiskOp::Write {
            offset: block.start().get(),
            bytes: control
        }]
    );
    assert!(block.length() > metadata.iter().sum::<u64>());
    drop(output);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..end * 2).collect::<Vec<_>>()
    );
    file.close().unwrap();
    measured
}

fn data_block(engine: &WriteEngine) -> FileRange {
    let header = *engine.located.first_key().unwrap();
    let widths = engine.context.widths();
    let addresses = engine.context.address_map();
    let region = WriteEngine::gather_oh_messages(
        &engine.image(),
        header.header_address(),
        addresses,
        widths,
    )
    .unwrap();
    let mut position = 0;
    let layout = loop {
        let record = region
            .v2_layout()
            .unwrap()
            .next_message(&region, position)
            .unwrap()
            .unwrap();
        if record.msg_type() == MessageType::DATA_LAYOUT {
            break DataLayout::decode_prefix(record.body(), widths)
                .unwrap()
                .into_value()
                .into_layout();
        }
        position = record.body_range().end;
    };
    let DataLayout::Chunked {
        index: ChunkIndexLayout::FixedArray {
            address: Some(address),
        },
        ..
    } = layout
    else {
        panic!("expected an allocated Fixed Array")
    };
    let locator = FixedArrayHeaderLocator::new(widths, addresses.effective_base(), address);
    let range = locator.parse_range().unwrap();
    let bytes = engine
        .image()
        .read_exact_at(
            range.start().get(),
            usize::try_from(range.length()).unwrap(),
        )
        .unwrap();
    locator
        .parse(FileRegion::new(range, &bytes).unwrap())
        .unwrap()
        .data_block()
        .unwrap()
        .range()
}
