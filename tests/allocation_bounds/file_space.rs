use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::RelativeAddress;
use hdf5_pure::{
    File, FileAccessProperties, FileBuilder, FileSpaceStrategy, MaxExtent, SyncPolicy,
};
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::EofAddress;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::write;
use rstest::rstest;
use test_util::allocation;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2;
use test_util::object_header::v2::{Header, HeaderFlags};
use test_util::widths::Widths;
use test_util_hdf5::file_space;

#[rstest]
#[case::flat(
    FileSpaceStrategy::FsmAggr,
    false,
    "flat_stats_poll",
    "flat_stats_control"
)]
#[case::page(
    FileSpaceStrategy::Page,
    false,
    "page_stats_poll",
    "page_stats_control"
)]
#[case::flat_reserve(
    FileSpaceStrategy::FsmAggr,
    true,
    "flat_reserve_poll",
    "flat_reserve_control"
)]
#[case::page_reserve(
    FileSpaceStrategy::Page,
    true,
    "page_reserve_poll",
    "page_reserve_control"
)]
#[case::aggregates(
    FileSpaceStrategy::Aggr,
    false,
    "aggregate_stats_poll",
    "aggregate_stats_control"
)]
fn reusable_space_stats_poll_without_allocating(
    #[case] strategy: FileSpaceStrategy,
    #[case] reserve: bool,
    #[case] region: &'static str,
    #[case] control: &'static str,
) {
    let directory = tempfile::tempdir().unwrap();
    let file =
        file_space::fragmented_session(&directory.path().join("fragmented.h5"), strategy, 32);
    if reserve {
        file.root()
            .create_dataset("log", |builder| {
                builder
                    .with_data::<i32>(&[])
                    .with_shape(&[0])
                    .with_chunks(&[64])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
        file.commit().unwrap();
        file.dataset("log").unwrap().append(&[1; 64]).unwrap();
    } else if strategy == FileSpaceStrategy::Aggr {
        file.root()
            .create_dataset("spare", |builder| {
                builder.with_data::<i32>(&[3; 4]);
            })
            .unwrap();
        file.commit().unwrap();
    }
    let sections = file.reusable_free_sections().unwrap();
    assert!(
        sections.section_count()
            >= if strategy == FileSpaceStrategy::Aggr {
                1
            } else {
                16
            }
    );
    let expected = file.reusable_space_stats().unwrap();
    assert_eq!(expected.reusable_free_bytes(), sections.free_bytes());
    allocation::assert_profiler_active(control, 1_024);
    let (observed, measured) = allocation::measure(region, || {
        let mut observed = expected;
        for _ in 0..10_000 {
            observed = core::hint::black_box(&file).reusable_space_stats().unwrap();
        }
        observed
    });
    assert_eq!(observed, expected);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
}

#[rstest]
#[case::small(4)]
#[case::large(64)]
fn page_commit_memory_accounts_for_extension_reads(#[case] chunks: usize) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("padded-extension.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(&path).unwrap();
    let capacity = pad_page_extension(&path, chunks);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    let mut dataset = file.dataset("keep").unwrap();
    dataset.set_attr("audit", AttrValue::I32(7)).unwrap();
    let name = format!("padded_page_commit_{chunks}");
    let ((), measured) = allocation::measure(&name, || file.commit().unwrap());
    assert!(measured.blocks > 0, "{measured}");
    assert!(measured.bytes >= capacity, "{measured}");
    assert!(measured.bytes < 2 * capacity + 350_000, "{measured}");
    assert!(measured.peak_bytes < 350_000, "{measured}");
    assert!(measured.live_bytes < 32_768, "{measured}");
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
    drop(dataset);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.dataset("keep").unwrap().attrs().unwrap()),
        alloc::collections::BTreeMap::from([("audit".to_owned(), AttrValue::I32(7))]),
    );
    file.close().unwrap();
}

fn pad_page_extension(path: &Path, chunks: usize) -> u64 {
    let file = File::open(path).unwrap();
    let mut superblock = file.superblock().clone();
    let info = file.file_space_info().unwrap().unwrap();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    file.close().unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    let start = bytes.len();
    let flags = HeaderFlags::CHUNK_SIZE_WIDTH;
    let nil = Message::nil(60_000);
    let piece = v2::continuation_chunk(core::slice::from_ref(&nil), flags);
    let mut header = Header::new()
        .flags(flags)
        .message(Message::new(
            MessageType::FILE_SPACE_INFO,
            &write::FileSpaceInfo::new(widths, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
        ))
        .message(
            Message::new(MessageType::UNKNOWN, &[0xA5; 13])
                .with_flags(test_util::object_header::MessageFlags::MARK_IF_UNKNOWN),
        )
        .message(nil);
    for _ in 1..chunks {
        header = header.continuation(0, &piece, Widths::EIGHT);
    }
    let header_len = header.build().len();
    let capacity = header_len + (chunks - 1) * piece.len();
    let end = (start + capacity).div_ceil(4_096) * 4_096;
    superblock.set_eof_address(EofAddress::new(u64::try_from(end).unwrap()));
    superblock.set_superblock_extension_address(Some(RelativeAddress::new(
        u64::try_from(start).unwrap(),
    )));
    let mut fields = hdf5_pure_core::__private::FileSpaceInfoFields::from(info);
    fields.version_1.as_mut().unwrap().eoa_pre_fsm = hdf5_pure::DecodedRelativeAddress::Defined(
        RelativeAddress::new(u64::try_from(end).unwrap()),
    );
    let info = fields.build();
    let mut header = Header::new()
        .flags(flags)
        .message(Message::new(
            MessageType::FILE_SPACE_INFO,
            &write::FileSpaceInfo::new(widths, &info)
                .unwrap()
                .to_bytes()
                .unwrap(),
        ))
        .message(
            Message::new(MessageType::UNKNOWN, &[0xA5; 13])
                .with_flags(test_util::object_header::MessageFlags::MARK_IF_UNKNOWN),
        )
        .message(Message::nil(60_000));
    let mut at = start + header_len;
    for _ in 1..chunks {
        header = header.continuation(at, &piece, Widths::EIGHT);
        at += piece.len();
    }
    bytes.extend(header.build());
    for _ in 1..chunks {
        bytes.extend_from_slice(&piece);
    }
    bytes.resize(end, 0);
    let encoded = write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[..encoded.len()].copy_from_slice(&encoded);
    std::fs::write(path, bytes).unwrap();
    u64::try_from(capacity).unwrap()
}

#[rstest]
#[case::four_megabytes(4_194_304)]
#[case::eight_megabytes(8_388_608)]
fn large_page_small_creation_bounds_padding_allocation(#[case] page: u64) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("large-page-padding.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
    );
    builder.write(&path).unwrap();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.root()
        .create_dataset("values", |builder| {
            builder.with_data::<i32>(&[3, 5, 7, 11]);
        })
        .unwrap();
    let name = format!("large_page_padding_commit_{page}");
    let ((), measured) = allocation::measure(&name, || file.commit().unwrap());
    assert!(measured.blocks > 0, "{measured}");
    assert!(measured.bytes >= 4_096, "{measured}");
    assert!(measured.peak_bytes < 524_288, "{measured}");
    assert!(measured.bytes < 1_048_576, "{measured}");
    assert!(measured.live_bytes < 131_072, "{measured}");
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [3, 5, 7, 11]
    );
    assert!(file.superblock().eof_address().get() >= 2 * page);
    assert!(
        file.persisted_free_sections()
            .unwrap()
            .unwrap()
            .free_bytes()
            > page
    );
    file.close().unwrap();
}
