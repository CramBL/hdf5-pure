use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::{
    AttrValue, CharacterSet, Datatype, FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy,
    LengthWidth, MaxExtent, MessageType as CoreMessageType, OffsetWidth, PhysicalAddress,
    StringPadding, StringType, UserblockSize,
};
use hdf5_pure_format::__private::{
    AccessMode, DataspaceRecord, FormatWidths, ObjectHeaderContinuedChunkZero,
};
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::{AddressMap, PhysicalBytes};
use rstest::rstest;
use test_util::object_header::{Message, MessageType, v1 as v1_header};
use test_util::superblock::v0 as v0_superblock;
use test_util::widths::Widths;

use crate::edit::{WriteEngine, object_header};
use crate::object_path::ObjectPath;
use crate::source::BytesSource;
use crate::{
    File, FileAccessProperties, FileBuilder, FileCreateProperties, FileLocking,
    FreeSpaceManagerRole, LibVer, PersistedFreeSpacePolicy, RepackOptions,
};

#[rstest]
#[case::none_zero_base(FileSpaceSettings::none(), 0)]
#[case::none_userblock_512(FileSpaceSettings::none(), 512)]
#[case::none_userblock_4096(FileSpaceSettings::none(), 4_096)]
#[case::aggr_zero_base(FileSpaceSettings::aggr(), 0)]
#[case::aggr_userblock_512(FileSpaceSettings::aggr(), 512)]
#[case::fsm_aggr_nonpersistent(FileSpaceSettings::fsm_aggr().with_persistence(false).build(), 0)]
#[case::fsm_aggr_persistent_t1(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(), 0)]
#[case::fsm_aggr_persistent_t128(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(128).build(), 0)]
#[case::fsm_aggr_persistent_userblock_4096(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(), 4_096)]
#[case::page_nonpersistent_512(
    FileSpaceSettings::page()
        .with_persistence(false)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    0
)]
#[case::page_persistent_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    0
)]
#[case::page_persistent_512_userblock_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    512
)]
#[case::page_persistent_600(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(600).unwrap())
        .build(),
    0
)]
#[case::page_nonpersistent_4096(
    FileSpaceSettings::page()
        .with_persistence(false)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build(),
    4_096
)]
#[case::page_persistent_4096_t1(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build(),
    0
)]
#[case::page_persistent_4096_t128(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(128)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build(),
    4_096
)]
fn file_builder_places_all_headers_continuation_capable_and_within_sectors(
    #[case] settings: FileSpaceSettings,
    #[case] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("builder_sector_placement.h5");
    write_multi_object_file(&path, settings, userblock, None);

    let page_size =
        (settings.strategy() == FileSpaceStrategy::Page).then(|| settings.page_size().get());
    let paths = multi_object_paths();
    let observed = inspect_object_headers(&path, &paths, page_size);
    assert!(observed.iter().any(|&(_, len)| len > PHYSICAL_SECTOR_SIZE));
    assert!(observed.iter().any(|&(_, len)| len == 31));
    if settings.persist()
        && (settings.strategy() == FileSpaceStrategy::Page || settings.threshold() == 1)
    {
        assert_all_bytes_classified(
            &path,
            page_size,
            &["tiny_u8", "tiny_i32", "tiny_str", "shared_i32"],
        );
    }
}

#[rstest]
#[case::widths_2_2(OffsetWidth::Two, LengthWidth::Two, 19)]
#[case::widths_4_4(OffsetWidth::Four, LengthWidth::Four, 23)]
#[case::widths_4_8(OffsetWidth::Four, LengthWidth::Eight, 27)]
#[case::widths_8_8(OffsetWidth::Eight, LengthWidth::Eight, 31)]
fn file_builder_places_headers_within_sectors_across_offset_and_length_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] expected_min_chunk_zero: u64,
    #[values(0, 512, 4_096)] userblock: u64,
    #[values(
        FileSpaceStrategy::None,
        FileSpaceStrategy::FsmAggr,
        FileSpaceStrategy::Page
    )]
    strategy: FileSpaceStrategy,
) {
    let settings = match strategy {
        FileSpaceStrategy::None => FileSpaceSettings::none(),
        FileSpaceStrategy::Aggr => FileSpaceSettings::aggr(),
        FileSpaceStrategy::FsmAggr => FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
        FileSpaceStrategy::Page => FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .build(),
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("widths_sector_placement.h5");
    let widths = FormatWidths { offsets, lengths };
    write_multi_object_file(&path, settings, userblock, Some(widths));

    let page_size = (strategy == FileSpaceStrategy::Page).then_some(512);
    let paths = multi_object_paths();
    let observed = inspect_object_headers(&path, &paths, page_size);
    for &(_, len) in &observed {
        assert!(
            len >= expected_min_chunk_zero,
            "len={len} < {expected_min_chunk_zero}"
        );
    }
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::page_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build()
)]
#[case::page_4096(FileSpaceSettings::page().with_persistence(true).build())]
fn repack_places_all_headers_continuation_capable_and_within_sectors(
    #[case] settings: FileSpaceSettings,
) {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("source.h5");
    let output_path = dir.path().join("repacked.h5");
    write_multi_object_file(&source_path, FileSpaceSettings::none(), 0, None);

    crate::repack(
        &source_path,
        &output_path,
        &RepackOptions::new().with_file_space_settings(settings),
    )
    .unwrap();

    let page_size =
        (settings.strategy() == FileSpaceStrategy::Page).then(|| settings.page_size().get());
    let paths = multi_object_paths();
    inspect_object_headers(&output_path, &paths, page_size);
    if settings.persist() {
        assert_all_bytes_classified(
            &output_path,
            page_size,
            &["tiny_u8", "tiny_i32", "tiny_str", "shared_i32"],
        );
    }
}

#[test]
fn repack_upgrades_undersized_v1_root_to_continuation_capable_single_sector_v2_header() {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("v1_undersized.h5");
    let output_path = dir.path().join("repacked_v1.h5");

    let widths = Widths::FOUR;
    let mut btree = vec![0u8; 4 + 1 + 1 + 2 + 4 + 4];
    btree[..4].copy_from_slice(b"TREE");
    btree[4] = 0;
    btree[5] = 0;
    btree[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    btree[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut lheap = vec![0u8; 32];
    lheap[..4].copy_from_slice(b"HEAP");
    let sb_placeholder = v0_superblock::Superblock::new(widths).build();
    let root_addr = u64::try_from(sb_placeholder.len()).unwrap();
    let btree_addr = root_addr + 32;
    let lheap_addr = btree_addr + btree.len() as u64;
    let mut stab_body = Vec::with_capacity(8);
    stab_body.extend_from_slice(&u32::try_from(btree_addr).unwrap().to_le_bytes());
    stab_body.extend_from_slice(&u32::try_from(lheap_addr).unwrap().to_le_bytes());
    let root_oh = v1_header::Header::new()
        .message(Message::new(MessageType::SYMBOL_TABLE, &stab_body))
        .build();
    assert_eq!(root_oh.len(), 32);

    let eof = lheap_addr + lheap.len() as u64;
    let sb = v0_superblock::Superblock::new(widths)
        .eof_address(eof)
        .root_group(0, root_addr)
        .build();
    assert_eq!(sb.len(), sb_placeholder.len());

    let mut image = Vec::with_capacity(usize::try_from(eof).unwrap());
    image.extend_from_slice(&sb);
    image.extend_from_slice(&root_oh);
    image.extend_from_slice(&btree);
    image.extend_from_slice(&lheap);
    std::fs::write(&source_path, &image).unwrap();

    crate::repack(&source_path, &output_path, &RepackOptions::new()).unwrap();
    let observed = inspect_object_headers(&output_path, &["/"], None);
    assert_eq!(observed.len(), 1);
    assert!(observed[0].1 >= 31);
}

#[test]
fn file_builder_classifies_whole_skipped_page_on_non_512_page_size_as_large() {
    const PAGE: u64 = 600;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page_600_whole_skip.h5");
    let settings = FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap())
        .build();
    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    builder
        .create_dataset("large_prefix")
        .with_data::<i32>(&[1, 2, 3, 4])
        .set_attr("pad", AttrValue::String("a".repeat(1_250)));
    builder
        .create_dataset("skipped_target")
        .with_data::<i32>(&[5, 6, 7, 8])
        .set_attr("pad", AttrValue::String("b".repeat(380)));
    builder.write(&path).unwrap();

    let observed =
        inspect_object_headers(&path, &["/", "large_prefix", "skipped_target"], Some(PAGE));
    assert_eq!(observed[2].0.get(), 3_072);

    let file = File::open(&path).unwrap();
    let report = file.persisted_free_sections().unwrap().unwrap();
    let mut saw_whole_skipped_page = false;
    let mut saw_next_page_prefix = false;
    for manager in report.managers() {
        for section in manager.free_sections().sections() {
            let start = section.address().get();
            let len = section.length().get();
            if manager.role() == FreeSpaceManagerRole::PageSmallMetadata {
                assert!(
                    len < PAGE,
                    "small metadata section exceeds page size: ({start}, {len})"
                );
                assert_eq!(
                    start / PAGE,
                    (start + len - 1) / PAGE,
                    "small metadata section crosses page boundary: ({start}, {len})"
                );
                if (start, len) == (3_000, 72) {
                    saw_next_page_prefix = true;
                }
            }
            if manager.role() == FreeSpaceManagerRole::PageLargeGeneric
                && (start, len) == (2_400, PAGE)
            {
                saw_whole_skipped_page = true;
            }
        }
    }
    assert!(saw_whole_skipped_page);
    assert!(saw_next_page_prefix);
    file.close().unwrap();
    assert_all_bytes_classified(&path, Some(PAGE), &[]);
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr().with_persistence(true).build())]
#[case::page_4096(FileSpaceSettings::page().with_persistence(true).build())]
#[case::page_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build()
)]
fn editing_file_builder_objects_performs_zero_relocations_and_single_sector_first_splits(
    #[case] settings: FileSpaceSettings,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edit_zero_reloc.h5");
    write_multi_object_file(&path, settings, 0, None);

    let editable_paths = [
        "/",
        "empty_group",
        "nested",
        "nested/deep_empty",
        "tiny_u8",
        "tiny_i32",
        "tiny_str",
        "shared_i32",
        "ds00",
        "ds05",
        "nested/leaf_ds",
    ];
    let page_size =
        (settings.strategy() == FileSpaceStrategy::Page).then(|| settings.page_size().get());
    let before = inspect_object_headers(&path, &editable_paths, page_size);

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new()
                .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
        )
        .unwrap();
        let long_value = AttrValue::String("a".repeat(220));
        file.root()
            .set_attr("root_split", long_value.clone())
            .unwrap();
        file.group("empty_group")
            .unwrap()
            .set_attr("grp_split", long_value.clone())
            .unwrap();
        file.group("nested")
            .unwrap()
            .set_attr("nested_split", long_value.clone())
            .unwrap();
        file.group("nested/deep_empty")
            .unwrap()
            .set_attr("deep_split", long_value.clone())
            .unwrap();
        file.dataset("ds00")
            .unwrap()
            .set_attr("ds00_split", long_value.clone())
            .unwrap();
        file.dataset("ds05")
            .unwrap()
            .set_attr("ds05_split", long_value.clone())
            .unwrap();
        file.dataset("nested/leaf_ds")
            .unwrap()
            .set_attr("leaf_split", long_value)
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    {
        let mut engine = WriteEngine::open_rw(
            &path,
            crate::source::MetadataCacheConfig::disabled(),
            FileLocking::Enabled,
            PersistedFreeSpacePolicy::Strict,
        )
        .unwrap();
        for committed_path in ["tiny_u8", "tiny_i32", "tiny_str", "shared_i32"] {
            engine
                .set_dataset_attr(
                    &crate::object_path::ObjectPathBuf::parse(committed_path).unwrap(),
                    "ct_split",
                    AttrValue::String("b".repeat(160)),
                )
                .unwrap();
        }
        engine.commit().unwrap();
        engine.close_session(false).unwrap();
    }

    let bytes = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    let widths = file.widths();
    let address_map = AddressMap::from_effective_base(file.superblock().base_address());
    let source = BytesSource::new(&bytes);
    for (&object_path, &(addr_before, _)) in editable_paths.iter().zip(&before) {
        let addr_after = resolve_object_address(&file, &bytes, object_path);
        assert_eq!(
            addr_after, addr_before,
            "object {object_path:?} relocated on first edit under {settings:?}"
        );
        let chunks =
            object_header::read_oh_chunks(&source, addr_after, address_map, widths).unwrap();
        assert!(
            chunks.len() >= 2,
            "object {object_path:?} should have split into chunk 0 and continuation chunk"
        );
        let chunk_zero = chunks[0].span;
        assert!(
            chunk_zero.within_single_physical_sector(),
            "chunk 0 of {object_path:?} straddles a 512-byte sector: {chunk_zero:?}"
        );
        for continuation in &chunks[1..] {
            if continuation.span.length() <= PHYSICAL_SECTOR_SIZE {
                assert!(
                    continuation.span.within_single_physical_sector(),
                    "continuation chunk of {object_path:?} straddles a 512-byte sector: {:?}",
                    continuation.span
                );
            }
        }
    }
    file.close().unwrap();
    if settings.persist() {
        assert_all_bytes_classified(
            &path,
            page_size,
            &["tiny_u8", "tiny_i32", "tiny_str", "shared_i32"],
        );
    }
}

fn write_multi_object_file(
    path: &Path,
    settings: FileSpaceSettings,
    userblock: u64,
    widths: Option<FormatWidths>,
) {
    let mut builder = FileBuilder::new();
    let mut properties = FileCreateProperties::new()
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    if userblock != 0 {
        properties = properties.with_userblock(UserblockSize::try_from(userblock).unwrap());
    }
    if let Some(widths) = widths {
        properties = properties
            .with_offset_width(widths.offsets)
            .with_length_width(widths.lengths);
    }
    builder.with_create_properties(properties);

    builder.commit_datatype("tiny_u8", Datatype::u8());
    builder.commit_datatype("tiny_i32", Datatype::i32());
    builder.commit_datatype(
        "tiny_str",
        Datatype::String(StringType::new(
            NonZeroU32::new(4).unwrap(),
            StringPadding::NullTerminate,
            CharacterSet::Ascii,
        )),
    );
    builder.commit_datatype("shared_i32", Datatype::i32());

    let empty = builder.create_group("empty_group").finish();
    builder.add_group(empty);

    let mut nested = builder.create_group("nested");
    let deep_empty = nested.create_group("deep_empty").finish();
    nested.add_group(deep_empty);
    nested
        .create_dataset("leaf_ds")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_committed_datatype("/shared_i32");
    let nested = nested.finish();
    builder.add_group(nested);

    for index in 0..8usize {
        let ds = builder.create_dataset(&format!("ds{index:02}"));
        ds.with_data::<i32>(&[i32::try_from(index).unwrap(); 8]);
        if index % 2 == 0 {
            ds.with_chunks(&[4]);
        }
    }

    let wide = builder.create_dataset("wide_header");
    wide.with_data::<i32>(&[42, 43]);
    wide.set_attr("padding", AttrValue::String("w".repeat(520)));

    builder.write(path).unwrap();
}

fn multi_object_paths() -> [&'static str; 16] {
    [
        "/",
        "empty_group",
        "nested",
        "nested/deep_empty",
        "tiny_u8",
        "tiny_i32",
        "tiny_str",
        "shared_i32",
        "ds00",
        "ds01",
        "ds02",
        "ds03",
        "ds04",
        "ds05",
        "ds06",
        "wide_header",
    ]
}

fn resolve_object_address(file: &File, bytes: &[u8], path: &str) -> PhysicalAddress {
    let address = if path == "/" {
        file.root().header_address().unwrap()
    } else if let Ok(group) = file.group(path) {
        group.header_address().unwrap()
    } else if let Ok(dataset) = file.dataset(path) {
        dataset.header_address().unwrap()
    } else {
        group_v2::resolve_path_any_from_bytes(
            PhysicalBytes::new(
                bytes,
                AddressMap::from_effective_base(file.superblock().base_address()),
            ),
            AccessMode::ReadOnly,
            file.superblock(),
            file.widths(),
            &ObjectPath::parse(path).unwrap(),
        )
        .unwrap()
    };
    PhysicalAddress::new(address)
}

fn inspect_object_headers(
    path: &Path,
    object_paths: &[&str],
    page_size: Option<u64>,
) -> Vec<(PhysicalAddress, u64)> {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let widths = file.widths();
    let base = file.superblock().base_address();
    let address_map = AddressMap::from_effective_base(base);
    let source = BytesSource::new(&bytes);

    let mut out = Vec::with_capacity(object_paths.len());
    for &object_path in object_paths {
        let phys = resolve_object_address(&file, &bytes, object_path);
        let chunks = object_header::read_oh_chunks(&source, phys, address_map, widths).unwrap();
        assert_eq!(chunks.len(), 1, "expected single chunk for {object_path:?}");
        let span = chunks[0].span;
        let min_chunk_zero = ObjectHeaderContinuedChunkZero::minimum_chunk_len(
            chunks[0].props(),
            widths,
            0,
        )
        .unwrap() as u64;
        assert!(
            span.length() >= min_chunk_zero,
            "{object_path:?} header length {} < minimum continuation-capable chunk 0 length {min_chunk_zero}",
            span.length()
        );
        if span.length() <= PHYSICAL_SECTOR_SIZE {
            let start = span.start().get();
            let last = span.end().get() - 1;
            assert_eq!(
                start / PHYSICAL_SECTOR_SIZE,
                last / PHYSICAL_SECTOR_SIZE,
                "{object_path:?} header {span:?} straddles a 512-byte physical sector"
            );
            assert!(span.within_single_physical_sector());
        }
        if let Some(page) = page_size {
            let rel_start = span.start().get() - base.get();
            let rel_last = span.end().get() - base.get() - 1;
            if span.length() < page {
                assert_eq!(
                    rel_start / page,
                    rel_last / page,
                    "{object_path:?} header {span:?} straddles a {page}-byte page"
                );
            } else {
                assert_eq!(
                    rel_start % page,
                    0,
                    "{object_path:?} large header {span:?} is not aligned to {page}-byte page"
                );
            }
        }
        out.push((phys, span.length()));
    }
    file.close().unwrap();
    out
}

fn assert_all_bytes_classified(path: &Path, page_size: Option<u64>, committed_paths: &[&str]) {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let base = file.address_map().effective_base().get();
    let widths = file.widths();
    let address_map = AddressMap::from_effective_base(file.superblock().base_address());
    let source = BytesSource::new(&bytes);
    let mut unknown = Vec::new();
    for &committed_path in committed_paths {
        let phys = resolve_object_address(&file, &bytes, committed_path);
        for chunk in object_header::read_oh_chunks(&source, phys, address_map, widths).unwrap() {
            unknown.push((chunk.span.start().get(), chunk.span.length()));
        }
    }
    if let Some(page) = page_size
        && let Some(report) = file.persisted_free_sections().unwrap()
    {
        for manager in report
            .managers()
            .iter()
            .filter(|manager| manager.role() == FreeSpaceManagerRole::PageLargeGeneric)
        {
            for section in manager.free_sections().sections() {
                let start = section.address().get();
                let end = section.end_address().get();
                let aligned_start = start.next_multiple_of(page);
                let aligned_end = end / page * page;
                if aligned_start >= aligned_end {
                    unknown.push((base + start, end - start));
                } else {
                    if start < aligned_start {
                        unknown.push((base + start, aligned_start - start));
                    }
                    if aligned_end < end {
                        unknown.push((base + aligned_end, end - aligned_end));
                    }
                }
            }
        }
    }
    unknown.sort_unstable();
    let mut expected: Vec<(u64, u64)> = Vec::new();
    for (start, length) in unknown {
        if let Some((_, size)) = expected
            .last_mut()
            .filter(|(previous, size)| *previous + *size == start)
        {
            *size += length;
        } else {
            expected.push((start, length));
        }
    }
    file.close().unwrap();
    let engine = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    engine.storage_snapshot().assert_classified(&expected);
}

fn inspect_chunk_zero_messages_and_dataspace_tail(
    path: &Path,
    dataset_path: &str,
) -> (Vec<CoreMessageType>, u64, u64, u64) {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let widths = file.widths();
    let address_map = AddressMap::from_effective_base(file.superblock().base_address());
    let source = BytesSource::new(&bytes);
    let phys = resolve_object_address(&file, &bytes, dataset_path);
    let chunks = object_header::read_oh_chunks(&source, phys, address_map, widths).unwrap();
    assert_eq!(
        chunks.len(),
        1,
        "expected single chunk for {dataset_path:?}"
    );
    let root = &chunks[0];
    let (region, mut position) = root.message_region();
    let mut types = Vec::new();
    let mut dataspace_dim_phys = None;
    while let Some(record) = root.next_record(position).unwrap() {
        let range = record.range();
        position = range.end;
        let msg_type = record.msg_type();
        if msg_type == CoreMessageType::DATASPACE {
            let parsed =
                DataspaceRecord::decode(record.body_with_origin(), widths.lengths).unwrap();
            let dim_offset = parsed.dimension_fields().start as u64;
            let body_start_in_chunk =
                root.span.length() - 4 - region.len() as u64 + record.body_range().start as u64;
            dataspace_dim_phys = Some(root.span.start().get() + body_start_in_chunk + dim_offset);
        }
        types.push(msg_type);
    }
    let chunk_end = root.span.end().get();
    let chunk_len = root.span.length();
    file.close().unwrap();
    (types, dataspace_dim_phys.unwrap(), chunk_end, chunk_len)
}

fn write_extensible_dataset_suite(
    path: &Path,
    settings: FileSpaceSettings,
    userblock: u64,
    extra_attr_len: usize,
) {
    let mut builder = FileBuilder::new();
    if userblock != 0 {
        let properties =
            FileCreateProperties::new().with_userblock(UserblockSize::try_from(userblock).unwrap());
        builder.with_create_properties(properties);
    }
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    let attr_payload = "x".repeat(extra_attr_len);
    let unlimited = builder.create_dataset("unlimited");
    unlimited
        .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    for idx in 0..6 {
        unlimited.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("v{idx}_{attr_payload}")),
        );
    }
    let finite = builder.create_dataset("finite");
    finite
        .with_data::<i32>(&[10, 20, 30, 40])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(32).unwrap()]);
    for idx in 0..6 {
        finite.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("f{idx}_{attr_payload}")),
        );
    }
    let single_chunk = builder.create_dataset("single_chunk");
    single_chunk
        .with_data::<u32>(&[7, 8])
        .with_chunks(&[8])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()]);
    for idx in 0..6 {
        single_chunk.set_attr(
            &format!("meta_{idx}"),
            AttrValue::String(format!("s{idx}_{attr_payload}")),
        );
    }
    builder
        .create_dataset("fixed_chunked")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[2])
        .set_attr("tag", AttrValue::String("fixed".into()));
    builder
        .create_dataset("contiguous")
        .with_data::<i32>(&[5, 6, 7, 8])
        .set_attr("tag", AttrValue::String("contig".into()));
    builder.write(path).unwrap();
}

#[rstest]
#[case::none_ub0(FileSpaceSettings::none(), 0)]
#[case::none_ub512(FileSpaceSettings::none(), 512)]
#[case::none_ub4096(FileSpaceSettings::none(), 4_096)]
#[case::aggr_ub0(FileSpaceSettings::aggr(), 0)]
#[case::aggr_ub512(FileSpaceSettings::aggr(), 512)]
#[case::fsm_aggr_nonpersistent(FileSpaceSettings::fsm_aggr().with_persistence(false).build(), 0)]
#[case::fsm_aggr_persistent_t1(
    FileSpaceSettings::fsm_aggr()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    0
)]
#[case::fsm_aggr_persistent_ub4096(
    FileSpaceSettings::fsm_aggr()
        .with_persistence(true)
        .with_threshold(1)
        .build(),
    4_096
)]
#[case::page_512_persistent(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    0
)]
#[case::page_512_ub512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    512
)]
#[case::page_600_persistent(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(600).unwrap())
        .build(),
    0
)]
#[case::page_4096_nonpersistent(
    FileSpaceSettings::page()
        .with_persistence(false)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build(),
    4_096
)]
#[case::page_4096_persistent(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(1)
        .with_page_size(FileSpacePageSize::DEFAULT)
        .build(),
    0
)]
fn file_builder_places_extensible_dataspace_last_with_single_sector_tail(
    #[case] settings: FileSpaceSettings,
    #[case] userblock: u64,
    #[values(8, 90, 145, 650)] extra_attr_len: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extensible_tail.h5");
    write_extensible_dataset_suite(&path, settings, userblock, extra_attr_len);

    for name in ["unlimited", "finite", "single_chunk"] {
        let (types, dim_start, chunk_end, chunk_len) =
            inspect_chunk_zero_messages_and_dataspace_tail(&path, name);
        assert_eq!(
            types.last().copied(),
            Some(CoreMessageType::DATASPACE),
            "{name} (extra_attr_len={extra_attr_len}) must place DATASPACE last: {types:?}"
        );
        assert_eq!(
            dim_start / PHYSICAL_SECTOR_SIZE,
            (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
            "{name} (extra_attr_len={extra_attr_len}, chunk_len={chunk_len}) publish range \
             [{dim_start}..{chunk_end}) straddles a 512-byte physical sector"
        );
        if extra_attr_len >= 90 {
            assert!(chunk_len > PHYSICAL_SECTOR_SIZE, "expected >512 B chunk 0");
        }
    }

    for name in ["fixed_chunked", "contiguous"] {
        let (types, _, _, _) = inspect_chunk_zero_messages_and_dataspace_tail(&path, name);
        assert_eq!(
            types.get(1).copied(),
            Some(CoreMessageType::DATASPACE),
            "non-extensible {name} must preserve DATASPACE at index 1: {types:?}"
        );
    }

    if settings.persist() {
        let page_size =
            (settings.strategy() == FileSpaceStrategy::Page).then(|| settings.page_size().get());
        assert_all_bytes_classified(&path, page_size, &[]);
    }
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build())]
#[case::page_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build()
)]
#[case::page_600(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(600).unwrap())
        .build()
)]
#[case::page_4096(FileSpaceSettings::page().with_persistence(true).build())]
fn repack_places_extensible_dataspace_last_with_single_sector_tail(
    #[case] settings: FileSpaceSettings,
    #[values(8, 145)] extra_attr_len: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.h5");
    let repacked = dir.path().join("repacked.h5");
    write_extensible_dataset_suite(&source, FileSpaceSettings::none(), 0, extra_attr_len);

    crate::repack(
        &source,
        &repacked,
        &RepackOptions::new().with_file_space_settings(settings),
    )
    .unwrap();

    for name in ["unlimited", "finite", "single_chunk"] {
        let (types, dim_start, chunk_end, chunk_len) =
            inspect_chunk_zero_messages_and_dataspace_tail(&repacked, name);
        assert_eq!(
            types.last().copied(),
            Some(CoreMessageType::DATASPACE),
            "repacked {name} must place DATASPACE last: {types:?}"
        );
        assert_eq!(
            dim_start / PHYSICAL_SECTOR_SIZE,
            (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
            "repacked {name} (chunk_len={chunk_len}) publish range [{dim_start}..{chunk_end}) \
             straddles a 512-byte physical sector"
        );
    }

    if settings.persist() {
        let page_size =
            (settings.strategy() == FileSpaceStrategy::Page).then(|| settings.page_size().get());
        assert_all_bytes_classified(&repacked, page_size, &[]);
    }
}
