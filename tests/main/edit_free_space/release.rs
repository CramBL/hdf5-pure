use hdf5_pure::AddressRange;
use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MaxExtent;
use hdf5_pure::MessageType;
use hdf5_pure::PhysicalAddress;
use hdf5_pure::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::PhysicalView;
use hdf5_pure_metadata::__private::attribute;
use hdf5_pure_metadata::__private::fractal_heap_storage;
use hdf5_pure_metadata::__private::object_header;
use rstest::rstest;
use test_util::object_header::Message;
use test_util::object_header::MessageType as RecordType;
use test_util::object_header::v2 as v2_header;
use test_util::range;
use test_util::temp;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::storage;

use super::support::RECLAIM_PAGE;

/// Every free section a released file records lies inside it, and a session that
/// reopens the file agrees with the length the release left (issue #418).
///
/// The free-space managers name absolute file offsets, so a run given back to
/// the filesystem has to leave the record as well as the file. A section past
/// the end of the file is one libhdf5 would hand a writer.
fn assert_released_file_is_self_consistent(path: &std::path::Path) {
    file_space::assert_eof_matches_physical_size(path);
    let len = std::fs::metadata(path).unwrap().len();
    let f = File::open(path).unwrap();
    let report = f.persisted_free_sections().unwrap().unwrap();
    for section in report.sections() {
        let address: RelativeAddress = section.address();
        let (addr, size) = (address.get(), section.length().get());
        assert!(
            addr + size <= len,
            "a persisted free section [{addr}, {}) runs past the end of the \
             {len}-byte file",
            addr + size
        );
    }
    drop(f);
    let s = session::open_rw(path).unwrap();
    assert_eq!(
        s.reusable_space_stats().unwrap().logical_size(),
        len,
        "a reopened session must account for the file at the length the release \
         left it"
    );
}

/// Stage a group of populated chunked datasets under `name` and commit it.
fn create_populated_group(f: &File, name: &str, rows: usize, cols: usize) {
    let payload: Vec<i32> = (0..rows as i32).collect();
    f.root()
        .create_group_with(name, |g| {
            for c in 0..cols {
                g.create_dataset(&format!("c{c}"), |b| {
                    b.with_data::<i32>(&payload)
                        .with_shape(&[rows as u64])
                        .with_chunks(&[512])
                        .with_maxshape(&[MaxExtent::unlimited()]);
                });
            }
        })
        .unwrap();
    f.commit().unwrap();
}

/// Deleting a populated group gives the space at the end of the file back to the
/// filesystem, not leaving the file at its high-water mark with those
/// bytes merely recorded as free (issue #418).
///
/// What is guaranteed is the release, not that a delete never grows a file:
/// persisting the free-space managers costs metadata that has to go somewhere,
/// and libhdf5 grows a file to persist them too. So this
/// measures the file against the data left alive in it: a few kilobytes of
/// manager blocks and the reserve the next commit's tail needs, not the
/// megabyte the deleted group occupied.
#[test]
fn deleting_a_populated_group_releases_the_end_of_a_flat_file() {
    const ROWS: usize = 65536; // 256 KiB per dataset
    let path = temp::temp_path("hdf5_pure_fs_release_flat.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let f = File::open_rw(&path).unwrap();
    create_populated_group(&f, "scratch", ROWS, 2);
    let peak = f.file_size();
    assert!(
        peak > 2 * ROWS as u64 * 4,
        "the fixture must put a megabyte or so in the file, not {peak} bytes"
    );

    f.root().delete("scratch").unwrap();
    f.commit().unwrap();
    f.close().unwrap();
    let after = std::fs::metadata(&path).unwrap().len();
    // Everything the group occupied reached the end of the file, so all of it
    // goes back. What is left is the surviving objects and the managers.
    assert!(
        after < peak / 16,
        "deleting the group should have given the end of the file back (peak \
         {peak}, now {after})"
    );

    assert_released_file_is_self_consistent(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
    test_util_hdf5::assertion::path_not_found(f.group("scratch").unwrap_err(), "scratch");
}

/// The same on a paged file, where the end of allocation stays a whole number of
/// pages: deleting down to one small group releases the pages above it
/// (issue #418).
///
/// The reporter's first case, keeping the *first* group, not the last.
/// With the last, the surviving group's own blocks sit at the top of the file
/// and no amount of releasing can move them, which is a question for repack,
/// not for this.
#[test]
fn deleting_down_to_one_group_releases_a_paged_file_s_trailing_pages() {
    const ROWS: usize = 8192;
    const GROUPS: usize = 6;
    let path = temp::temp_path("hdf5_pure_fs_release_paged.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap()),
    );
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let f = session::open_rw(&path).unwrap();
    for i in 0..GROUPS {
        create_populated_group(&f, &format!("e{i:05}"), ROWS, 2);
    }
    let peak = f.file_size();
    assert!(
        peak > 16 * RECLAIM_PAGE,
        "the fixture must reach a good many pages, not {peak} bytes"
    );

    for i in 1..GROUPS {
        f.root().delete(&format!("e{i:05}")).unwrap();
        f.commit().unwrap();
    }
    f.sync().unwrap();
    f.commit().unwrap();
    let after = f.file_size();
    assert_eq!(
        after % RECLAIM_PAGE,
        0,
        "a paged file's end of allocation stays a whole number of pages ({after})"
    );
    assert!(
        after < peak / 2,
        "deleting down to one group should have released the pages above it \
         (peak {peak}, now {after})"
    );
    f.close().unwrap();

    assert_released_file_is_self_consistent(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
    assert_eq!(
        f.dataset("e00000/c0").unwrap().read::<i32>().unwrap(),
        (0..ROWS as i32).collect::<Vec<i32>>()
    );
}

/// A release survives the close and the reopen, and the reopened session goes on
/// editing the shorter file (issue #418).
///
/// The length is the one thing a crash-atomic commit publishes *twice* (in the
/// superblock's end-of-file and in the physical file), so a release that got the
/// order wrong would leave a file whose superblock names bytes that are not
/// there. Reading it back with a fresh session is what catches that.
#[test]
fn a_released_file_reopens_and_keeps_being_edited() {
    const ROWS: usize = 65536;
    let path = temp::temp_path("hdf5_pure_fs_release_reopen.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(0),
    );
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let peak = {
        let f = File::open_rw(&path).unwrap();
        create_populated_group(&f, "scratch", ROWS, 2);
        let peak = f.file_size();
        f.root().delete("scratch").unwrap();
        f.commit().unwrap();
        f.close().unwrap();
        peak
    };
    let released = std::fs::metadata(&path).unwrap().len();
    assert!(
        released < peak / 16,
        "the close must leave the released length on disk (peak {peak}, now \
         {released})"
    );
    assert_released_file_is_self_consistent(&path);

    // A second round of the same churn on the reopened file settles at the same
    // length, not starting again from the high-water mark.
    {
        let f = File::open_rw(&path).unwrap();
        create_populated_group(&f, "scratch2", ROWS, 2);
        f.root().delete("scratch2").unwrap();
        f.commit().unwrap();
        f.close().unwrap();
    }
    let again = std::fs::metadata(&path).unwrap().len();
    assert!(
        again <= released + RECLAIM_PAGE,
        "a second round of the same churn must not leave the file larger \
         (was {released}, now {again})"
    );
    assert_released_file_is_self_consistent(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
}

/// A file that has released the end of itself then holds that length across a
/// long run of tail-rewriting commits, without moving between two lengths a
/// manager tail apart (issue #418).
///
/// This is what pins `TRAILING_RESERVE_TAILS` against being one. That reserve
/// (the few manager tails' worth of a released run that the commit leaves in the
/// file) is not a tidiness margin: the blocks are rewritten by *every* commit
/// and can never land in their own predecessor's extent, because the on-disk
/// superblock still points at it until the repoint. Trimmed to a single tail's
/// worth, the reserve is the size of the tail that made it, and the next tail is
/// a section longer whenever the section set has grown, so it goes past the end
/// of the file instead: at a reserve of one, this loop leaves the flat file
/// alternating between 5,992 and 6,303 bytes, so 100 of its 200 commits leave a
/// length other than the one before them. What rules out *two* is not here but in
/// `persisting_churn_reaches_a_steady_size`, which at that value has not settled
/// by its sixteenth round.
///
/// A commit with nothing staged returns before the tail rewrite, so the loop
/// overwrites one root attribute (a fixed-width `I64`), so the header it
/// rewrites is the same size every round and the only thing that can move is the
/// tail.
#[test]
fn a_released_file_holds_its_length_across_many_tail_rewrites() {
    const ROWS: usize = 100;
    const GROUPS: usize = 4;
    const COMMITS: i64 = 200;

    for (label, strategy, slack) in [
        // A tail is a few hundred bytes on a flat file and a page on a paged one,
        // which is the whole of the slack either may take.
        ("flat", FileSpaceStrategy::FsmAggr, 1024),
        ("paged", FileSpaceStrategy::Page, RECLAIM_PAGE),
    ] {
        let path = temp::temp_path(&format!("hdf5_pure_fs_release_loop_{label}.h5"));
        let mut b = FileBuilder::new();
        let settings = file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(0)
        });
        b.with_file_space_settings(if strategy == FileSpaceStrategy::Page {
            settings.with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap())
        } else {
            settings
        });
        b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
        b.write(&path).unwrap();

        let f = session::open_rw(&path).unwrap();
        for i in 0..GROUPS {
            create_populated_group(&f, &format!("e{i}"), ROWS, 2);
        }
        for i in 1..GROUPS {
            f.root().delete(&format!("e{i}")).unwrap();
            f.commit().unwrap();
        }
        f.sync().unwrap();
        // Settle the release past the deletes before measuring: under
        // `SyncPolicy::OnClose`, the first commit and sync move the root header
        // and manager tail below the drained run and drain the old tail, and
        // the second truncates to the steady length.
        f.root().set_attr("n", AttrValue::I64(-2)).unwrap();
        f.commit().unwrap();
        f.sync().unwrap();
        f.root().set_attr("n", AttrValue::I64(-1)).unwrap();
        f.commit().unwrap();
        f.sync().unwrap();
        let released = f.file_size();

        let mut peak = released;
        let mut moved = 0usize;
        for i in 0..COMMITS {
            f.root().set_attr("n", AttrValue::I64(i)).unwrap();
            f.commit().unwrap();
            f.sync().unwrap();
            peak = peak.max(f.file_size());
            moved += usize::from(f.file_size() != released);
        }
        assert!(
            peak <= released + slack,
            "{label}: {COMMITS} tail rewrites must not climb past one tail's \
             worth of the released length (released {released}, peak {peak})"
        );
        assert_eq!(
            f.file_size(),
            released,
            "{label}: and must leave the file at the length the release left it"
        );
        // The critical assertion: the length is not merely back where it started,
        // it never left. A reserve too small to take the next tail sends it past
        // end-of-file and the file moves on every commit.
        assert_eq!(
            moved, 0,
            "{label}: {moved} of {COMMITS} tail rewrites changed the file's \
             length (released {released}, peak {peak})"
        );
        f.close().unwrap();

        assert_released_file_is_self_consistent(&path);
        let f = File::open(&path).unwrap();
        assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
        assert_eq!(
            f.dataset("e0/c0").unwrap().read::<i32>().unwrap(),
            (0..ROWS as i32).collect::<Vec<i32>>()
        );
    }
}

#[rstest]
#[case::group_info_only_compact(EmptyV2GroupKind::GroupInfoOnly, false)]
#[case::group_info_only_dense_attributes(EmptyV2GroupKind::GroupInfoOnly, true)]
#[case::omitted_group_messages_compact(EmptyV2GroupKind::OmittedGroupMessages, false)]
#[case::omitted_group_messages_dense_attributes(EmptyV2GroupKind::OmittedGroupMessages, true)]
fn deleting_empty_v2_group_without_link_info_or_link_reclaims_header_and_dense_attribute_storage(
    #[case] kind: EmptyV2GroupKind,
    #[case] dense_attributes: bool,
) {
    let label = match (kind, dense_attributes) {
        (EmptyV2GroupKind::GroupInfoOnly, false) => "group_info_only_compact",
        (EmptyV2GroupKind::GroupInfoOnly, true) => "group_info_only_dense",
        (EmptyV2GroupKind::OmittedGroupMessages, false) => "omitted_group_messages_compact",
        (EmptyV2GroupKind::OmittedGroupMessages, true) => "omitted_group_messages_dense",
    };
    let path = temp::temp_path(&format!("hdf5_pure_empty_v2_group_{label}.h5"));
    let expected_spans = write_empty_v2_group_fixture(&path, kind, dense_attributes);
    let expected_bytes: u64 = expected_spans
        .iter()
        .copied()
        .map(AddressRange::length)
        .sum();

    let bytes_before = std::fs::read(&path).unwrap();
    let reader_before = File::open(&path).unwrap();
    let persistence_before: u64 =
        storage::manager_and_extension_extents(&reader_before, &bytes_before)
            .into_iter()
            .map(AddressRange::length)
            .sum();
    drop(reader_before);

    let session = session::open_rw(&path).unwrap();
    let stats_before = session.reusable_space_stats().unwrap();
    let occupied_before =
        stats_before.logical_size() - stats_before.reusable_free_bytes() - persistence_before;
    storage::assert_unavailable(&session, &expected_spans);

    session.root().delete("empty").unwrap();
    session.commit().unwrap();

    let stats_after = session.reusable_space_stats().unwrap();
    let reusable_after = session.reusable_free_sections().unwrap();
    let mut in_session_released: Vec<(u64, u64)> = reusable_after
        .sections()
        .iter()
        .map(|section| (section.address().get(), section.length().get()))
        .collect();
    in_session_released.push((
        stats_after.logical_size(),
        u64::MAX - stats_after.logical_size(),
    ));
    for span in &expected_spans {
        let start = span.start().get();
        let end = start + span.length();
        assert_eq!(
            range::covered_len(&in_session_released, &(start..end)),
            span.length(),
            "span [{start}, {end}) must be reusable or truncated after deleting empty group"
        );
    }
    let truncated = stats_before
        .logical_size()
        .saturating_sub(stats_after.logical_size());
    assert!(
        stats_after.reusable_free_bytes() + truncated
            >= stats_before.reusable_free_bytes() + expected_bytes,
        "reusable space plus truncation must cover reclaimed empty group storage"
    );
    session.close().unwrap();

    assert_released_file_is_self_consistent(&path);
    let bytes_after = std::fs::read(&path).unwrap();
    let eof_after = u64::try_from(bytes_after.len()).unwrap();
    let reopened = File::open(&path).unwrap();
    let persisted = reopened.persisted_free_sections().unwrap().unwrap();
    let persistence_extents_after = storage::manager_and_extension_extents(&reopened, &bytes_after);
    let persistence_after: u64 = persistence_extents_after
        .iter()
        .copied()
        .map(AddressRange::length)
        .sum();
    let mut persisted_released: Vec<(u64, u64)> = persisted
        .sections()
        .map(|section| {
            let address: RelativeAddress = section.address();
            (address.get(), section.length().get())
        })
        .collect();
    persisted_released.extend(
        persistence_extents_after
            .iter()
            .map(|extent| (extent.start().get(), extent.length())),
    );
    persisted_released.push((eof_after, u64::MAX - eof_after));
    for span in &expected_spans {
        let start = span.start().get();
        let end = start + span.length();
        assert_eq!(
            range::covered_len(&persisted_released, &(start..end)),
            span.length(),
            "persisted free space, closing metadata, or truncation must cover [{start}, {end})"
        );
    }
    let occupied_after = eof_after - persisted.free_bytes() - persistence_after;
    assert!(
        occupied_after + expected_bytes <= occupied_before,
        "occupied storage must drop by at least {expected_bytes} bytes \
         (before {occupied_before}, after {occupied_after})"
    );
    test_util_hdf5::assertion::path_not_found(reopened.group("empty").unwrap_err(), "empty");
    assert_eq!(
        reopened.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    drop(reopened);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EmptyV2GroupKind {
    GroupInfoOnly,
    OmittedGroupMessages,
}

fn write_empty_v2_group_fixture(
    path: &std::path::Path,
    kind: EmptyV2GroupKind,
    dense_attributes: bool,
) -> Vec<AddressRange<PhysicalAddress>> {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    let mut group = builder.create_group("empty");
    if dense_attributes {
        for index in 0..10_i64 {
            group.set_attr(&format!("attr_{index:02}"), AttrValue::I64(index));
        }
    }
    builder.add_group(group.finish());
    builder
        .create_dataset("keep")
        .with_data::<i32>(&[1, 2, 3, 4]);
    builder.write(path).unwrap();

    let mut bytes = std::fs::read(path).unwrap();
    let reader = File::open(path).unwrap();
    let superblock = reader.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let empty_addr = storage::root_object_address(&reader, &bytes, "empty");
    let header_at = usize::try_from(empty_addr.get()).unwrap();
    let header = object_header::parse_with_base(
        &bytes,
        AccessMode::ReadOnly,
        header_at,
        widths,
        superblock.base_address(),
    )
    .unwrap();
    let link_info_len = header
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::LINK_INFO)
        .expect("empty group header contains LINK_INFO")
        .data
        .len();
    let group_info_len = header
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::GROUP_INFO)
        .expect("empty group header contains GROUP_INFO")
        .data
        .len();

    let mut expected_spans = storage::header_extents(&reader, &bytes, empty_addr);
    if dense_attributes {
        let attr_info_body = &header
            .messages
            .iter()
            .find(|message| message.msg_type == MessageType::ATTRIBUTE_INFO)
            .expect("dense attribute group contains ATTRIBUTE_INFO")
            .data;
        let attr_info = AttributeInfoMessage::decode_prefix(attr_info_body, widths.offsets)
            .unwrap()
            .into_value();
        let heap_addr = attr_info
            .fractal_heap_address()
            .expect("dense attribute group has a fractal heap");
        let addresses = AddressMap::from_effective_base(superblock.base_address());
        let stored =
            PhysicalView::with_format(bytes.as_slice(), ImageFormat::new(widths, addresses))
                .stored();
        let index_extents =
            attribute::collect_dense_attribute_index_storage_extents(&stored, &attr_info, widths)
                .unwrap();
        let heap = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &stored, heap_addr, widths,
        )
        .unwrap();
        assert!(!index_extents.is_empty());
        assert!(!heap.allocations().is_empty());
        for extent in index_extents {
            expected_spans.push(
                AddressRange::new(
                    reader.resolve_address(extent.start()).unwrap(),
                    extent.length().get(),
                )
                .unwrap(),
            );
        }
        for &(extent, _) in heap.allocations() {
            expected_spans.push(
                AddressRange::new(
                    reader.resolve_address(extent.start()).unwrap(),
                    extent.length().get(),
                )
                .unwrap(),
            );
        }
    }
    drop(reader);

    v2_header::replace_record(
        &mut bytes,
        header_at,
        RecordType::LINK_INFO,
        Message::nil(link_info_len),
    );
    if kind == EmptyV2GroupKind::OmittedGroupMessages {
        v2_header::replace_record(
            &mut bytes,
            header_at,
            RecordType::GROUP_INFO,
            Message::nil(group_info_len),
        );
    }
    std::fs::write(path, &bytes).unwrap();
    expected_spans
}
