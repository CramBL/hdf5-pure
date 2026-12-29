use core::ops::Range;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::Layout;
use hdf5_pure::MessageType;
use hdf5_pure::PersistedFreeSections;
use hdf5_pure::PhysicalAddress;
use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::NUM_FILE_FSM_MANAGERS;
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use rstest::rstest;

use test_util::range;
use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::storage;

use super::support::{self, PAGE_SIZE};
use crate::test_util::file_space as oracle_test_util;

#[rstest]
#[case::fsm_aggr(support::fsm_aggr(false, 1), true)]
#[case::fsm_aggr_below_the_extent(support::fsm_aggr(false, DELETED_LEN - 1), true)]
#[case::fsm_aggr_at_the_extent(support::fsm_aggr(false, DELETED_LEN), true)]
#[case::fsm_aggr_above_the_extent(support::fsm_aggr(false, DELETED_LEN + 1), false)]
#[case::fsm_aggr_persisting_below_the_extent(support::fsm_aggr(true, DELETED_LEN - 1), true)]
#[case::fsm_aggr_persisting_at_the_extent(support::fsm_aggr(true, DELETED_LEN), true)]
#[case::fsm_aggr_persisting_above_the_extent(support::fsm_aggr(true, DELETED_LEN + 1), false)]
#[case::page_below_the_extent(support::page(DELETED_LEN - 1), true)]
#[case::page_at_the_extent(support::page(DELETED_LEN), true)]
#[case::page_above_the_extent(support::page(DELETED_LEN + 1), false)]
#[case::aggr(CStrategy::PageAggregation, false)]
#[case::none(CStrategy::None, false)]
fn a_replacement_reuses_a_deleted_extent_where_libhdf5_does(
    #[case] strategy: CStrategy,
    #[case] reuses: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let ours = dir.path().join("ours.h5");
    let theirs = dir.path().join("theirs.h5");
    file_space::libhdf5_write_strategy_triplet(&ours, strategy);
    std::fs::copy(&ours, &theirs).unwrap();

    let ours_reuse = {
        let file = File::open_rw(&ours).unwrap();
        let deleted = file_space::contiguous_extent(&file, "b");
        file.root().delete("b").unwrap();
        file.commit().unwrap();
        file.root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&[4; 300]);
            })
            .unwrap();
        file.commit().unwrap();
        range::overlaps(&deleted, &file_space::contiguous_extent(&file, "d"))
    };
    let theirs_reuse = {
        let file = libhdf5::File::open_rw(&theirs).unwrap();
        let deleted = file_space::libhdf5_contiguous_extent(&file.dataset("b").unwrap());
        file.unlink("b").unwrap();
        let replacement = file.new_dataset::<i32>().shape((300,)).create("d").unwrap();
        replacement.write(&[4; 300]).unwrap();
        range::overlaps(
            &deleted,
            &file_space::libhdf5_contiguous_extent(&replacement),
        )
    };

    assert_eq!((ours_reuse, theirs_reuse), (reuses, reuses));
}

#[rstest]
#[case::fsm_aggr_alone(false, &["c"], 0)]
#[case::fsm_aggr_beside_a_tracked_extent(false, &["b", "c"], SUB_THRESHOLD_LEN)]
#[case::fsm_aggr_persisting_alone(true, &["c"], 0)]
#[case::fsm_aggr_persisting_beside_a_tracked_extent(true, &["b", "c"], SUB_THRESHOLD_LEN)]
fn a_sub_threshold_extent_is_tracked_only_beside_a_tracked_extent_as_libhdf5_tracks_it(
    #[case] persist: bool,
    #[case] deletions: &[&str],
    #[case] tracked: u64,
) {
    let datasets = [
        ("a", 1, 100),
        ("b", 2, THRESHOLD_ELEMENTS),
        ("c", 3, SUB_THRESHOLD_ELEMENTS),
        ("e", 4, 100),
    ];
    let dir = tempfile::tempdir().unwrap();
    let ours = dir.path().join("ours.h5");
    let theirs = dir.path().join("theirs.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| fcpl.file_space_strategy(support::fsm_aggr(persist, THRESHOLD)))
            .create(&ours)
            .unwrap();
        for (name, value, len) in datasets {
            file.new_dataset::<i32>()
                .shape((len,))
                .create(name)
                .unwrap()
                .write(&vec![value; len])
                .unwrap();
        }
        file.close().unwrap();
    }
    std::fs::copy(&ours, &theirs).unwrap();

    let (extent, ours_session) = {
        let file = File::open_rw(&ours).unwrap();
        let extent = file_space::contiguous_extent(&file, "c");
        assert_eq!(file_space::contiguous_extent(&file, "b").end, extent.start);
        for &path in deletions {
            file.root().delete(path).unwrap();
            file.commit().unwrap();
        }
        let tracked = test_util_hdf5::covered_free_bytes!(
            &file.reusable_free_sections().unwrap(),
            &extent,
            PhysicalAddress
        );
        (extent, tracked)
    };
    let theirs_session = {
        let file = libhdf5::File::open_rw(&theirs).unwrap();
        let (last, earlier) = deletions.split_last().unwrap();
        for &path in earlier {
            file.unlink(path).unwrap();
        }
        let before = file.free_space();
        file.unlink(last).unwrap();
        file.free_space() - before
    };
    let (ours_reopened, ours_total) = {
        let file = File::open(&ours).unwrap();
        let reference = libhdf5::File::open(&ours).unwrap();
        for (path, value, len) in datasets {
            if deletions.contains(&path) {
                continue;
            }
            let expected = vec![value; len];
            assert_eq!(file.dataset(path).unwrap().read::<i32>().unwrap(), expected);
            assert_eq!(
                reference.dataset(path).unwrap().read_raw::<i32>().unwrap(),
                expected
            );
        }
        let report = file.persisted_free_sections().unwrap();
        assert_eq!(report.is_some(), persist);
        match report {
            Some(report) => (covered_free_bytes(&report, &extent), report.free_bytes()),
            None => (0, 0),
        }
    };
    let c_total = libhdf5::File::open(&ours).unwrap().free_space();

    assert_eq!(
        (ours_session, theirs_session, ours_reopened, c_total),
        (
            tracked,
            tracked,
            if persist { tracked } else { 0 },
            ours_total
        )
    );
    oracle_test_util::checkpoint(
        &ours,
        &format!("fsm-subthreshold-{persist}-{}", deletions.join("-")),
        "rust-close",
    );
    oracle_test_util::checkpoint(
        &theirs,
        &format!("fsm-subthreshold-{persist}-{}", deletions.join("-")),
        "c-close",
    );
}

#[rstest]
#[case::a_deletion(delete_c)]
#[case::a_creation(create_d)]
#[case::an_attribute(set_root_attribute)]
#[case::an_append_at_close(append_at_close)]
fn a_persisting_edit_that_tracks_no_free_space_records_the_end_of_allocation_for_libhdf5(
    #[case] edit: fn(&Path),
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("a").with_data::<i32>(&[1; 100]);
    b.create_dataset("c").with_data::<i32>(&[3; 100]);
    Unlimited::new("u", &[4; 64], 64).add_to(&mut b);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(THRESHOLD_ABOVE_EVERY_EXTENT),
    );
    b.write(&path).unwrap();

    edit(&path);

    let (eoa_pre_fsm, manager_addrs, free, eof) = {
        let file = File::open(&path).unwrap();
        let info = file.file_space_info().unwrap().unwrap();
        (
            info.eoa_pre_fsm(),
            info.manager_addrs().to_vec(),
            file.persisted_free_sections().unwrap().unwrap(),
            file.superblock().eof_address().get(),
        )
    };
    let len = std::fs::metadata(&path).unwrap().len();
    let c_file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        (
            eoa_pre_fsm,
            eof,
            manager_addrs,
            free.section_count(),
            c_file.dataset("a").unwrap().read_raw::<i32>().unwrap(),
            c_file.free_space(),
        ),
        (
            Some(hdf5_pure::DecodedRelativeAddress::Defined(
                RelativeAddress::new(len)
            )),
            len,
            vec![hdf5_pure::DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
            0,
            vec![1; 100],
            0
        )
    );
}

fn delete_c(path: &Path) {
    let file = session::open_rw(path).unwrap();
    file.root().delete("c").unwrap();
    file.commit().unwrap();
}

fn create_d(path: &Path) {
    let file = session::open_rw(path).unwrap();
    file.root()
        .create_dataset("d", |b| {
            b.with_data::<i32>(&[5; 100]);
        })
        .unwrap();
    file.commit().unwrap();
}

fn set_root_attribute(path: &Path) {
    let file = session::open_rw(path).unwrap();
    file.root().set_attr("n", AttrValue::I64(1)).unwrap();
    file.commit().unwrap();
}

fn append_at_close(path: &Path) {
    let file = session::open_rw(path).unwrap();
    let mut dataset = file.dataset("u").unwrap();
    dataset.append(&[6; 64]).unwrap();
    drop(dataset);
    file.close().unwrap();
}

#[rstest]
#[case::raw_short_of_the_threshold(EXTENT_LEN + 1, FOUR_EXTENTS, &["b"], "b", false)]
#[case::raw_at_the_threshold(EXTENT_LEN, FOUR_EXTENTS, &["b"], "b", true)]
#[case::raw_past_the_threshold(EXTENT_LEN - 1, FOUR_EXTENTS, &["b"], "b", true)]
#[case::raw_beside_a_tracked_extent(THRESHOLD_IN_A_PAGE, ABOVE_A_TRACKED_EXTENT, &["b", "c"], "c", true)]
#[case::raw_beside_the_page_tail(THRESHOLD_IN_A_PAGE, FOUR_EXTENTS, &["e"], "e", true)]
#[case::raw_pages_alone(THRESHOLD_OF_THREE_PAGES, PAGE_SPANS, &["d"], "d", false)]
#[case::raw_completing_a_page(THRESHOLD_OF_THREE_PAGES, PAGE_SPANS, &["a"], "a", false)]
#[case::raw_pages_beside_tracked_pages(THRESHOLD_OF_THREE_PAGES, PAGE_SPANS, &["e", "d"], "d", true)]
#[case::metadata_short_of_the_threshold(THRESHOLD_IN_A_PAGE, TWO_HEADERS, &["k2"], "k2", false)]
#[case::metadata_past_the_threshold(THRESHOLD_IN_A_PAGE, TWO_HEADERS, &["k1"], "k1", true)]
#[case::metadata_beside_a_tracked_extent(THRESHOLD_IN_A_PAGE, TWO_HEADERS, &["k1", "k2"], "k2", true)]
fn a_paged_returned_extent_is_tracked_as_libhdf5_tracks_it(
    #[case] threshold: u64,
    #[case] datasets: &[(&str, usize, CLayout)],
    #[case] deletions: &[&str],
    #[case] measured: &str,
    #[case] tracked: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let ours = dir.path().join("ours.h5");
    let theirs = dir.path().join("theirs.h5");
    support::write_c_paged(&ours, 0, threshold, datasets);
    std::fs::copy(&ours, &theirs).unwrap();
    let extent = object_extent(&ours, measured);

    let (ours_session, ours_reopened, theirs_reopened) =
        paged_tracked_after_deletions(&ours, &theirs, deletions, &extent);

    let expected = if tracked {
        extent.end - extent.start
    } else {
        0
    };
    assert_eq!(
        (ours_session, ours_reopened, theirs_reopened),
        (expected, expected, expected)
    );
    let case = format!(
        "page-threshold-{threshold}-{measured}-{}",
        deletions.join("-")
    );
    oracle_test_util::checkpoint(&ours, &case, "rust-close");
    oracle_test_util::checkpoint(&theirs, &case, "c-close");
}

#[test]
fn a_dropped_extent_of_whole_pages_that_ends_the_file_is_given_back_for_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("a")
        .with_data::<i32>(&[1; EXTENT_ELEMENTS]);
    b.create_dataset("l")
        .with_data::<i32>(&vec![2; 2 * PAGE_ELEMENTS]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(THRESHOLD_ABOVE_EVERY_EXTENT)
            .with_page_size(FileSpacePageSize::try_from(PAGE_SIZE).unwrap()),
    );
    b.write(&path).unwrap();
    let l = object_extent(&path, "l");
    assert_eq!(
        (l.start % PAGE_SIZE, l.end),
        (0, std::fs::metadata(&path).unwrap().len())
    );

    {
        let file = session::open_rw(&path).unwrap();
        file.root().delete("l").unwrap();
        file.commit().unwrap();
    }

    let c_file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        (
            File::open(&path).unwrap().superblock().eof_address().get(),
            std::fs::metadata(&path).unwrap().len(),
            c_file.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        ),
        (l.start, l.start, vec![1; EXTENT_ELEMENTS])
    );
}

#[test]
fn a_dropped_extent_of_whole_pages_below_an_appended_tail_stays_tracked_for_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours.h5");
    let page_size = FileSpacePageSize::MIN.get();
    let mut b = FileBuilder::new();
    b.create_dataset("a")
        .with_data::<i32>(&[1; EXTENT_ELEMENTS]);
    b.create_dataset("l")
        .with_data::<i32>(&vec![2; 2 * page_size as usize / size_of::<i32>()]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(THRESHOLD_ABOVE_EVERY_EXTENT)
            .with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
    );
    b.write(&path).unwrap();
    let l = object_extent(&path, "l");
    assert_eq!(
        (l.start % page_size, l.end),
        (0, std::fs::metadata(&path).unwrap().len())
    );

    {
        let file = session::open_rw(&path).unwrap();
        file.root().delete("l").unwrap();
        file.commit().unwrap();
    }

    let c_file = libhdf5::File::open(&path).unwrap();
    let persisted = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            std::fs::metadata(&path).unwrap().len(),
            c_file.free_space(),
            c_file.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        ),
        (l.end, persisted.free_bytes(), vec![1; EXTENT_ELEMENTS])
    );
}

#[test]
fn a_paged_returned_extent_beside_free_space_across_a_page_boundary_is_dropped_as_in_libhdf5() {
    let dir = tempfile::tempdir().unwrap();
    let ours = dir.path().join("ours.h5");
    let theirs = dir.path().join("theirs.h5");
    support::write_c_paged(
        &ours,
        0,
        THRESHOLD_ACROSS_PAGES,
        &[
            ("f0", 768, CLayout::Contiguous),
            ("f1", 256, CLayout::Contiguous),
            ("g", 300, CLayout::Contiguous),
            ("l", 1500, CLayout::Contiguous),
        ],
    );
    std::fs::copy(&ours, &theirs).unwrap();
    let (f1, g) = (object_extent(&ours, "f1"), object_extent(&ours, "g"));
    assert_eq!((f1.end, f1.end % PAGE_SIZE), (g.start, 0));

    let tracked = [&f1, &g].map(|extent| {
        let dir = tempfile::tempdir().unwrap();
        let (ours_copy, theirs_copy) = (dir.path().join("ours.h5"), dir.path().join("theirs.h5"));
        std::fs::copy(&ours, &ours_copy).unwrap();
        std::fs::copy(&theirs, &theirs_copy).unwrap();
        paged_tracked_after_deletions(&ours_copy, &theirs_copy, &["g", "f1"], extent)
    });

    let g_len = g.end - g.start;
    assert_eq!(tracked, [(0, 0, 0), (g_len, g_len, g_len)]);
}

#[rstest]
#[case::a_libhdf5_tail_after_a_deletion(
    &[("a", 900, CLayout::Contiguous), ("k", 50, CLayout::Compact)],
    delete_k,
    unlink_k,
    "a"
)]
#[case::an_editor_tail_after_a_creation(&[("a", 900, CLayout::Contiguous)], create_n, c_create_n, "n")]
fn a_page_tail_short_of_the_threshold_stays_tracked_as_libhdf5_tracks_it(
    #[case] datasets: &[(&str, usize, CLayout)],
    #[case] ours_edit: fn(&File),
    #[case] theirs_edit: fn(&libhdf5::File),
    #[case] tail_after: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let ours = dir.path().join("ours.h5");
    let theirs = dir.path().join("theirs.h5");
    support::write_c_paged(&ours, 0, THRESHOLD_IN_A_PAGE, datasets);
    std::fs::copy(&ours, &theirs).unwrap();

    let (ours_tail, ours_session) = {
        let file = File::open_rw(&ours).unwrap();
        ours_edit(&file);
        file.commit().unwrap();
        let tail = page_tail(&file_space::contiguous_extent(&file, tail_after));
        let session = test_util_hdf5::covered_free_bytes!(
            &file.reusable_free_sections().unwrap(),
            &tail,
            PhysicalAddress
        );
        (tail, session)
    };
    let ours_reopened = covered_free_bytes(
        &File::open(&ours)
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap(),
        &ours_tail,
    );
    let theirs_tail = {
        let file = libhdf5::File::open_rw(&theirs).unwrap();
        theirs_edit(&file);
        let tail = page_tail(&file_space::libhdf5_contiguous_extent(
            &file.dataset(tail_after).unwrap(),
        ));
        file.close().unwrap();
        tail
    };
    let theirs_reopened = covered_free_bytes(
        &File::open(&theirs)
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap(),
        &theirs_tail,
    );

    let len = ours_tail.end - ours_tail.start;
    assert!(len < THRESHOLD_IN_A_PAGE, "{ours_tail:?}");
    assert_eq!(
        (
            ours_session,
            ours_reopened,
            theirs_tail.end - theirs_tail.start,
            theirs_reopened
        ),
        (len, len, len, len)
    );
}

#[test]
fn a_paged_persisting_edit_that_tracks_no_free_space_records_the_end_of_allocation_for_libhdf5() {
    // Probe at `TWO_BYTE_CHUNK0_THRESHOLD` so the writer uses a 2-byte "Size of Chunk #0" field
    // for both the probe and the final root object header.
    const PROBE_FILL_LEN: u64 = 512;

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.h5");
    let path = dir.path().join("ours.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("a").with_data::<i32>(&[1; PAGE_ELEMENTS]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(THRESHOLD_ABOVE_EVERY_EXTENT),
    );
    b.write(&base).unwrap();

    let base_bytes = std::fs::read(&base).unwrap();
    let write_fill_attribute = |fill_len: u64| {
        std::fs::write(&path, &base_bytes).unwrap();
        let file = File::open_rw(&path).unwrap();
        file.root()
            .set_attr(
                "fill",
                AttrValue::U8Array(vec![0; usize::try_from(fill_len).unwrap()]),
            )
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    };

    let base_ext_len = {
        let file = File::open(&base).unwrap();
        let ext_addr = file
            .superblock()
            .superblock_extension_address()
            .unwrap()
            .get();
        file.close().unwrap();
        parse_v2_object_header_len(&base_bytes, ext_addr)
    };
    write_fill_attribute(PROBE_FILL_LEN);
    let fill_len = {
        let probe_bytes = std::fs::read(&path).unwrap();
        let file = File::open(&path).unwrap();
        let root_addr = file
            .resolve_address(file.superblock().root_group_address())
            .unwrap();
        let body_end = storage::header_extents(&file, &probe_bytes, root_addr)
            .into_iter()
            .map(|range| range.end().get())
            .max()
            .unwrap();
        file.close().unwrap();
        let remaining = PAGE_SIZE
            .checked_sub(body_end + base_ext_len)
            .expect("probe root header and extension must fit within the first page");
        PROBE_FILL_LEN + remaining
    };
    write_fill_attribute(fill_len);

    let (eoa_pre_fsm, manager_addrs, free, eof) = {
        let file = File::open(&path).unwrap();
        let info = file.file_space_info().unwrap().unwrap();
        let result = (
            info.eoa_pre_fsm(),
            info.manager_addrs().to_vec(),
            file.persisted_free_sections().unwrap().unwrap(),
            file.superblock().eof_address().get(),
        );
        file.close().unwrap();
        result
    };
    let len = std::fs::metadata(&path).unwrap().len();
    let c_file = libhdf5::File::open(&path).unwrap();
    let c_values = c_file.dataset("a").unwrap().read_raw::<i32>().unwrap();
    let c_free_space = c_file.free_space();
    c_file.close().unwrap();
    assert_eq!(
        (
            eoa_pre_fsm,
            eof,
            manager_addrs,
            free.section_count(),
            c_values,
            c_free_space,
        ),
        (
            Some(hdf5_pure::DecodedRelativeAddress::Defined(
                RelativeAddress::new(len)
            )),
            len,
            vec![hdf5_pure::DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
            0,
            vec![1; PAGE_ELEMENTS],
            0
        )
    );
}

fn paged_tracked_after_deletions(
    ours: &Path,
    theirs: &Path,
    deletions: &[&str],
    extent: &Range<u64>,
) -> (u64, u64, u64) {
    let ours_session = {
        let file = File::open_rw(ours).unwrap();
        for &object_path in deletions {
            file.root().delete(object_path).unwrap();
        }
        file.commit().unwrap();
        test_util_hdf5::covered_free_bytes!(
            &file.reusable_free_sections().unwrap(),
            extent,
            PhysicalAddress
        )
    };
    {
        let file = libhdf5::File::open_rw(theirs).unwrap();
        for &object_path in deletions {
            file.unlink(object_path).unwrap();
        }
        file.close().unwrap();
    }
    let reopened = |path: &Path| {
        covered_free_bytes(
            &File::open(path)
                .unwrap()
                .persisted_free_sections()
                .unwrap()
                .unwrap(),
            extent,
        )
    };
    (ours_session, reopened(ours), reopened(theirs))
}

fn object_extent(file_path: &Path, object_path: &str) -> Range<u64> {
    let file = File::open(file_path).unwrap();
    match file.dataset(object_path).unwrap().layout().unwrap() {
        Layout::Contiguous {
            storage: hdf5_pure::ContiguousStorage::Allocated(address),
            size,
        } => address.get()..address.get() + size,
        Layout::Compact { .. } => header_extent(file_path, &file, object_path),
        layout @ (Layout::Contiguous { .. } | Layout::Chunked { .. } | Layout::Virtual | _) => {
            panic!("expected contiguous or compact storage, got {layout:?}")
        }
    }
}

fn header_extent(path: &Path, file: &File, link_name: &str) -> Range<u64> {
    let bytes = std::fs::read(path).unwrap();
    let superblock = file.superblock();
    let root = hdf5_pure_metadata::__private::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(
            superblock
                .base_address()
                .resolve(superblock.root_group_address())
                .unwrap()
                .get(),
        )
        .unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
    )
    .unwrap();
    let address = root
        .messages
        .iter()
        .filter(|message| message.msg_type == MessageType::LINK)
        .map(|message| LinkMessage::parse(&message.data, superblock.offset_size()).unwrap())
        .find(|link| link.name == link_name)
        .map(|link| match link.link_target {
            LinkTarget::Hard {
                object_header_address,
            } => object_header_address.get(),
            target => panic!("expected a hard link, got {target:?}"),
        })
        .unwrap();
    address..address + parse_v2_object_header_len(&bytes, address)
}

/// Returns the byte length of a single-chunk version 2 object header at `address`.
fn parse_v2_object_header_len(bytes: &[u8], address: u64) -> u64 {
    let prefix =
        ParsedObjectHeaderPrefix::parse_prefix(&bytes[usize::try_from(address).unwrap()..])
            .unwrap();
    u64::try_from(prefix.consumed()).unwrap() + prefix.chunk0_size() + CHECKSUM_LEN
}

fn page_tail(extent: &Range<u64>) -> Range<u64> {
    extent.end..extent.end.next_multiple_of(PAGE_SIZE)
}

fn delete_k(file: &File) {
    file.root().delete("k").unwrap();
}

fn unlink_k(file: &libhdf5::File) {
    file.unlink("k").unwrap();
}

fn create_n(file: &File) {
    file.root()
        .create_dataset("n", |b| {
            b.with_data::<i32>(&[9; TAIL_ELEMENTS]);
        })
        .unwrap();
}

fn c_create_n(file: &libhdf5::File) {
    file.new_dataset::<i32>()
        .shape((TAIL_ELEMENTS,))
        .create("n")
        .unwrap()
        .write(&[9; TAIL_ELEMENTS])
        .unwrap();
}

fn covered_free_bytes(sections: &PersistedFreeSections, extent: &Range<u64>) -> u64 {
    sections
        .sections()
        .map(|section| {
            let address: RelativeAddress = section.address();
            section
                .end_address()
                .get()
                .min(extent.end)
                .saturating_sub(address.get().max(extent.start))
        })
        .sum()
}

const DELETED_LEN: u64 = file_space::STRATEGY_DELETED_LEN;
const THRESHOLD_ELEMENTS: usize = 1024;
const THRESHOLD: u64 = (THRESHOLD_ELEMENTS * size_of::<i32>()) as u64;
const SUB_THRESHOLD_ELEMENTS: usize = 256;
const SUB_THRESHOLD_LEN: u64 = (SUB_THRESHOLD_ELEMENTS * size_of::<i32>()) as u64;
const THRESHOLD_ABOVE_EVERY_EXTENT: u64 = 1 << 20;
const PAGE_ELEMENTS: usize = PAGE_SIZE as usize / size_of::<i32>();
const CHECKSUM_LEN: u64 = 4;
const EXTENT_ELEMENTS: usize = 100;
const EXTENT_LEN: u64 = (EXTENT_ELEMENTS * size_of::<i32>()) as u64;
const THRESHOLD_IN_A_PAGE: u64 = 1000;
const THRESHOLD_ACROSS_PAGES: u64 = 1100;
const TAIL_ELEMENTS: usize = 950;
const FOUR_EXTENTS: &[(&str, usize, CLayout)] = &[
    ("a", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("b", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("c", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("e", EXTENT_ELEMENTS, CLayout::Contiguous),
];
const ABOVE_A_TRACKED_EXTENT: &[(&str, usize, CLayout)] = &[
    ("a", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("b", 300, CLayout::Contiguous),
    ("c", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("e", EXTENT_ELEMENTS, CLayout::Contiguous),
];
const THRESHOLD_OF_THREE_PAGES: u64 = 3 * PAGE_SIZE;
const PAGE_SPANS: &[(&str, usize, CLayout)] = &[
    ("a", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("d", 2 * PAGE_ELEMENTS, CLayout::Contiguous),
    ("e", 3 * PAGE_ELEMENTS, CLayout::Contiguous),
    ("f", PAGE_ELEMENTS, CLayout::Contiguous),
];
const TWO_HEADERS: &[(&str, usize, CLayout)] = &[
    ("a", EXTENT_ELEMENTS, CLayout::Contiguous),
    ("k1", 300, CLayout::Compact),
    ("k2", 50, CLayout::Compact),
    ("e", EXTENT_ELEMENTS, CLayout::Contiguous),
];
