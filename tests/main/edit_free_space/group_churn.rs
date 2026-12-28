use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FreeSpaceManagerRole;
use hdf5_pure::MaxExtent;
use test_util::temp;
use test_util_hdf5::file_space;
use test_util_hdf5::paged;
use test_util_hdf5::session;
use test_util_hdf5::storage;

use super::support::{self, RECLAIM_PAGE};

/// Rows appended onto each dataset of a populated churn cycle: a few kilobytes,
/// far under the megabyte an immediate append draws at most.
const CHURN_ROWS: usize = 1024;

/// Create a paged (or flat) persisting file holding one long-lived group, and
/// return the session editing it.
fn churn_fixture(path: &std::path::Path, strategy: FileSpaceStrategy) -> File {
    let mut b = FileBuilder::new();
    let settings = file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true).with_threshold(0)
    });
    b.with_file_space_settings(if strategy == FileSpaceStrategy::Page {
        settings.with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap())
    } else {
        settings
    });
    // Metadata only: a group carrying an attribute. It keeps the space each cycle
    // vacates interior without putting raw data in the pages
    // the scratch datasets' chunk indexes go into, which is what a real workload's
    // long-lived *metadata* looks like to the allocator.
    let mut keep = b.create_group("keep");
    keep.set_attr("kind", AttrValue::I64(1));
    b.add_group(keep.finish());
    b.write(path).unwrap();
    session::open_rw(path).unwrap()
}

/// Stage a scratch group holding one empty chunked dataset, `resizable` or of
/// fixed shape, and return how much free space deleting it gives back.
fn scratch_delete_releases(
    strategy: FileSpaceStrategy,
    resizable: bool,
    name: &str,
) -> (File, u64) {
    let path = temp::temp_path(name);
    let f = churn_fixture(&path, strategy);
    f.root()
        .create_group_with("scratch", |g| {
            g.create_dataset("log", |b| {
                b.with_data::<i32>(&[]).with_shape(&[0]).with_chunks(&[64]);
                if resizable {
                    b.with_maxshape(&[MaxExtent::unlimited()]);
                }
            });
        })
        .unwrap();
    f.commit().unwrap();
    f.close().unwrap();
    let (f, before) = occupied_storage(&path);
    f.root().delete("scratch").unwrap();
    f.commit().unwrap();
    f.close().unwrap();
    let (f, after) = occupied_storage(&path);
    (f, before - after)
}

fn occupied_storage(path: &std::path::Path) -> (File, u64) {
    let bytes = std::fs::read(path).unwrap();
    let file = session::open_rw(path).unwrap();
    let stats = file.reusable_space_stats().unwrap();
    let persistence_bytes: u64 = storage::manager_and_extension_extents(&file, &bytes)
        .iter()
        .map(|range| range.length())
        .sum();
    let occupied = stats.logical_size() - stats.reusable_free_bytes() - persistence_bytes;
    (file, occupied)
}

/// How many whole, page-aligned free pages the session is offering back.
fn whole_free_pages(f: &File) -> usize {
    f.reusable_free_sections()
        .unwrap()
        .sections()
        .iter()
        .filter(|section| {
            section.address().get() % RECLAIM_PAGE == 0 && section.length().get() >= RECLAIM_PAGE
        })
        .count()
}

#[test]
fn paged_delete_of_an_empty_extensible_dataset_reclaims_its_index() {
    // The flat strategy supplies an independent index-size floor.
    let (flat, with_index) = scratch_delete_releases(
        FileSpaceStrategy::FsmAggr,
        true,
        "hdf5_pure_fs_ea_flat_ext.h5",
    );
    flat.close().unwrap();
    let (flat, without_index) = scratch_delete_releases(
        FileSpaceStrategy::FsmAggr,
        false,
        "hdf5_pure_fs_ea_flat_fixed.h5",
    );
    flat.close().unwrap();
    let index_bytes = with_index - without_index;
    assert!(
        index_bytes >= 256,
        "the control must measure a real Extensible Array, not {index_bytes} bytes"
    );

    let path = temp::temp_path("hdf5_pure_fs_ea_paged.h5");
    let f = churn_fixture(&path, FileSpaceStrategy::Page);
    f.root()
        .create_group_with("scratch", |g| {
            g.create_dataset("log", |b| {
                b.with_data::<i32>(&[])
                    .with_shape(&[0])
                    .with_chunks(&[64])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            });
        })
        .unwrap();
    f.commit().unwrap();
    f.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let reader = File::open(&path).unwrap();
    let allocations = storage::empty_extensible_array_extents(&reader, &bytes);
    let keep = storage::header_extents(
        &reader,
        &bytes,
        storage::root_object_address(&reader, &bytes, "keep"),
    );
    storage::assert_unavailable(&reader, &allocations);
    assert!(allocations.iter().any(|allocation| {
        keep.iter().any(|live| {
            allocation.start().get() / RECLAIM_PAGE == live.start().get() / RECLAIM_PAGE
        })
    }));
    reader.close().unwrap();
    let f = File::open_rw(&path).unwrap();
    // An index allocation shares a page with `keep`'s live header.
    assert_eq!(
        whole_free_pages(&f),
        0,
        "the live index must hold its page back"
    );
    let before = f.reusable_space_stats().unwrap().reusable_free_bytes();
    f.root().delete("scratch").unwrap();
    f.commit().unwrap();
    let released = f.reusable_space_stats().unwrap().reusable_free_bytes() - before;
    assert!(
        released >= index_bytes,
        "a paged delete must give back the chunk index too ({released} bytes for \
         a subtree whose index alone is {index_bytes})"
    );
    let free = f.reusable_free_sections().unwrap();
    let eof = f.reusable_space_stats().unwrap().logical_size();
    for allocation in &allocations {
        let mut cursor = allocation.start().get();
        let end = allocation.end().get().min(eof);
        for section in free.sections() {
            if section.address().get() <= cursor && section.end_address().get() > cursor {
                cursor = section.end_address().get().min(end);
            }
        }
        assert!(
            cursor >= end,
            "original index allocation {allocation:?} is not reusable or truncated"
        );
    }
    storage::assert_unavailable(&f, &keep);
    f.close().unwrap();
    file_space::assert_eof_matches_physical_size(&path);
    let closed_bytes = std::fs::read(&path).unwrap();
    let reader = File::open(&path).unwrap();
    let report = reader.persisted_free_sections().unwrap().unwrap();
    let closing_metadata = storage::manager_and_extension_extents(&reader, &closed_bytes);
    for allocation in allocations {
        if allocation.start().get() >= reader.file_size() {
            continue;
        }
        let end = allocation.end().get().min(reader.file_size());
        let in_free_managers = report.managers().iter().any(|manager| {
            matches!(
                manager.role(),
                FreeSpaceManagerRole::PageSmallMetadata | FreeSpaceManagerRole::PageLargeGeneric
            ) && manager.free_sections().sections().iter().any(|section| {
                reader.resolve_address(section.address()).unwrap().get() <= allocation.start().get()
                    && reader.resolve_address(section.end_address()).unwrap().get() >= end
            })
        });
        let reused_by_closing_metadata = closing_metadata.iter().any(|extent| {
            extent.start().get() < end && extent.end().get() > allocation.start().get()
        });
        assert!(
            in_free_managers || reused_by_closing_metadata,
            "original index allocation {allocation:?} is neither persisted as metadata free space nor reused by closing managers"
        );
    }
    reader.close().unwrap();
}

/// The reporter's loop (issue #388): a paged persisting file that creates a
/// scratch group of empty resizable datasets, commits, deletes it, and commits
/// again reaches a steady size and stops growing a kilobyte per cycle.
///
/// A long-lived `keep` group goes in first so the space each cycle vacates is
/// interior, which makes reuse (not truncation)
/// the only way the file can stop growing.
#[test]
fn paged_group_churn_with_empty_datasets_reaches_a_steady_size() {
    const CYCLES: usize = 40;

    let path = temp::temp_path("hdf5_pure_fs_paged_empty_churn.h5");
    let f = churn_fixture(&path, FileSpaceStrategy::Page);
    let mut sizes = Vec::with_capacity(CYCLES);
    let mut used = Vec::with_capacity(CYCLES);
    for cycle in 0..CYCLES {
        let name = format!("scratch_{cycle}");
        f.root()
            .create_group_with(&name, |g| {
                for i in 0..3 {
                    g.create_dataset(&format!("log{i}"), |b| {
                        b.with_data::<i32>(&[])
                            .with_shape(&[0])
                            .with_chunks(&[64])
                            .with_maxshape(&[MaxExtent::unlimited()]);
                    });
                }
            })
            .unwrap();
        f.commit().unwrap();
        f.root().delete(&name).unwrap();
        f.commit().unwrap();
        f.sync().unwrap();
        let stats = f.reusable_space_stats().unwrap();
        sizes.push(f.file_size());
        used.push(f.file_size() - stats.reusable_free_bytes());
    }
    f.close().unwrap();
    assert_churn_settled(&sizes, &used);
    assert_churn_survivors(&path);
}

/// The reporter's loop for issue #413: a persisting file that creates a group of
/// resizable datasets, appends a payload onto each **in place**, commits, deletes
/// the group, commits again, and repeats, reaches a steady size.
///
/// Returns the file size and the space neither live nor reusable after every
/// cycle, and leaves one populated group in the closed file for the caller to
/// inspect.
///
/// The payload is a few kilobytes per dataset, far under the megabyte an
/// immediate append draws from the on-disk managers at most. A *floor* of that
/// size on the draw meant no hole this loop left was ever spent, so the file
/// grew by a payload (a page, on a paged file) per cycle while reporting all of
/// it as reusable. The empty-dataset loop of issue #388 and the staged append
/// were both stable, and this in-place one was not. A long-lived `keep` group
/// goes in first so the space each cycle vacates is interior, which makes
/// reuse, not truncation, the only way to stop growing.
fn populated_group_churn(
    path: &std::path::Path,
    strategy: FileSpaceStrategy,
    cycles: usize,
) -> (Vec<u64>, Vec<u64>) {
    let f = churn_fixture(path, strategy);
    let mut sizes = Vec::with_capacity(cycles);
    let mut used = Vec::with_capacity(cycles);
    let payload: Vec<i32> = (0..CHURN_ROWS as i32).collect();
    let populate = |name: &str| {
        f.root()
            .create_group_with(name, |g| {
                for i in 0..3 {
                    g.create_dataset(&format!("log{i}"), |b| {
                        b.with_data::<i32>(&[])
                            .with_shape(&[0])
                            .with_chunks(&[64])
                            .with_maxshape(&[MaxExtent::unlimited()]);
                    });
                }
            })
            .unwrap();
        f.commit().unwrap();
        for i in 0..3 {
            f.dataset(&format!("{name}/log{i}"))
                .unwrap()
                .append(&payload)
                .unwrap();
        }
        f.commit().unwrap();
    };
    for cycle in 0..cycles {
        let name = format!("scratch_{cycle}");
        populate(&name);
        f.root().delete(&name).unwrap();
        f.commit().unwrap();
        f.sync().unwrap();
        let stats = f.reusable_space_stats().unwrap();
        sizes.push(f.file_size());
        used.push(f.file_size() - stats.reusable_free_bytes());
    }
    populate("last");
    f.close().unwrap();
    (sizes, used)
}

/// Checks that the final third's peaks in file size and used space are at most the middle third's.
fn assert_churn_settled(sizes: &[u64], used: &[u64]) {
    let third = sizes.len() / 3;
    let peak = |xs: &[u64]| xs.iter().copied().max().expect("a non-empty run");
    assert!(
        peak(&sizes[2 * third..]) <= peak(&sizes[third..2 * third]),
        "the file must stop growing once the churn is in its steady state \
         (sizes: {sizes:?})"
    );
    assert!(
        peak(&used[2 * third..]) <= peak(&used[third..2 * third]),
        "space that is neither live nor reusable must stop accumulating \
         (used: {used:?})"
    );
}

/// What every churn loop over a [`churn_fixture`] leaves behind: the long-lived
/// group intact, every scratch group gone, and the recorded end-of-file true.
fn assert_churn_survivors(path: &std::path::Path) {
    let f = File::open(path).unwrap();
    assert_eq!(
        f.group("keep").unwrap().attrs().unwrap().get("kind"),
        Some(&AttrValue::I64(1))
    );
    test_util_hdf5::assertion::path_not_found(f.group("scratch_0").unwrap_err(), "scratch_0");
    drop(f);
    file_space::assert_eof_matches_physical_size(path);
}

/// The populated group [`populated_group_churn`] leaves behind reads back in
/// full.
fn assert_last_group_populated(path: &std::path::Path) {
    let f = File::open(path).unwrap();
    let want: Vec<i32> = (0..CHURN_ROWS as i32).collect();
    for i in 0..3 {
        assert_eq!(
            f.dataset(&format!("last/log{i}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            want
        );
    }
}

/// A paged persisting file under the populated delete-and-recreate loop of
/// issue #413 reaches a steady size, and every page it reused holds one kind of
/// byte.
#[test]
fn paged_group_churn_with_populated_datasets_reaches_a_steady_size() {
    let path = temp::temp_path("hdf5_pure_fs_paged_populated_churn.h5");
    let (sizes, used) = populated_group_churn(&path, FileSpaceStrategy::Page, 30);
    assert_churn_settled(&sizes, &used);
    assert_churn_survivors(&path);
    assert_last_group_populated(&path);
    let last = ["last/log0", "last/log1", "last/log2"];
    paged::assert_pages_homogeneous(&path, RECLAIM_PAGE, &last);
    support::assert_no_persisted_free_space_holds_live_chunks(&path, &last);
}

/// The flat persisting strategy under the same loop (issue #413). The reporter
/// measured it as the one that recycled. It had the same floor on its draw, and
/// on top of that the draw's own manager rewrite had nowhere to put its tail once
/// the draw had emptied the file's one free list, so it appended a tail at
/// end-of-file per draw.
#[test]
fn persisting_group_churn_with_populated_datasets_reaches_a_steady_size() {
    let path = temp::temp_path("hdf5_pure_fs_flat_populated_churn.h5");
    let (sizes, used) = populated_group_churn(&path, FileSpaceStrategy::FsmAggr, 30);
    assert_churn_settled(&sizes, &used);
    assert_churn_survivors(&path);
    assert_last_group_populated(&path);
    support::assert_no_persisted_free_space_holds_live_chunks(
        &path,
        &["last/log0", "last/log1", "last/log2"],
    );
}
