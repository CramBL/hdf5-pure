use alloc::collections::BTreeSet;
use std::path::Path;

use hdf5_pure::{File, FileAccessProperties, SyncPolicy};
use hdf5_pure_core::{AddressRange, PhysicalAddress};
use rstest::rstest;
use test_util::allocation::{self, Measured};
use test_util::range;
use test_util::temp;
use test_util::temp::TempPath;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::persisted::{ManagerSlot, PersistedImage, PersistedStrategy};
use test_util_hdf5::session;
use test_util_hdf5::storage;

#[rstest]
#[case::flat_overwrite_always(PersistedStrategy::FsmAggr, Edit::Overwrite, SyncPolicy::Always)]
#[case::page_overwrite_always(PersistedStrategy::Page, Edit::Overwrite, SyncPolicy::Always)]
#[case::flat_overwrite_on_close(PersistedStrategy::FsmAggr, Edit::Overwrite, SyncPolicy::OnClose)]
#[case::page_overwrite_on_close(PersistedStrategy::Page, Edit::Overwrite, SyncPolicy::OnClose)]
fn commits_that_leave_reusable_sections_unchanged_allocate_independently_of_their_count(
    #[case] strategy: PersistedStrategy,
    #[case] edit: Edit,
    #[case] sync_policy: SyncPolicy,
) {
    let region = format!("unchanged_sections_{strategy:?}_{edit:?}_{sync_policy:?}");
    let few = measure_session(&region, strategy, edit, sync_policy, FEW_SECTIONS);
    let many = measure_session(&region, strategy, edit, sync_policy, MANY_SECTIONS);
    let sections = fixture_sections(MANY_SECTIONS);
    let (copy, control) = allocation::measure(&format!("{region}_copy"), || sections.clone());
    assert_eq!(copy, sections);
    for (few, many) in few.commits.into_iter().zip(many.commits) {
        assert!(few.blocks > 0, "{few}");
        assert_eq!(many.blocks, few.blocks, "{few}; {many}");
        assert_eq!(many.bytes, few.bytes, "{few}; {many}");
        assert_eq!(many.peak_bytes, few.peak_bytes, "{few}; {many}");
        assert!(control.bytes > many.bytes, "{control}; {many}");
    }
}

#[rstest]
#[case::flat_creation(
    PersistedStrategy::FsmAggr,
    Edit::Create,
    GrowthLimit { blocks: 16, bytes_per_section: 295, peak_bytes_per_section: 112 }
)]
#[case::flat_deletion(
    PersistedStrategy::FsmAggr,
    Edit::Delete,
    GrowthLimit { blocks: 12, bytes_per_section: 75, peak_bytes_per_section: 40 }
)]
#[case::page_creation(
    PersistedStrategy::Page,
    Edit::Create,
    GrowthLimit { blocks: 32, bytes_per_section: 162, peak_bytes_per_section: 80 }
)]
#[case::page_deletion(
    PersistedStrategy::Page,
    Edit::Delete,
    GrowthLimit { blocks: 0, bytes_per_section: 0, peak_bytes_per_section: 0 }
)]
fn commits_that_change_reusable_sections_bound_allocations_per_section(
    #[case] strategy: PersistedStrategy,
    #[case] edit: Edit,
    #[case] limit: GrowthLimit,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync_policy: SyncPolicy,
) {
    let region = format!("changed_sections_{strategy:?}_{edit:?}_{sync_policy:?}");
    let few = measure_session(&region, strategy, edit, sync_policy, FEW_SECTIONS);
    let many = measure_session(&region, strategy, edit, sync_policy, MANY_SECTIONS);
    for (few, many) in few.commits.into_iter().zip(many.commits) {
        limit.assert_covers(few, many);
    }
}

#[rstest]
#[case::flat(
    PersistedStrategy::FsmAggr,
    GrowthLimit { blocks: 24, bytes_per_section: 245, peak_bytes_per_section: 90 }
)]
#[case::page(
    PersistedStrategy::Page,
    GrowthLimit { blocks: 24, bytes_per_section: 122, peak_bytes_per_section: 56 }
)]
fn closing_after_deletions_bounds_allocations_per_section(
    #[case] strategy: PersistedStrategy,
    #[case] limit: GrowthLimit,
) {
    let region = format!("close_after_deletions_{strategy:?}");
    let [few, many] = [FEW_SECTIONS, MANY_SECTIONS].map(|section_count| {
        measure_session(
            &region,
            strategy,
            Edit::Delete,
            SyncPolicy::OnClose,
            section_count,
        )
        .close
    });
    assert!(
        many.bytes >= MANY_SECTIONS * SERIALIZED_SECTION_LENGTH,
        "{many}"
    );
    limit.assert_covers(few, many);
}

#[rstest]
#[case::flat(
    PersistedStrategy::FsmAggr,
    GrowthLimit { blocks: 8, bytes_per_section: 100, peak_bytes_per_section: 55 }
)]
#[case::page(
    PersistedStrategy::Page,
    GrowthLimit { blocks: 24, bytes_per_section: 210, peak_bytes_per_section: 68 }
)]
fn opening_an_editing_session_bounds_allocations_per_section(
    #[case] strategy: PersistedStrategy,
    #[case] limit: GrowthLimit,
) {
    let region = format!("opened_sections_{strategy:?}");
    let [few, many] = [FEW_SECTIONS, MANY_SECTIONS].map(|section_count| {
        measure_session(
            &region,
            strategy,
            Edit::Overwrite,
            SyncPolicy::Always,
            section_count,
        )
        .open
    });
    let copy = size_of_val(fixture_sections(MANY_SECTIONS).as_slice()) as u64;
    assert!(many.live_bytes >= copy, "{many}");
    limit.assert_covers(few, many);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[rstest]
#[case::page_open(
    "page_open",
    "Open an editing session on a file with the PAGE strategy",
    PersistedStrategy::Page,
    Edit::Overwrite,
    SyncPolicy::Always,
    |costs: SessionCosts| costs.open,
)]
#[case::fsm_aggr_overwrite_commit(
    "fsm_aggr_overwrite_commit",
    "Commit an overwrite of a dataset of 64 i32 in a file with the FSM_AGGR strategy",
    PersistedStrategy::FsmAggr,
    Edit::Overwrite,
    SyncPolicy::Always,
    |costs: SessionCosts| costs.commits[0],
)]
#[case::fsm_aggr_creation_commit(
    "fsm_aggr_creation_commit",
    "Commit a new dataset of 64 i32 in a file with the FSM_AGGR strategy",
    PersistedStrategy::FsmAggr,
    Edit::Create,
    SyncPolicy::Always,
    |costs: SessionCosts| costs.commits[0],
)]
#[case::page_close_after_deletions(
    "page_close_after_deletions",
    "Close a session after 3 deletions in a file with the PAGE strategy",
    PersistedStrategy::Page,
    Edit::Delete,
    SyncPolicy::OnClose,
    |costs: SessionCosts| costs.close,
)]
#[ignore = "Measures exact allocation counts in the pinned default-feature environment"]
fn session_with_many_free_sections_matches_its_snapshot(
    #[case] snapshot_name: &str,
    #[case] operation: &str,
    #[case] strategy: PersistedStrategy,
    #[case] edit: Edit,
    #[case] sync_policy: SyncPolicy,
    #[case] operation_cost: fn(SessionCosts) -> Measured,
) {
    let region = format!("snapshot_{snapshot_name}");
    let measured = operation_cost(measure_session(
        &region,
        strategy,
        edit,
        sync_policy,
        MANY_SECTIONS,
    ));
    let report =
        measured.snapshot_report(operation, &[("free sections", &[(MANY_SECTIONS, "total")])]);
    insta::with_settings!({snapshot_path => "../baselines"}, {
        insta::assert_snapshot!(snapshot_name, report);
    });
}

// Each byte limit is below the measured growth plus one more copy of the section list.
#[derive(Clone, Copy, Debug)]
struct GrowthLimit {
    blocks: u64,
    bytes_per_section: u64,
    peak_bytes_per_section: u64,
}

impl GrowthLimit {
    fn assert_covers(self, few: Measured, many: Measured) {
        let added_sections = MANY_SECTIONS - FEW_SECTIONS;
        assert!(few.blocks > 0, "{few}");
        assert!(many.blocks <= few.blocks + self.blocks, "{few}; {many}");
        assert!(
            many.bytes <= few.bytes + self.bytes_per_section * added_sections,
            "{few}; {many}"
        );
        assert!(
            many.peak_bytes <= few.peak_bytes + self.peak_bytes_per_section * added_sections,
            "{few}; {many}"
        );
    }
}

struct SessionCosts {
    open: Measured,
    commits: [Measured; COMMITS],
    close: Measured,
}

fn measure_session(
    region: &str,
    strategy: PersistedStrategy,
    edit: Edit,
    sync_policy: SyncPolicy,
    section_count: u64,
) -> SessionCosts {
    let path = write_fragmented_file(strategy, edit, section_count);
    let persisted = persisted_sections(&File::open(&path).unwrap());
    // Opening is measured first: the profiler has to see the blocks that a commit reallocates.
    let (file, open) = allocation::measure(&format!("{region}_{section_count}_open"), || {
        File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(sync_policy),
        )
        .unwrap()
    });
    assert_eq!(free_sections(&file), persisted);
    let commits = ITEMS.map(|item| {
        let before = free_sections(&file);
        let existing = (!matches!(edit, Edit::Create)).then(|| data_section(&file, item));
        edit.stage(&file, item);
        let ((), measured) =
            allocation::measure(&format!("{region}_{section_count}_commit_{item}"), || {
                file.commit().unwrap()
            });
        let after = free_sections(&file);
        let data = existing.unwrap_or_else(|| data_section(&file, item));
        let reusable = (before.contains(&data), after.contains(&data));
        match edit {
            Edit::Create => assert_eq!(reusable, (true, false)),
            Edit::Delete => assert_eq!(reusable, (false, true)),
            Edit::Overwrite => {
                assert_eq!(reusable, (false, false));
                assert_eq!(after, before);
            }
        }
        measured
    });
    let ((), close) = allocation::measure(&format!("{region}_{section_count}_close"), || {
        file.close().unwrap();
    });
    edit.assert_values(&path);
    assert_fixture_sections_are_free_or_allocated(&path, section_count);
    SessionCosts {
        open,
        commits,
        close,
    }
}

#[derive(Clone, Copy, Debug)]
enum Edit {
    Create,
    Delete,
    Overwrite,
}

impl Edit {
    fn stage(self, file: &File, item: &str) {
        match self {
            Self::Create => create_dataset(file, item, &NEW_VALUES),
            Self::Delete => file.root().delete(item).unwrap(),
            Self::Overwrite => file
                .dataset(item)
                .unwrap()
                .write_staged(|builder| {
                    builder.with_data::<i32>(&NEW_VALUES);
                })
                .unwrap(),
        }
    }

    fn assert_values(self, path: &Path) {
        let file = File::open(path).unwrap();
        let mut names = file.root().datasets().unwrap();
        names.sort_unstable();
        if matches!(self, Self::Delete) {
            assert_eq!(names, [KEPT]);
        } else {
            assert_eq!(names, [ITEMS.as_slice(), &[KEPT]].concat());
            for item in ITEMS {
                let values = file.dataset(item).unwrap().read::<i32>().unwrap();
                assert_eq!(values, NEW_VALUES);
            }
        }
        let kept = file.dataset(KEPT).unwrap().read::<i32>().unwrap();
        assert_eq!(kept, OLD_VALUES);
    }
}

fn write_fragmented_file(strategy: PersistedStrategy, edit: Edit, section_count: u64) -> TempPath {
    let path = temp::temp_path("fragmented-session.h5");
    let mut image = PersistedImage::new(&path, strategy, 1);
    image.set_eof(FIRST_SECTION + section_count * SECTION_STRIDE);
    image.manager(
        match strategy {
            PersistedStrategy::FsmAggr => ManagerSlot::Metadata,
            PersistedStrategy::Page => ManagerSlot::Raw,
        },
        &fixture_sections(section_count),
    );
    image.write(&path);
    let file = session::open_rw(&path).unwrap();
    create_dataset(&file, KEPT, &OLD_VALUES);
    if !matches!(edit, Edit::Create) {
        for item in ITEMS {
            create_dataset(&file, item, &OLD_VALUES);
        }
    }
    file.commit().unwrap();
    file.close().unwrap();
    path
}

fn fixture_sections(section_count: u64) -> Vec<(u64, u64)> {
    (0..section_count)
        .map(|index| (FIRST_SECTION + index * SECTION_STRIDE, SECTION_LENGTH))
        .collect()
}

fn create_dataset(file: &File, link_name: &str, values: &[i32]) {
    file.root()
        .create_dataset(link_name, |builder| {
            builder.with_data::<i32>(values);
        })
        .unwrap();
}

fn assert_fixture_sections_are_free_or_allocated(path: &Path, section_count: u64) {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let mut allocated = storage::file_metadata_extents(&file, &bytes);
    for link_name in file.root().datasets().unwrap() {
        let header = storage::root_object_address(&file, &bytes, &link_name);
        allocated.extend(storage::header_extents(&file, &bytes, header));
        let (start, length) = data_section(&file, &link_name);
        allocated.push(AddressRange::new(PhysicalAddress::new(start), length).unwrap());
    }
    storage::assert_unavailable(&file, &allocated);
    let free = persisted_sections(&file);
    let accounted: Vec<_> = allocated
        .iter()
        .map(|extent| (extent.start().get(), extent.length()))
        .chain(free.iter().copied())
        .collect();
    for (start, length) in fixture_sections(section_count)
        .into_iter()
        .filter(|section| !free.contains(section))
    {
        assert_eq!(
            range::covered_len(&accounted, &(start..start + length)),
            length,
            "section at {start}"
        );
    }
}

fn free_sections(file: &File) -> BTreeSet<(u64, u64)> {
    file.reusable_free_sections()
        .unwrap()
        .sections()
        .iter()
        .map(|section| (section.address().get(), section.length().get()))
        .collect()
}

fn persisted_sections(file: &File) -> BTreeSet<(u64, u64)> {
    file.persisted_free_sections()
        .unwrap()
        .unwrap()
        .sections()
        .map(|section| (section.address().get(), section.length().get()))
        .collect()
}

fn data_section(file: &File, link_name: &str) -> (u64, u64) {
    let extent = file_space::contiguous_extent(file, link_name);
    (extent.start, extent.end - extent.start)
}

const COMMITS: usize = 3;
const ITEMS: [&str; COMMITS] = ["item_0", "item_1", "item_2"];
const KEPT: &str = "kept";
const OLD_VALUES: [i32; 64] = [7; 64];
const NEW_VALUES: [i32; 64] = [9; 64];
// Few sections added by a session leave both counts below a power of two, where vectors double.
const FEW_SECTIONS: u64 = 240;
const MANY_SECTIONS: u64 = 3_840;
const FIRST_SECTION: u64 = 0x4_0000;
const SECTION_LENGTH: u64 = 256;
const SECTION_STRIDE: u64 = 2 * SECTION_LENGTH;
// Each section record stores an 8-byte address and a 1-byte type.
const SERIALIZED_SECTION_LENGTH: u64 = 9;
