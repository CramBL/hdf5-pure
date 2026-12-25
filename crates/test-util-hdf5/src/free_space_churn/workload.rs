//! Free-space churn workload driver, session reopen checkpoints, and run metrics.

use alloc::collections::{BTreeSet, VecDeque};
use std::path::Path;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::FreeSections;
use hdf5_pure_engine::PersistedFreeSections;
use hdf5_pure_engine::ReusableSpaceStats;
use test_util::temp;

use super::epoch::{self, Coverage, EpochSpec};
use super::options::{Base, Lifecycle, ReopenReason, Strategy};
use crate::file_space;

/// Runs the churn workload and returns its growth, reuse, and free-space report.
///
/// # Panics
///
/// Panics if a file operation fails or a workload assertion fails.
pub fn run_churn(lifecycle: Lifecycle, strategy: Strategy, base: Base) -> ChurnReport {
    run_churn_inner(lifecycle, strategy, base, None::<fn(&Path, &str)>)
}

/// Runs churn with observations after each intended close and before the next writing session.
///
/// The observer receives the closed file's path and a checkpoint label. For
/// [`Lifecycle::ContinuousOpen`], it runs only after the final close.
///
/// # Panics
///
/// Panics if a file operation fails, a workload assertion fails, or the observer panics.
pub fn run_churn_observed(
    lifecycle: Lifecycle,
    strategy: Strategy,
    base: Base,
    observer: impl FnMut(&Path, &str),
) -> ChurnReport {
    run_churn_inner(lifecycle, strategy, base, Some(observer))
}

/// The allocation, lifecycle, and coverage observations from a churn run.
#[derive(Debug)]
pub struct ChurnReport {
    pub(super) lifecycle: Lifecycle,
    pub(super) epochs_written: usize,
    pub(super) epochs_deleted: usize,
    pub(super) epochs_live: usize,
    pub(super) epochs_before_first_delete: usize,
    pub(super) churn_epochs_after_first_delete: usize,
    pub(super) writable_opens: usize,
    pub(super) closes: usize,
    pub(super) reopens: usize,
    pub(super) peak_physical_size: u64,
    pub(super) peak_logical_size: u64,
    pub(super) peak_pressure: u64,
    pub(super) peak_reusable_free: u64,
    pub(super) epoch_writes_growing_physical_file: usize,
    pub(super) epoch_writes_without_physical_growth: usize,
    pub(super) post_churn_epoch_writes_without_physical_growth: usize,
    pub(super) max_epochs_deleted_in_one_wave: usize,
    pub(super) deletion_waves: Vec<DeletionWave>,
    pub(super) reopen_checkpoints: Vec<ReopenCheckpoint>,
    pub(super) coverage: Coverage,
    pub(super) final_state: FinalState,
    pub(super) after_close_free: PersistedFreeSections,
    pub(super) after_close_physical_size: u64,
    pub(super) after_close_logical_size: u64,
}

fn run_churn_inner(
    lifecycle: Lifecycle,
    strategy: Strategy,
    base: Base,
    mut observer: Option<impl FnMut(&Path, &str)>,
) -> ChurnReport {
    let path = temp::temp_path(&format!(
        "hdf5_pure_free_space_churn_{}_{}_{}.h5",
        lifecycle.label(),
        strategy.label(),
        base.label()
    ));
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("sentinel")
        .with_data::<i32>(&[7, 11, 13, 17]);
    strategy.configure(&mut builder);
    let stamped = base.write(&path, builder);
    assert!(base.image_size(&path) <= MAX_FILE_BYTES);

    let mut session = Some(base.open(&path));
    let mut writable_opens = 1usize;
    let mut closes = 0usize;
    let mut reopens = 0usize;
    let mut live = VecDeque::new();
    let mut created_names = BTreeSet::new();
    let mut deletion_waves = Vec::new();
    let mut reopen_checkpoints = Vec::new();
    let mut epochs_written = 0usize;
    let mut epochs_deleted = 0usize;
    let mut first_delete_after = None;
    let mut churn_epochs_after_first_delete = 0usize;
    let mut stats = RunStats {
        peak_physical_size: base.image_size(&path),
        peak_logical_size: 0,
        peak_pressure: 0,
        peak_reusable_free: 0,
        epoch_writes_growing_physical_file: 0,
        epoch_writes_without_physical_growth: 0,
        post_churn_epoch_writes_without_physical_growth: 0,
        reuse_write_observed: false,
        deletion_reduced_pressure_or_created_free: false,
    };

    while first_delete_after.is_none()
        || churn_epochs_after_first_delete < CHURN_EPOCHS_AFTER_FIRST_DELETE
    {
        let sequence = epochs_written;
        let spec = EpochSpec::new(sequence);
        assert!(
            created_names.insert(spec.name()),
            "epoch names must be unique"
        );

        let file = session.as_ref().unwrap();
        let before_stats = file.reusable_space_stats().unwrap();
        let before_sections = file.reusable_free_sections().unwrap();
        let before_pressure = pressure(base, &before_stats, &before_sections);
        let before_physical = base.image_size(&path);

        epoch::write_epoch(file, spec);
        file.commit().unwrap();
        live.push_back(sequence);
        epochs_written += 1;
        if first_delete_after.is_some() {
            churn_epochs_after_first_delete += 1;
        }

        let mut sample = collect_sample(
            &path,
            base,
            file,
            sequence,
            live.len(),
            epochs_written,
            epochs_deleted,
        );
        stats.observe_epoch(sample);
        if sample.physical_size > before_physical {
            stats.epoch_writes_growing_physical_file += 1;
        } else {
            stats.epoch_writes_without_physical_growth += 1;
            if first_delete_after.is_some() {
                stats.post_churn_epoch_writes_without_physical_growth += 1;
            }
        }
        if first_delete_after.is_some()
            && sample.physical_size <= before_physical
            && sample.reusable_free < before_stats.reusable_free_bytes()
            && sample.pressure > before_pressure
        {
            stats.reuse_write_observed = true;
        }

        if sample.pressure > HIGH_WATER_BYTES {
            let wave_before = sample;
            let active_before = live.len();
            let mut deleted = 0usize;
            while sample.pressure > LOW_WATER_BYTES {
                let oldest = live.pop_front().expect("high pressure implies live epochs");
                assert_eq!(
                    oldest, epochs_deleted,
                    "deletion must remain FIFO from the oldest live epoch"
                );
                file.root().delete(&EpochSpec::new(oldest).name()).unwrap();
                file.commit().unwrap();
                epochs_deleted += 1;
                deleted += 1;
                if first_delete_after.is_none() {
                    first_delete_after = Some(epochs_written);
                }
                sample = collect_sample(
                    &path,
                    base,
                    file,
                    sequence,
                    live.len(),
                    epochs_written,
                    epochs_deleted,
                );
                stats.observe_state(
                    sample.physical_size,
                    sample.logical_size,
                    sample.reusable_free,
                    sample.pressure,
                );
            }
            assert!(deleted > 0);
            assert!(
                sample.reusable_free > wave_before.reusable_free
                    || sample.pressure < wave_before.pressure,
                "an interior deletion wave must create reusable space or reduce pressure"
            );
            stats.deletion_reduced_pressure_or_created_free = true;
            deletion_waves.push(DeletionWave {
                index: deletion_waves.len() + 1,
                after_epoch: sequence,
                active_before,
                deleted,
                active_after: live.len(),
                physical_size: sample.physical_size,
                logical_size: sample.logical_size,
                reusable_free: sample.reusable_free,
                pressure: sample.pressure,
            });

            if lifecycle == Lifecycle::ReopenFrequently {
                reopen_session(
                    &path,
                    base,
                    &mut session,
                    ReopenReason::DeletionWave,
                    sequence,
                    &live,
                    epochs_written,
                    &mut reopen_checkpoints,
                    &mut writable_opens,
                    &mut closes,
                    &mut reopens,
                    &mut stats,
                    &mut observer,
                );
            }
        } else if lifecycle == Lifecycle::ReopenFrequently
            && first_delete_after.is_none()
            && epochs_written.is_multiple_of(INITIAL_REOPEN_INTERVAL)
        {
            reopen_session(
                &path,
                base,
                &mut session,
                ReopenReason::InitialFill,
                sequence,
                &live,
                epochs_written,
                &mut reopen_checkpoints,
                &mut writable_opens,
                &mut closes,
                &mut reopens,
                &mut stats,
                &mut observer,
            );
        }
    }

    let epochs_before_first_delete = first_delete_after.expect("churn must reach a deletion wave");
    assert!(churn_epochs_after_first_delete >= CHURN_EPOCHS_AFTER_FIRST_DELETE);
    assert!(
        deletion_waves.len() > 1,
        "sustained churn must create multiple deletion waves"
    );
    let max_epochs_deleted_in_one_wave = deletion_waves
        .iter()
        .map(|wave| wave.deleted)
        .max()
        .unwrap();
    assert!(
        max_epochs_deleted_in_one_wave > 1,
        "low-water hysteresis must produce a multi-epoch deletion wave"
    );

    if lifecycle == Lifecycle::ReopenBeforeFinalCheck {
        reopen_session(
            &path,
            base,
            &mut session,
            ReopenReason::FinalCheck,
            epochs_written - 1,
            &live,
            epochs_written,
            &mut reopen_checkpoints,
            &mut writable_opens,
            &mut closes,
            &mut reopens,
            &mut stats,
            &mut observer,
        );
    }

    // ContinuousOpen validates all epochs before its editing session closes.
    let file = session.as_ref().unwrap();
    let coverage = epoch::validate_all_epochs(file, &live, epochs_written);
    assert_eq!(
        file.dataset("sentinel").unwrap().read::<i32>().unwrap(),
        vec![7, 11, 13, 17]
    );
    let final_state = final_state(&path, base, file, &live);
    stats.observe_state(
        final_state.physical_size,
        final_state.logical_size,
        final_state.reusable_free,
        final_state.pressure,
    );

    let closing = session.take().unwrap();
    closing.close().unwrap();
    closes += 1;
    if let Some(stamped) = stamped {
        stamped.assert_unchanged(&path);
    }
    let released_physical_size = base.image_size(&path);
    assert!(released_physical_size <= MAX_FILE_BYTES);
    stats.peak_physical_size = stats.peak_physical_size.max(released_physical_size);
    file_space::assert_eof_matches_physical_size(&path);
    let reader = File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("sentinel").unwrap().read::<i32>().unwrap(),
        vec![7, 11, 13, 17]
    );
    let after_close_free = reader
        .persisted_free_sections()
        .unwrap()
        .expect("the churn strategy configures persistence");
    let after_close_logical_size = reader
        .superblock()
        .eof_address()
        .get()
        .checked_sub(base.userblock())
        .expect("the logical EOF includes the userblock");
    let after_close_coverage = epoch::validate_all_epochs(&reader, &live, epochs_written);
    assert_eq!(after_close_coverage, coverage);
    reader.close().unwrap();
    if let Some(observer) = &mut observer {
        observer(&path, "final-close");
    }

    let RunStats {
        peak_physical_size,
        peak_logical_size,
        peak_pressure,
        peak_reusable_free,
        epoch_writes_growing_physical_file,
        epoch_writes_without_physical_growth,
        post_churn_epoch_writes_without_physical_growth,
        reuse_write_observed,
        deletion_reduced_pressure_or_created_free,
    } = stats;
    assert!(deletion_reduced_pressure_or_created_free);
    assert!(
        reuse_write_observed,
        "a post-delete epoch must increase allocation pressure without growing the physical file"
    );
    assert!(
        post_churn_epoch_writes_without_physical_growth > 0,
        "at least one epoch write after churn begins must avoid physical growth"
    );

    ChurnReport {
        lifecycle,
        epochs_written,
        epochs_deleted,
        epochs_live: live.len(),
        epochs_before_first_delete,
        churn_epochs_after_first_delete,
        writable_opens,
        closes,
        reopens,
        peak_physical_size,
        peak_logical_size,
        peak_pressure,
        peak_reusable_free,
        epoch_writes_growing_physical_file,
        epoch_writes_without_physical_growth,
        post_churn_epoch_writes_without_physical_growth,
        max_epochs_deleted_in_one_wave,
        deletion_waves,
        reopen_checkpoints,
        coverage,
        final_state,
        after_close_free,
        after_close_physical_size: released_physical_size,
        after_close_logical_size,
    }
}

struct RunStats {
    peak_physical_size: u64,
    peak_logical_size: u64,
    peak_pressure: u64,
    peak_reusable_free: u64,
    epoch_writes_growing_physical_file: usize,
    epoch_writes_without_physical_growth: usize,
    post_churn_epoch_writes_without_physical_growth: usize,
    reuse_write_observed: bool,
    deletion_reduced_pressure_or_created_free: bool,
}

impl RunStats {
    fn observe_epoch(
        &mut self,
        ChurnSample {
            sequence,
            active_epochs,
            physical_size,
            logical_size,
            reusable_free,
            pressure,
            cumulative_epochs_written,
            cumulative_epochs_deleted,
        }: ChurnSample,
    ) {
        assert_eq!(
            active_epochs,
            cumulative_epochs_written - cumulative_epochs_deleted
        );
        assert_eq!(sequence + 1, cumulative_epochs_written);
        self.observe_state(physical_size, logical_size, reusable_free, pressure);
    }

    fn observe_state(
        &mut self,
        physical_size: u64,
        logical_size: u64,
        reusable_free: u64,
        pressure: u64,
    ) {
        self.peak_physical_size = self.peak_physical_size.max(physical_size);
        self.peak_logical_size = self.peak_logical_size.max(logical_size);
        self.peak_pressure = self.peak_pressure.max(pressure);
        self.peak_reusable_free = self.peak_reusable_free.max(reusable_free);
    }
}

fn collect_sample(
    path: &Path,
    base: Base,
    file: &File,
    sequence: usize,
    active_epochs: usize,
    cumulative_epochs_written: usize,
    cumulative_epochs_deleted: usize,
) -> ChurnSample {
    let summary = file.reusable_space_stats().unwrap();
    let sections = file.reusable_free_sections().unwrap();
    let pressure = pressure(base, &summary, &sections);
    let physical_size = base.image_size(path);
    assert!(
        physical_size <= MAX_FILE_BYTES,
        "physical file length {physical_size} exceeded {MAX_FILE_BYTES}"
    );
    ChurnSample {
        sequence,
        active_epochs,
        physical_size,
        logical_size: base.logical_size(&summary),
        reusable_free: summary.reusable_free_bytes(),
        pressure,
        cumulative_epochs_written,
        cumulative_epochs_deleted,
    }
}

fn reopen_session(
    path: &Path,
    base: Base,
    session: &mut Option<File>,
    reason: ReopenReason,
    after_epoch: usize,
    live: &VecDeque<usize>,
    epochs_written: usize,
    checkpoints: &mut Vec<ReopenCheckpoint>,
    writable_opens: &mut usize,
    closes: &mut usize,
    reopens: &mut usize,
    stats: &mut RunStats,
    observer: &mut Option<impl FnMut(&Path, &str)>,
) {
    session
        .take()
        .expect("an editing session is open")
        .close()
        .unwrap();
    *closes += 1;
    let physical_size = base.image_size(path);
    assert!(physical_size <= MAX_FILE_BYTES);
    if let Some(observer) = observer {
        observer(
            path,
            &format!("{}-after-epoch-{after_epoch}", reason.label()),
        );
    }
    let persisted_free = persisted_free_bytes(path);
    let reopened = base.open(path);
    let summary = reopened.reusable_space_stats().unwrap();
    let sections = reopened.reusable_free_sections().unwrap();
    let reopened_pressure = pressure(base, &summary, &sections);
    assert_eq!(
        summary.reusable_free_bytes(),
        persisted_free,
        "a reopened bounded session must recover all persisted reusable free space"
    );
    epoch::validate_reopen_live_data(&reopened, live, epochs_written);
    let recovered_free = summary.reusable_free_bytes();
    stats.observe_state(
        physical_size,
        base.logical_size(&summary),
        recovered_free,
        reopened_pressure,
    );
    *writable_opens += 1;
    *reopens += 1;
    checkpoints.push(ReopenCheckpoint {
        index: checkpoints.len() + 1,
        reason,
        after_epoch,
        physical_size,
        persisted_free,
        recovered_free,
    });
    *session = Some(reopened);
}

fn persisted_free_bytes(path: &Path) -> u64 {
    File::open(path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .expect("the churn strategy configures persistence")
        .free_bytes()
}

fn final_state(path: &Path, base: Base, file: &File, live: &VecDeque<usize>) -> FinalState {
    let summary = file.reusable_space_stats().unwrap();
    let sections = file.reusable_free_sections().unwrap();
    let pressure = pressure(base, &summary, &sections);
    let physical_size = base.image_size(path);
    assert!(physical_size <= MAX_FILE_BYTES);
    assert_eq!(summary.logical_size(), file.file_size());

    FinalState {
        physical_size,
        logical_size: base.logical_size(&summary),
        reusable_free: summary.reusable_free_bytes(),
        reusable_free_regions: sections.section_count(),
        pressure,
        live_epochs: live.len(),
    }
}

fn pressure(
    base: Base,
    stats: &ReusableSpaceStats,
    sections: &FreeSections<PhysicalAddress>,
) -> u64 {
    crate::assert_free_sections_consistent!(stats, sections, PhysicalAddress);
    base.logical_size(stats)
        .checked_sub(stats.reusable_free_bytes())
        .expect("reusable free cannot exceed logical size")
}

#[derive(Clone, Copy)]
struct ChurnSample {
    sequence: usize,
    active_epochs: usize,
    physical_size: u64,
    logical_size: u64,
    reusable_free: u64,
    pressure: u64,
    cumulative_epochs_written: usize,
    cumulative_epochs_deleted: usize,
}

#[derive(Debug)]
pub(super) struct DeletionWave {
    pub(super) index: usize,
    pub(super) after_epoch: usize,
    pub(super) active_before: usize,
    pub(super) deleted: usize,
    pub(super) active_after: usize,
    pub(super) physical_size: u64,
    pub(super) logical_size: u64,
    pub(super) reusable_free: u64,
    pub(super) pressure: u64,
}

#[derive(Debug)]
pub(super) struct ReopenCheckpoint {
    pub(super) index: usize,
    pub(super) reason: ReopenReason,
    pub(super) after_epoch: usize,
    pub(super) physical_size: u64,
    pub(super) persisted_free: u64,
    pub(super) recovered_free: u64,
}

#[derive(Debug)]
pub(super) struct FinalState {
    pub(super) physical_size: u64,
    pub(super) logical_size: u64,
    pub(super) reusable_free: u64,
    pub(super) reusable_free_regions: usize,
    pub(super) pressure: u64,
    pub(super) live_epochs: usize,
}

pub(super) const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;
pub(super) const HEADROOM_BYTES: u64 = MAX_FILE_BYTES / 8;
pub(super) const HIGH_WATER_BYTES: u64 = MAX_FILE_BYTES - HEADROOM_BYTES;
pub(super) const LOW_WATER_BYTES: u64 = 24 * 1024 * 1024;
const CHURN_EPOCHS_AFTER_FIRST_DELETE: usize = 64;
const INITIAL_REOPEN_INTERVAL: usize = 8;
