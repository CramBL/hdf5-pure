use alloc::collections::BTreeSet;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};
use std::path::Path;

use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::superblock::{self, LocatedSuperblock};
use rstest::rstest;
use test_util::disk_log;
use test_util::disk_log::DiskOp;
use test_util::disk_log::Synchronization;
use test_util::power_loss::PowerLossConfig;
use test_util::power_loss::PowerLossTrace;

use crate::ChunkIndex;
use crate::ContiguousStorage;
use crate::File;
use crate::FileAccessProperties;
use crate::FileBuilder;
use crate::FileCreateProperties;
use crate::FileLocking;
use crate::FreeSpaceManagerRole;
use crate::Layout;
use crate::LibVer;
use crate::RepackOptions;
use crate::SyncPolicy;
use crate::WriteMarkPolicy;
use crate::edit::{DEFERRED_FREE_SYNC_LIMIT, WriteEngine, object_header};
use crate::error::Error;
use crate::error::FormatError;
use crate::repack;
use crate::source::BytesSource;

#[rstest]
#[case::default_file_space(false)]
#[case::persisted_page(true)]
fn staged_commit_under_sync_policy_always_survives_power_loss(#[case] paged: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("commit_always.h5");
    build_commit_baseline(&path, paged);
    let base = std::fs::read(&path).unwrap();

    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
        )
        .unwrap();
        for round in 0..COMMIT_ROUNDS {
            let added = added_values(round);
            file.root()
                .create_dataset(&format!("added{round}"), |dataset| {
                    dataset.with_data::<i32>(&added);
                })
                .unwrap();
            file.root().delete(&format!("doomed{round}")).unwrap();
            file.root().delete("slot").unwrap();
            let slot = slot_values(round + 1);
            file.root()
                .create_dataset("slot", |dataset| {
                    dataset.with_data::<i32>(&slot);
                })
                .unwrap();
            file.root()
                .set_attr("generation", AttrValue::I32(round + 1))
                .unwrap();
            file.commit().unwrap();
        }
        file.close().unwrap();
    }
    let recording = disk_log::finish();
    assert!(!recording.operations.is_empty());

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert!(
        trace.epochs().len() >= 2,
        "expected multiple sync epochs under SyncPolicy::Always, got {}",
        trace.epochs().len()
    );
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(trace.final_image(), on_disk.as_slice());

    let final_file = File::from_bytes(on_disk).unwrap();
    assert_eq!(
        inspect_commit_file(&final_file, paged).unwrap(),
        COMMIT_ROUNDS
    );
    drop(final_file);

    let mut observed_generations = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_eof_within_image(state.bytes())?;
        let file = open_snapshot(state.bytes(), paged).map_err(|error| format!("{error:?}"))?;
        let generation = inspect_commit_file(&file, paged)?;
        observed_generations.insert(generation);
        Ok(())
    });

    report.assert_clean(if paged {
        "staged-commit-always-paged"
    } else {
        "staged-commit-always-default"
    });
    assert_eq!(
        observed_generations,
        (0..=COMMIT_ROUNDS).collect::<BTreeSet<_>>()
    );
}

#[rstest]
#[case::extensible_array(AppendIndex::Extensible, 4, 6, 5, false)]
#[case::extensible_array_filtered(AppendIndex::Extensible, 4, 6, 5, true)]
#[case::extensible_array_multi_sector_chunks(AppendIndex::Extensible, 256, 256, 512, false)]
#[case::fixed_array(AppendIndex::Fixed, 4, 6, 5, false)]
#[case::fixed_array_filtered(AppendIndex::Fixed, 4, 6, 5, true)]
fn immediate_append_under_sync_policy_always_survives_power_loss(
    #[case] index_kind: AppendIndex,
    #[case] chunk_len: u64,
    #[case] initial_len: i32,
    #[case] step_len: i32,
    #[case] filtered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append_always.h5");
    let (expected_index, max_extent) = match index_kind {
        AppendIndex::Extensible => (ChunkIndex::ExtensibleArray, MaxExtent::unlimited()),
        AppendIndex::Fixed => (
            ChunkIndex::FixedArray,
            MaxExtent::fixed(chunk_len * 8).unwrap(),
        ),
    };

    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("d")
        .with_data::<i32>(&(0..initial_len).collect::<Vec<_>>())
        .with_chunks(&[chunk_len])
        .with_maxshape(&[max_extent]);
    if filtered {
        dataset.with_shuffle().with_fletcher32();
    }
    builder.write(&path).unwrap();

    let opened = File::open(&path).unwrap();
    assert_eq!(
        opened.dataset("d").unwrap().chunk_index().unwrap(),
        Some(expected_index)
    );
    opened.close().unwrap();

    let after_first = initial_len + step_len;
    let after_second = after_first + step_len;
    let base = std::fs::read(&path).unwrap();
    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
        )
        .unwrap();
        let mut dataset = file.dataset("d").unwrap();
        dataset
            .append(&(initial_len..after_first).collect::<Vec<i32>>())
            .unwrap();
        dataset
            .append(&(after_first..after_second).collect::<Vec<i32>>())
            .unwrap();
        drop(dataset);
        file.close().unwrap();
    }
    let recording = disk_log::finish();
    assert!(!recording.operations.is_empty());

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert!(
        trace.epochs().len() >= 2,
        "expected multiple sync epochs under SyncPolicy::Always, got {}",
        trace.epochs().len()
    );
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(trace.final_image(), on_disk.as_slice());

    let final_values = File::from_bytes(on_disk)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<i32>()
        .unwrap();
    assert_eq!(final_values, (0..after_second).collect::<Vec<i32>>());

    let allowed_lengths = [
        initial_len as usize,
        after_first as usize,
        after_second as usize,
    ];
    let mut observed_lengths = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let values = file
            .dataset("d")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("{error:?}"))?;
        if !allowed_lengths.contains(&values.len()) {
            return Err(format!(
                "dataset length {} is not in {allowed_lengths:?}",
                values.len()
            ));
        }
        let expected: Vec<i32> = (0..values.len() as i32).collect();
        if values != expected {
            return Err(format!(
                "dataset values at length {} differ from expected sequence",
                values.len()
            ));
        }
        observed_lengths.insert(values.len());
        Ok(())
    });

    report.assert_clean("immediate-append-always");
    assert_eq!(
        observed_lengths,
        allowed_lengths.into_iter().collect::<BTreeSet<_>>()
    );
}

#[test]
fn on_close_deferred_frees_preserve_pre_session_state_under_power_loss() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_reuse.h5");
    let keep: Vec<i32> = (0..256).collect();
    let doomed: Vec<i32> = (10_000..12_048).collect();
    let ceiling: Vec<i32> = (90_000..90_016).collect();
    let replacement: Vec<i32> = (50_000..52_048).collect();

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder.create_dataset("keep").with_data::<i32>(&keep);
    builder.create_dataset("doomed").with_data::<i32>(&doomed);
    builder.create_dataset("ceiling").with_data::<i32>(&ceiling);
    builder.write(&path).unwrap();

    let base = std::fs::read(&path).unwrap();
    disk_log::start();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.root().delete("doomed").unwrap();
    file.commit().unwrap();
    file.root()
        .create_dataset("replacement", |dataset| {
            dataset.with_data::<i32>(&replacement);
        })
        .unwrap();
    file.commit().unwrap();
    let recording = disk_log::finish();
    file.close().unwrap();

    let base_header = base[..SUPERBLOCK_V2_SIZE].to_vec();
    let base_root_range = root_chunk_range(&base);
    let base_root = base[base_root_range.clone()].to_vec();
    let base_len = base.len();
    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    assert_eq!(trace.epochs()[0].barrier(), None);

    let mut checked_pre_session_states = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice())
            || state.bytes().get(base_root_range.clone()) != Some(base_root.as_slice())
        {
            return Ok(());
        }
        checked_pre_session_states += 1;
        if state.bytes().len() < base_len {
            return Err(format!(
                "pre-session file truncated from {base_len} to {}",
                state.bytes().len()
            ));
        }
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let observed_keep = file
            .dataset("keep")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("keep: {error:?}"))?;
        if observed_keep != keep {
            return Err("pre-session dataset `keep` was overwritten".to_string());
        }
        let observed_ceiling = file
            .dataset("ceiling")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("ceiling: {error:?}"))?;
        if observed_ceiling != ceiling {
            return Err("pre-session dataset `ceiling` was overwritten".to_string());
        }
        let observed_doomed = file
            .dataset("doomed")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("doomed: {error:?}"))?;
        if observed_doomed != doomed {
            return Err("pre-session dataset `doomed` was overwritten".to_string());
        }
        Ok(())
    });

    assert!(checked_pre_session_states > 0);
    report.assert_clean("on-close-deferred-frees");

    let final_file = File::open(&path).unwrap();
    assert_eq!(
        final_file.dataset("keep").unwrap().read::<i32>().unwrap(),
        keep
    );
    assert_eq!(
        final_file
            .dataset("ceiling")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        ceiling
    );
    assert_eq!(
        final_file
            .dataset("replacement")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        replacement
    );
    let missing = final_file.dataset("doomed").unwrap_err();
    let Error::Format(FormatError::PathNotFound(name)) = missing else {
        panic!("expected PathNotFound for `doomed`, got {missing:?}");
    };
    assert_eq!(name, "doomed");
}

#[test]
fn on_close_tail_truncation_waits_for_sync_under_power_loss() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_truncate.h5");
    let keep: Vec<i32> = (0..256).collect();
    let hole: Vec<i32> = (10_000..11_024).collect();
    let tail: Vec<i32> = (20_000..24_096).collect();

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder.create_dataset("keep").with_data::<i32>(&keep);
    builder.create_dataset("hole").with_data::<i32>(&hole);
    builder.create_dataset("tail").with_data::<i32>(&tail);
    builder.write(&path).unwrap();

    let base = std::fs::read(&path).unwrap();
    let base_header = base[..SUPERBLOCK_V2_SIZE].to_vec();
    let base_root_range = root_chunk_range(&base);
    let base_root = base[base_root_range.clone()].to_vec();
    let base_len = base.len();
    disk_log::start();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.root().delete("hole").unwrap();
    file.commit().unwrap();
    file.root().delete("tail").unwrap();
    file.commit().unwrap();
    let recording = disk_log::finish();
    file.close().unwrap();

    assert!(
        !recording
            .operations
            .iter()
            .any(|op| matches!(op, DiskOp::SetLen(length) if *length < base_len as u64)),
        "expected OnClose session to defer truncation below base_len {base_len} until sync, ops: {:?}",
        recording
            .operations
            .iter()
            .map(DiskOp::describe)
            .collect::<Vec<_>>()
    );

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    assert_eq!(trace.epochs()[0].barrier(), None);

    let mut checked_pre_session_states = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice())
            || state.bytes().get(base_root_range.clone()) != Some(base_root.as_slice())
        {
            return Ok(());
        }
        checked_pre_session_states += 1;
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let observed_keep = file
            .dataset("keep")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("keep: {error:?}"))?;
        if observed_keep != keep {
            return Err("pre-session dataset `keep` was corrupted".to_string());
        }
        let observed_hole = file
            .dataset("hole")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("hole: {error:?}"))?;
        if observed_hole != hole {
            return Err("pre-session dataset `hole` was corrupted".to_string());
        }
        let observed_tail = file
            .dataset("tail")
            .and_then(|dataset| dataset.read::<i32>())
            .map_err(|error| format!("tail: {error:?}"))?;
        if observed_tail != tail {
            return Err("pre-session dataset `tail` was corrupted".to_string());
        }
        Ok(())
    });

    assert!(checked_pre_session_states > 0);
    report.assert_clean("on-close-deferred-tail-truncation");

    let final_file = File::open(&path).unwrap();
    assert_eq!(
        final_file.dataset("keep").unwrap().read::<i32>().unwrap(),
        keep
    );
    for deleted in ["hole", "tail"] {
        let missing = final_file.dataset(deleted).unwrap_err();
        let Error::Format(FormatError::PathNotFound(name)) = missing else {
            panic!("expected PathNotFound for `{deleted}`, got {missing:?}");
        };
        assert_eq!(name, deleted);
    }
}

enum AppendIndex {
    Extensible,
    Fixed,
}

#[rstest]
#[case::fsm_aggr(false)]
#[case::page(true)]
fn on_close_persisted_freed_and_manager_blocks_survive_power_loss(#[case] paged: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_persisted.h5");
    let keep: Vec<i32> = (0..256).collect();
    let seed_hole: Vec<i32> = (1_000..1_512).collect();
    let doomed: Vec<i32> = (10_000..14_096).collect();
    let ceiling: Vec<i32> = (90_000..90_064).collect();
    let replacement: Vec<i32> = (50_000..54_096).collect();

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page().with_persistence(true)
    } else {
        FileSpaceSettings::fsm_aggr().with_persistence(true)
    });
    builder.create_dataset("keep").with_data::<i32>(&keep);
    builder
        .create_dataset("seed_hole")
        .with_data::<i32>(&seed_hole);
    builder.create_dataset("doomed").with_data::<i32>(&doomed);
    builder.create_dataset("ceiling").with_data::<i32>(&ceiling);
    builder.write(&path).unwrap();

    let setup = File::open_rw(&path).unwrap();
    setup.root().delete("seed_hole").unwrap();
    setup.commit().unwrap();
    setup.close().unwrap();

    let base = std::fs::read(&path).unwrap();
    let base_header = base[..SUPERBLOCK_V2_SIZE].to_vec();
    let base_root_range = root_chunk_range(&base);
    let base_root = base[base_root_range.clone()].to_vec();
    let base_len = base.len();
    assert!(
        File::from_bytes(base.clone())
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .is_some_and(|report| !report.is_empty())
    );

    disk_log::start();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    file.root().delete("doomed").unwrap();
    file.commit().unwrap();
    file.root()
        .create_dataset("replacement", |dataset| {
            dataset.with_data::<i32>(&replacement);
        })
        .unwrap();
    file.commit().unwrap();
    file.root()
        .set_attr("generation", AttrValue::I64(2))
        .unwrap();
    file.commit().unwrap();
    let recording = disk_log::finish();
    file.close().unwrap();

    assert!(
        !recording
            .operations
            .iter()
            .any(|op| matches!(op, DiskOp::SetLen(length) if *length < base_len as u64)),
        "OnClose persisted commits truncated below base_len {base_len} before sync"
    );

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    assert_eq!(trace.epochs()[0].barrier(), None);

    let mut checked = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice())
            || state.bytes().get(base_root_range.clone()) != Some(base_root.as_slice())
        {
            return Ok(());
        }
        checked += 1;
        if state.bytes().len() < base_len {
            return Err(format!(
                "pre-session file truncated from {base_len} to {}",
                state.bytes().len()
            ));
        }
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let managers = file
            .persisted_free_sections()
            .map_err(|error| format!("persisted_free_sections: {error:?}"))?
            .ok_or_else(|| "pre-session persisted free sections missing".to_string())?;
        if managers.is_empty() {
            return Err("pre-session persisted free sections became empty".to_string());
        }
        require_dataset_i32(&file, "keep", &keep)?;
        require_dataset_i32(&file, "doomed", &doomed)?;
        require_dataset_i32(&file, "ceiling", &ceiling)?;
        Ok(())
    });

    assert!(checked > 0);
    report.assert_clean(if paged {
        "on-close-persisted-page"
    } else {
        "on-close-persisted-fsm-aggr"
    });

    let final_file = File::open(&path).unwrap();
    assert!(final_file.persisted_free_sections().unwrap().is_some());
    assert_eq!(
        final_file.dataset("keep").unwrap().read::<i32>().unwrap(),
        keep
    );
    assert_eq!(
        final_file
            .dataset("ceiling")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        ceiling
    );
    assert_eq!(
        final_file
            .dataset("replacement")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        replacement
    );
    assert_path_absent(&final_file, "doomed");
}

#[rstest]
#[case::fsm_aggr(false)]
#[case::page(true)]
fn on_close_explicit_sync_drains_deferred_frees_for_reuse_under_power_loss(#[case] paged: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_sync_reuse.h5");
    let keep: Vec<i32> = (0..256).collect();
    let doomed: Vec<i32> = (10_000..14_096).collect();
    let ceiling: Vec<i32> = (90_000..90_064).collect();
    let replacement: Vec<i32> = (50_000..54_096).collect();

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page().with_persistence(true)
    } else {
        FileSpaceSettings::fsm_aggr().with_persistence(true)
    });
    builder.create_dataset("keep").with_data::<i32>(&keep);
    builder.create_dataset("doomed").with_data::<i32>(&doomed);
    builder.create_dataset("ceiling").with_data::<i32>(&ceiling);
    builder.write(&path).unwrap();

    let base = std::fs::read(&path).unwrap();
    let doomed_range = contiguous_range(&File::open(&path).unwrap(), "doomed");

    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        file.root().delete("doomed").unwrap();
        file.commit().unwrap();
        assert!(
            !reusable_covers(&file, &doomed_range),
            "freed extent must stay excluded from reuse before File::sync()"
        );
        file.sync().unwrap();
        assert!(
            reusable_covers(&file, &doomed_range),
            "File::sync() must drain deferred frees into reusable space"
        );
        file.root()
            .create_dataset("replacement", |dataset| {
                dataset.with_data::<i32>(&replacement);
            })
            .unwrap();
        file.commit().unwrap();
        let replacement_range = contiguous_range(&file, "replacement");
        assert!(
            replacement_range.start < doomed_range.end
                && doomed_range.start < replacement_range.end,
            "replacement {replacement_range:?} should reuse synced freed range {doomed_range:?}"
        );
        file.close().unwrap();
    }
    let recording = disk_log::finish();

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert!(
        trace.epochs().len() >= 2,
        "expected explicit File::sync() to start a new epoch, got {}",
        trace.epochs().len()
    );
    assert_eq!(trace.epochs()[0].barrier(), Some(Synchronization::All));

    let epoch0_base = trace.epoch_durable_base(0).unwrap();
    let epoch0_header = epoch0_base[..SUPERBLOCK_V2_SIZE].to_vec();
    let epoch0_root_range = root_chunk_range(&epoch0_base);
    let epoch0_root = epoch0_base[epoch0_root_range.clone()].to_vec();
    let epoch0_len = epoch0_base.len();
    let epoch1_base = trace.epoch_durable_base(1).unwrap();
    let epoch1_header = epoch1_base[..SUPERBLOCK_V2_SIZE].to_vec();
    let epoch1_root_range = root_chunk_range(&epoch1_base);
    let epoch1_root = epoch1_base[epoch1_root_range.clone()].to_vec();
    let epoch1_len = epoch1_base.len();

    let mut checked_epoch0 = 0usize;
    let mut checked_epoch1 = 0usize;
    let mut checked_teardown = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        match state.epoch().index() {
            0 => {
                if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(epoch0_header.as_slice())
                    || state.bytes().get(epoch0_root_range.clone()) != Some(epoch0_root.as_slice())
                {
                    return Ok(());
                }
                checked_epoch0 += 1;
                if state.bytes().len() < epoch0_len {
                    return Err(format!(
                        "epoch 0 truncated below durable length {epoch0_len}: {}",
                        state.bytes().len()
                    ));
                }
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("epoch 0 managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "doomed", &doomed)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
            }
            1 => {
                if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(epoch1_header.as_slice())
                    || state.bytes().get(epoch1_root_range.clone()) != Some(epoch1_root.as_slice())
                {
                    return Ok(());
                }
                checked_epoch1 += 1;
                if state.bytes().len() < epoch1_len {
                    return Err(format!(
                        "epoch 1 truncated below durable length {epoch1_len}: {}",
                        state.bytes().len()
                    ));
                }
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("epoch 1 managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
                require_dataset_absent(&file, "doomed")?;
            }
            _ => {
                checked_teardown += 1;
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("teardown managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
                require_dataset_i32(&file, "replacement", &replacement)?;
                require_dataset_absent(&file, "doomed")?;
            }
        }
        Ok(())
    });

    assert!(checked_epoch0 > 0);
    assert!(checked_epoch1 > 0);
    assert!(checked_teardown > 0);
    report.assert_clean(if paged {
        "on-close-sync-reuse-page"
    } else {
        "on-close-sync-reuse-fsm-aggr"
    });
}

#[test]
fn on_close_auto_sync_threshold_drains_deferred_frees_across_power_loss() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_auto_sync.h5");
    let keep: Vec<i32> = (0..256).collect();
    let giant_len = usize::try_from(DEFERRED_FREE_SYNC_LIMIT.get() / 4).unwrap();
    let mut giant = vec![0i32; giant_len];
    giant[0] = 0x1122_3344;
    giant[giant_len / 2] = 0x2233_4455;
    giant[giant_len - 1] = 0x3344_5566;
    let ceiling: Vec<i32> = (90_000..90_064).collect();
    let replacement: Vec<i32> = (50_000..54_096).collect();

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.create_dataset("keep").with_data::<i32>(&keep);
    builder.create_dataset("giant").with_data::<i32>(&giant);
    builder.create_dataset("ceiling").with_data::<i32>(&ceiling);
    builder.write(&path).unwrap();
    drop(giant);

    let base = std::fs::read(&path).unwrap();
    let giant_range = contiguous_range(&File::open(&path).unwrap(), "giant");

    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        file.root().delete("giant").unwrap();
        file.commit().unwrap();
        assert!(
            reusable_covers(&file, &giant_range),
            "crossing DEFERRED_FREE_SYNC_LIMIT must auto-sync and drain deferred frees"
        );
        file.root()
            .create_dataset("replacement", |dataset| {
                dataset.with_data::<i32>(&replacement);
            })
            .unwrap();
        file.commit().unwrap();
        let replacement_range = contiguous_range(&file, "replacement");
        assert!(
            replacement_range.start >= giant_range.start
                && replacement_range.end <= giant_range.end,
            "replacement {replacement_range:?} should reuse auto-synced freed range {giant_range:?}"
        );
        file.close().unwrap();
    }
    let recording = disk_log::finish();

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert!(
        trace.epochs().len() >= 2,
        "expected auto-sync threshold to split sync epochs, got {}",
        trace.epochs().len()
    );
    assert_eq!(trace.epochs()[0].barrier(), Some(Synchronization::All));

    let epoch0_base = trace.epoch_durable_base(0).unwrap();
    let epoch0_header = epoch0_base[..SUPERBLOCK_V2_SIZE].to_vec();
    let epoch0_root_range = root_chunk_range(&epoch0_base);
    let epoch0_root = epoch0_base[epoch0_root_range.clone()].to_vec();
    let epoch0_len = epoch0_base.len();
    let epoch1_base = trace.epoch_durable_base(1).unwrap();
    let epoch1_header = epoch1_base[..SUPERBLOCK_V2_SIZE].to_vec();
    let epoch1_root_range = root_chunk_range(&epoch1_base);
    let epoch1_root = epoch1_base[epoch1_root_range.clone()].to_vec();
    let epoch1_len = epoch1_base.len();

    let config = PowerLossConfig::default()
        .with_exhaustive_unit_limit(4)
        .with_sampled_subsets(8)
        .with_max_pairwise(8);
    let mut checked_epoch0 = 0usize;
    let mut checked_epoch1 = 0usize;
    let mut checked_teardown = 0usize;
    let report = trace.check_states(&config, |state| {
        match state.epoch().index() {
            0 => {
                if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(epoch0_header.as_slice())
                    || state.bytes().get(epoch0_root_range.clone()) != Some(epoch0_root.as_slice())
                {
                    return Ok(());
                }
                checked_epoch0 += 1;
                if state.bytes().len() < epoch0_len {
                    return Err(format!(
                        "epoch 0 truncated below {epoch0_len}: {}",
                        state.bytes().len()
                    ));
                }
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("epoch 0 managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
                let giant_ds = file
                    .dataset("giant")
                    .map_err(|error| format!("giant open: {error:?}"))?;
                let head = giant_ds
                    .read_raw_rows(0..1)
                    .map_err(|error| format!("giant head: {error:?}"))?;
                let mid = giant_ds
                    .read_raw_rows(giant_len as u64 / 2..giant_len as u64 / 2 + 1)
                    .map_err(|error| format!("giant mid: {error:?}"))?;
                let tail = giant_ds
                    .read_raw_rows(giant_len as u64 - 1..giant_len as u64)
                    .map_err(|error| format!("giant tail: {error:?}"))?;
                if head != 0x1122_3344i32.to_le_bytes()
                    || mid != 0x2233_4455i32.to_le_bytes()
                    || tail != 0x3344_5566i32.to_le_bytes()
                {
                    return Err("pre-session `giant` bytes were overwritten".to_string());
                }
            }
            1 => {
                if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(epoch1_header.as_slice())
                    || state.bytes().get(epoch1_root_range.clone()) != Some(epoch1_root.as_slice())
                {
                    return Ok(());
                }
                checked_epoch1 += 1;
                if state.bytes().len() < epoch1_len {
                    return Err(format!(
                        "epoch 1 truncated below {epoch1_len}: {}",
                        state.bytes().len()
                    ));
                }
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("epoch 1 managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
                require_dataset_absent(&file, "giant")?;
            }
            _ => {
                checked_teardown += 1;
                require_eof_within_image(state.bytes())?;
                let file = File::from_bytes(state.bytes().to_vec())
                    .map_err(|error| format!("{error:?}"))?;
                file.persisted_free_sections()
                    .map_err(|error| format!("teardown managers: {error:?}"))?;
                require_dataset_i32(&file, "keep", &keep)?;
                require_dataset_i32(&file, "ceiling", &ceiling)?;
                require_dataset_i32(&file, "replacement", &replacement)?;
                require_dataset_absent(&file, "giant")?;
            }
        }
        Ok(())
    });

    assert!(checked_epoch0 > 0);
    assert!(checked_epoch1 > 0);
    assert!(checked_teardown > 0);
    report.assert_clean("on-close-auto-sync-threshold");
}

#[rstest]
fn on_close_teardown_truncates_safely_across_power_loss(
    #[values(
        TeardownScenario::PersistedFsmAggrDeferred,
        TeardownScenario::PersistedPageDeferred,
        TeardownScenario::AggrEmptyDeferredGrownEof,
        TeardownScenario::FsmAggrEmptyDeferredGrownEof
    )]
    scenario: TeardownScenario,
    #[values(TeardownKind::Close, TeardownKind::Drop)] teardown: TeardownKind,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_teardown.h5");
    let keep: Vec<i32> = (0..256).collect();
    let tail_data: Vec<i32> = (20_000..36_384).collect();
    let added: Vec<i32> = (40_000..40_016).collect();

    let (persisted, settings) = match scenario {
        TeardownScenario::PersistedFsmAggrDeferred => (
            true,
            FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
        ),
        TeardownScenario::PersistedPageDeferred => (
            true,
            FileSpaceSettings::page().with_persistence(true).build(),
        ),
        TeardownScenario::AggrEmptyDeferredGrownEof => (false, FileSpaceSettings::aggr()),
        TeardownScenario::FsmAggrEmptyDeferredGrownEof => {
            (false, FileSpaceSettings::fsm_aggr().build())
        }
    };

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder.create_dataset("keep").with_data::<i32>(&keep);
    if persisted {
        builder
            .create_dataset("seed_hole")
            .with_data::<i32>(&(1_000..2_024).collect::<Vec<_>>());
        builder.create_dataset("tail").with_data::<i32>(&tail_data);
    }
    builder.write(&path).unwrap();

    if persisted {
        let setup = File::open_rw(&path).unwrap();
        setup.root().delete("seed_hole").unwrap();
        setup.commit().unwrap();
        setup.close().unwrap();
    }

    let base = std::fs::read(&path).unwrap();
    let base_header = base[..SUPERBLOCK_V2_SIZE].to_vec();
    let base_root_range = root_chunk_range(&base);
    let base_root = base[base_root_range.clone()].to_vec();
    let base_len = base.len();
    let peak_len;

    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        if persisted {
            file.root().delete("tail").unwrap();
            file.commit().unwrap();
            peak_len = std::fs::metadata(&path).unwrap().len() as usize;
            assert!(
                peak_len >= base_len,
                "deferred tail deletion must not truncate before teardown sync"
            );
        } else {
            file.root()
                .create_dataset("added", |dataset| {
                    dataset.with_data::<i32>(&added);
                })
                .unwrap();
            file.commit().unwrap();
            peak_len = std::fs::metadata(&path).unwrap().len() as usize;
            assert!(
                peak_len > base_len,
                "aggregate commit should grow EOF before teardown truncation"
            );
        }
        match teardown {
            TeardownKind::Close => file.close().unwrap(),
            TeardownKind::Drop => drop(file),
        }
    }
    let recording = disk_log::finish();

    let final_len = std::fs::metadata(&path).unwrap().len() as usize;
    assert!(
        final_len < peak_len,
        "teardown should shrink file below peak {peak_len}, got {final_len}"
    );
    if persisted {
        assert!(
            final_len < base_len,
            "persisted teardown should shrink file below base_len {base_len}, got {final_len}"
        );
    }
    assert!(
        recording
            .operations
            .iter()
            .any(|op| matches!(op, DiskOp::SetLen(length) if *length < peak_len as u64)),
        "expected teardown to issue SetLen below peak {peak_len}"
    );

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert!(
        trace.epochs().len() >= 2,
        "expected teardown to synchronize before truncating, got {} epochs",
        trace.epochs().len()
    );
    assert_eq!(trace.epochs()[0].barrier(), Some(Synchronization::All));
    assert_eq!(
        trace.final_image(),
        std::fs::read(&path).unwrap().as_slice()
    );

    let mut checked_epoch0 = 0usize;
    let mut checked_teardown = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if state.epoch().index() == 0 {
            if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice())
                || state.bytes().get(base_root_range.clone()) != Some(base_root.as_slice())
            {
                return Ok(());
            }
            checked_epoch0 += 1;
            if state.bytes().len() < base_len {
                return Err(format!(
                    "epoch 0 truncated below base_len {base_len}: {}",
                    state.bytes().len()
                ));
            }
            require_eof_within_image(state.bytes())?;
            let file =
                File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
            require_dataset_i32(&file, "keep", &keep)?;
            if persisted {
                require_dataset_i32(&file, "tail", &tail_data)?;
                file.persisted_free_sections()
                    .map_err(|error| format!("epoch 0 managers: {error:?}"))?;
            }
            return Ok(());
        }
        checked_teardown += 1;
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        require_dataset_i32(&file, "keep", &keep)?;
        if persisted {
            require_dataset_absent(&file, "tail")?;
            file.persisted_free_sections()
                .map_err(|error| format!("teardown managers: {error:?}"))?;
        } else {
            require_dataset_i32(&file, "added", &added)?;
        }
        Ok(())
    });

    assert!(checked_epoch0 > 0);
    assert!(checked_teardown > 0);
    report.assert_clean("on-close-teardown-truncation");
}

#[derive(Clone, Copy)]
enum TeardownKind {
    Close,
    Drop,
}

#[derive(Clone, Copy)]
enum TeardownScenario {
    AggrEmptyDeferredGrownEof,
    FsmAggrEmptyDeferredGrownEof,
    PersistedFsmAggrDeferred,
    PersistedPageDeferred,
}

#[rstest]
#[case::fsm_aggr(false)]
#[case::page(true)]
fn on_close_empty_commit_issues_no_sync_with_pending_deferred_frees(#[case] paged: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("on_close_empty_commit.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page().with_persistence(true)
    } else {
        FileSpaceSettings::fsm_aggr().with_persistence(true)
    });
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0, 1])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder
        .create_dataset("doomed")
        .with_data::<i32>(&(0..512).collect::<Vec<_>>());
    builder.write(&path).unwrap();

    let syncs = Arc::new(AtomicU64::new(0));
    let engine =
        WriteEngine::open_sync_counting(&path, SyncPolicy::OnClose, Arc::clone(&syncs)).unwrap();
    let file = File::from_test_edit_session(
        engine,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();

    file.root().delete("doomed").unwrap();
    file.commit().unwrap();
    assert_eq!(syncs.load(Ordering::Relaxed), 0);

    disk_log::start();
    file.commit().unwrap();
    let empty_after_delete = disk_log::finish();
    assert_eq!(syncs.load(Ordering::Relaxed), 0);
    assert!(empty_after_delete.operations.is_empty());

    file.dataset("d").unwrap().append(&[2]).unwrap();
    assert_eq!(syncs.load(Ordering::Relaxed), 0);

    disk_log::start();
    file.commit().unwrap();
    let empty_after_retire = disk_log::finish();
    assert_eq!(syncs.load(Ordering::Relaxed), 0);
    assert!(empty_after_retire.operations.is_empty());

    file.close().unwrap();
    assert!(syncs.load(Ordering::Relaxed) > 0);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        [0, 1, 2]
    );
    assert_path_absent(&reopened, "doomed");
    assert!(reopened.persisted_free_sections().unwrap().is_some());
}

#[rstest]
#[case::persisted_page(FileSpaceSettings::page().with_persistence(true).build())]
#[case::none(FileSpaceSettings::none())]
fn always_policy_close_incurs_no_extra_sync(#[case] settings: FileSpaceSettings) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("always_close_syncs.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings);
    builder
        .create_dataset("keep")
        .with_data::<i32>(&(0..128).collect::<Vec<_>>());
    builder
        .create_dataset("doomed")
        .with_data::<i32>(&(100..612).collect::<Vec<_>>());
    builder.write(&path).unwrap();

    let syncs = Arc::new(AtomicU64::new(0));
    let engine =
        WriteEngine::open_sync_counting(&path, SyncPolicy::Always, Arc::clone(&syncs)).unwrap();
    let file = File::from_test_edit_session(
        engine,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
    )
    .unwrap();

    file.root().delete("doomed").unwrap();
    file.commit().unwrap();
    let before_close = syncs.load(Ordering::Relaxed);
    assert!(before_close > 0);

    file.close().unwrap();
    let close_syncs = syncs.load(Ordering::Relaxed) - before_close;
    let expected_close_syncs = if settings.persist() { 3 } else { 1 };
    assert_eq!(
        close_syncs, expected_close_syncs,
        "SyncPolicy::Always close() must run only deferred persistence (if any) and its single closing force_sync()"
    );
}

fn root_chunk_range(image: &[u8]) -> core::ops::Range<usize> {
    let file = File::from_bytes(image.to_vec()).unwrap();
    let root_start = usize::try_from(
        file.superblock().base_address().get() + file.superblock().root_group_address().get(),
    )
    .unwrap();
    let (_, len) =
        hdf5_pure_format::__private::ObjectHeaderRootChunk::parse_prefix(&image[root_start..])
            .unwrap();
    root_start..root_start + len
}

fn contiguous_range(file: &File, path: &str) -> core::ops::Range<u64> {
    let layout = file.dataset(path).unwrap().layout().unwrap();
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(start),
        size,
    } = layout
    else {
        panic!("expected contiguous allocated dataset at `{path}`, got {layout:?}");
    };
    start.get()..start.get() + size
}

fn reusable_covers(file: &File, target: &core::ops::Range<u64>) -> bool {
    file.reusable_free_sections()
        .unwrap()
        .sections()
        .iter()
        .any(|section| {
            section.address().get() <= target.start && target.end <= section.end_address().get()
        })
}

fn require_dataset_i32(file: &File, path: &str, expected: &[i32]) -> Result<(), String> {
    let observed = file
        .dataset(path)
        .and_then(|dataset| dataset.read::<i32>())
        .map_err(|error| format!("{path}: {error:?}"))?;
    if observed != expected {
        return Err(format!("dataset `{path}` values differ from expected"));
    }
    Ok(())
}

fn require_dataset_absent(file: &File, path: &str) -> Result<(), String> {
    match file.dataset(path) {
        Ok(_) => Err(format!("deleted dataset `{path}` is still present")),
        Err(Error::Format(FormatError::PathNotFound(missing))) if missing == path => Ok(()),
        Err(error) => Err(format!("{path}: {error:?}")),
    }
}

fn assert_path_absent(file: &File, path: &str) {
    let missing = file.dataset(path).unwrap_err();
    let Error::Format(FormatError::PathNotFound(name)) = missing else {
        panic!("expected PathNotFound for `{path}`, got {missing:?}");
    };
    assert_eq!(name, path);
}

fn build_commit_baseline(path: &Path, paged: bool) {
    let mut builder = FileBuilder::new();
    if paged {
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    }
    builder
        .create_dataset("keep")
        .with_data::<i32>(&(0..512).collect::<Vec<_>>());
    for round in 0..COMMIT_ROUNDS {
        builder
            .create_dataset(&format!("doomed{round}"))
            .with_data::<i32>(&doomed_values(round));
    }
    builder
        .create_dataset("slot")
        .with_data::<i32>(&slot_values(0));
    builder.set_attr("generation", AttrValue::I32(0));
    builder.write(path).unwrap();
}

fn open_snapshot(bytes: &[u8], paged: bool) -> Result<File, Error> {
    if paged {
        File::from_bytes_with_options(
            bytes.to_vec(),
            FileAccessProperties::new().with_write_mark_policy(WriteMarkPolicy::AllowSnapshot),
        )
    } else {
        File::from_bytes(bytes.to_vec())
    }
}

fn inspect_commit_file(file: &File, paged: bool) -> Result<i32, String> {
    let keep = file
        .dataset("keep")
        .and_then(|dataset| dataset.read::<i32>())
        .map_err(|error| format!("keep: {error:?}"))?;
    let expected_keep: Vec<i32> = (0..512).collect();
    if keep != expected_keep {
        return Err("dataset `keep` values changed".to_string());
    }

    let mut committed = Vec::with_capacity(COMMIT_ROUNDS as usize);
    for round in 0..COMMIT_ROUNDS {
        let added = read_optional_i32(file, &format!("added{round}"))
            .map_err(|error| format!("added{round}: {error:?}"))?;
        let doomed = read_optional_i32(file, &format!("doomed{round}"))
            .map_err(|error| format!("doomed{round}: {error:?}"))?;
        if let Some(values) = &added
            && *values != added_values(round)
        {
            return Err(format!("`added{round}` values differ from expected"));
        }
        if let Some(values) = &doomed
            && *values != doomed_values(round)
        {
            return Err(format!("`doomed{round}` values differ from expected"));
        }
        if added.is_some() != doomed.is_none() {
            return Err(format!("round {round} is half-committed"));
        }
        committed.push(added.is_some());
    }

    if let Some(round) = (1..COMMIT_ROUNDS as usize).find(|&r| committed[r] && !committed[r - 1]) {
        return Err(format!(
            "round {round} committed without round {}",
            round - 1
        ));
    }

    let generation = committed.iter().filter(|&&done| done).count() as i32;
    let slot = file
        .dataset("slot")
        .and_then(|dataset| dataset.read::<i32>())
        .map_err(|error| format!("slot: {error:?}"))?;
    if slot != slot_values(generation) {
        return Err(format!("`slot` does not match generation {generation}"));
    }

    let attr = file
        .root()
        .attr("generation")
        .map_err(|error| format!("generation attr: {error:?}"))?
        .ok_or_else(|| "root `generation` attribute is missing".to_string())?;
    let attr_value = attr
        .value()
        .map_err(|error| format!("generation value: {error:?}"))?;
    if attr_value != AttrValue::I32(generation) {
        return Err(format!(
            "root `generation` attribute is {attr_value:?}, expected I32({generation})"
        ));
    }

    if paged {
        file.persisted_free_sections()
            .map_err(|error| format!("persisted free sections: {error:?}"))?;
    }

    Ok(generation)
}

fn require_eof_within_image(bytes: &[u8]) -> Result<(), String> {
    let Ok(LocatedSuperblock { superblock, .. }) = superblock::read(bytes) else {
        return Ok(());
    };
    let eof = superblock.eof_address().get();
    if eof > bytes.len() as u64 {
        return Err(format!(
            "superblock EOF {eof} exceeds file length {}",
            bytes.len()
        ));
    }
    Ok(())
}

fn read_optional_i32(file: &File, path: &str) -> Result<Option<Vec<i32>>, Error> {
    match file.dataset(path) {
        Ok(dataset) => dataset.read::<i32>().map(Some),
        Err(Error::Format(FormatError::PathNotFound(missing))) if missing == path => Ok(None),
        Err(error) => Err(error),
    }
}

fn added_values(round: i32) -> Vec<i32> {
    (0..512 + round * 13)
        .map(|value| value * 7 + round)
        .collect()
}

fn doomed_values(round: i32) -> Vec<i32> {
    (0..512 + round * 11)
        .map(|value| value * 3 + round)
        .collect()
}

fn slot_values(generation: i32) -> Vec<i32> {
    (0..256 + generation * 29)
        .map(|value| value * 11 + generation)
        .collect()
}

const COMMIT_ROUNDS: i32 = 2;

// Version 2 superblock with 8-byte offsets ("Format Signature and Superblock", version 4.0).
const SUPERBLOCK_V2_SIZE: usize = 48;

#[derive(Clone, Copy, Debug)]
enum ExtensibleDatasetOrigin {
    FileBuilder,
    Repack,
    CommitCreate,
    CommitCopy,
    CommitAttributeSplit,
}

#[derive(Clone, Copy, Debug)]
enum ExtensibleIndexKind {
    ExtensibleArray,
    FixedArray,
    SingleChunk,
}

fn inspect_extensible_dataset_dataspace_tail(
    path: &Path,
    dataset_path: &str,
) -> (usize, Vec<MessageType>, u64, u64, u64) {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let widths = file.widths();
    let address_map = AddressMap::from_effective_base(file.superblock().base_address());
    let source = BytesSource::new(&bytes);
    let phys = PhysicalAddress::new(
        file.dataset(dataset_path)
            .unwrap()
            .header_address()
            .unwrap(),
    );
    let chunks = object_header::read_oh_chunks(&source, phys, address_map, widths).unwrap();
    let mut found = None;
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let (region, mut position) = chunk.message_region();
        let mut types = Vec::new();
        let mut dim_phys = None;
        while let Some(record) = chunk.next_record(position).unwrap() {
            let range = record.range();
            position = range.end;
            let msg_type = record.msg_type();
            if msg_type == MessageType::DATASPACE {
                let parsed =
                    DataspaceRecord::decode(record.body_with_origin(), widths.lengths).unwrap();
                let dim_offset = parsed.dimension_fields().start as u64;
                let body_start_in_chunk = chunk.span.length() - 4 - region.len() as u64
                    + record.body_range().start as u64;
                dim_phys = Some(chunk.span.start().get() + body_start_in_chunk + dim_offset);
            }
            types.push(msg_type);
        }
        if let Some(dim_start) = dim_phys {
            found = Some((
                chunk_idx,
                types,
                dim_start,
                chunk.span.end().get(),
                chunk.span.length(),
            ));
            break;
        }
    }
    file.close().unwrap();
    found.expect("dataset header must contain DATASPACE")
}

fn build_extensible_samples_dataset(
    path: &Path,
    origin: ExtensibleDatasetOrigin,
    settings: FileSpaceSettings,
    userblock: u64,
    index_kind: ExtensibleIndexKind,
    extra_attr_len: usize,
) {
    let (chunk_len, maxshape) = match index_kind {
        ExtensibleIndexKind::ExtensibleArray => (4, MaxExtent::unlimited()),
        ExtensibleIndexKind::FixedArray => (4, MaxExtent::fixed(64).unwrap()),
        ExtensibleIndexKind::SingleChunk => (16, MaxExtent::fixed(16).unwrap()),
    };
    let initial: Vec<i32> = (0..4).collect();
    let attr_payload = "a".repeat(extra_attr_len);
    let dir = path.parent().unwrap();

    match origin {
        ExtensibleDatasetOrigin::FileBuilder => {
            let mut builder = FileBuilder::new();
            if userblock != 0 {
                let props = FileCreateProperties::new()
                    .with_userblock(UserblockSize::try_from(userblock).unwrap());
                builder.with_create_properties(props);
            }
            builder
                .with_libver_bounds(LibVer::V110, LibVer::V114)
                .with_file_space_settings(settings);
            let ds = builder.create_dataset("samples");
            ds.with_data::<i32>(&initial)
                .with_chunks(&[chunk_len])
                .with_maxshape(&[maxshape]);
            for idx in 0..6 {
                ds.set_attr(
                    &format!("attr_{idx}"),
                    AttrValue::String(format!("val_{idx}_{attr_payload}")),
                );
            }
            builder.write(path).unwrap();
        }
        ExtensibleDatasetOrigin::Repack => {
            let source = dir.join("repack_source.h5");
            build_extensible_samples_dataset(
                &source,
                ExtensibleDatasetOrigin::FileBuilder,
                FileSpaceSettings::none(),
                0,
                index_kind,
                extra_attr_len,
            );
            repack::repack(
                &source,
                path,
                &RepackOptions::new().with_file_space_settings(settings),
            )
            .unwrap();
        }
        ExtensibleDatasetOrigin::CommitCreate => {
            let mut builder = FileBuilder::new();
            if userblock != 0 {
                let props = FileCreateProperties::new()
                    .with_userblock(UserblockSize::try_from(userblock).unwrap());
                builder.with_create_properties(props);
            }
            builder
                .with_libver_bounds(LibVer::V110, LibVer::V114)
                .with_file_space_settings(settings);
            builder.create_dataset("seed").with_data::<i32>(&[1, 2]);
            builder.write(path).unwrap();

            let file = File::open_rw(path).unwrap();
            file.root()
                .create_dataset("samples", |ds| {
                    ds.with_data::<i32>(&initial)
                        .with_chunks(&[chunk_len])
                        .with_maxshape(&[maxshape]);
                    for idx in 0..6 {
                        ds.set_attr(
                            &format!("attr_{idx}"),
                            AttrValue::String(format!("val_{idx}_{attr_payload}")),
                        );
                    }
                })
                .unwrap();
            file.commit().unwrap();
            file.close().unwrap();
        }
        ExtensibleDatasetOrigin::CommitCopy => {
            build_extensible_samples_dataset(
                path,
                ExtensibleDatasetOrigin::FileBuilder,
                settings,
                userblock,
                index_kind,
                extra_attr_len,
            );
            let file = File::open_rw(path).unwrap();
            file.copy("samples", "samples_copy").unwrap();
            file.commit().unwrap();
            file.root().delete("samples").unwrap();
            file.commit().unwrap();
            file.copy("samples_copy", "samples").unwrap();
            file.commit().unwrap();
            file.close().unwrap();
        }
        ExtensibleDatasetOrigin::CommitAttributeSplit => {
            build_extensible_samples_dataset(
                path,
                ExtensibleDatasetOrigin::FileBuilder,
                settings,
                userblock,
                index_kind,
                extra_attr_len,
            );
            let file = File::open_rw(path).unwrap();
            file.dataset("samples")
                .unwrap()
                .set_attr("overflow", AttrValue::String("z".repeat(320)))
                .unwrap();
            file.commit().unwrap();
            file.close().unwrap();
        }
    }
}

#[rstest]
#[case::issue_1538_reproducer_builder_unlimited(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::none(),
    ExtensibleIndexKind::ExtensibleArray,
    12
)]
#[case::issue_1538_builder_oversized_unlimited(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::none(),
    ExtensibleIndexKind::ExtensibleArray,
    110
)]
#[case::issue_1538_builder_oversized_fixed_array(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::FixedArray,
    145
)]
#[case::issue_1538_builder_oversized_single_chunk(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::SingleChunk,
    145
)]
#[case::issue_1538_builder_page_512_oversized(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    ExtensibleIndexKind::ExtensibleArray,
    145
)]
#[case::issue_1538_builder_page_600_oversized(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(600).unwrap())
        .build(),
    ExtensibleIndexKind::ExtensibleArray,
    110
)]
#[case::issue_1538_builder_page_4096_oversized(
    ExtensibleDatasetOrigin::FileBuilder,
    FileSpaceSettings::page().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::ExtensibleArray,
    650
)]
#[case::issue_1538_repack_oversized(
    ExtensibleDatasetOrigin::Repack,
    FileSpaceSettings::page().with_persistence(true).build(),
    ExtensibleIndexKind::ExtensibleArray,
    145
)]
#[case::issue_1538_commit_create_compact(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::ExtensibleArray,
    12
)]
#[case::issue_1538_commit_create_oversized_page_512(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    ExtensibleIndexKind::FixedArray,
    145
)]
#[case::issue_1538_commit_create_oversized_single_chunk(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::none(),
    ExtensibleIndexKind::SingleChunk,
    145
)]
#[case::issue_1538_commit_create_oversized_aggr(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::aggr(),
    ExtensibleIndexKind::ExtensibleArray,
    110
)]
#[case::issue_1538_commit_copy_oversized(
    ExtensibleDatasetOrigin::CommitCopy,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::ExtensibleArray,
    145
)]
#[case::issue_1538_commit_split_compact(
    ExtensibleDatasetOrigin::CommitAttributeSplit,
    FileSpaceSettings::none(),
    ExtensibleIndexKind::ExtensibleArray,
    12
)]
#[case::issue_1538_commit_split_oversized(
    ExtensibleDatasetOrigin::CommitAttributeSplit,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    ExtensibleIndexKind::FixedArray,
    145
)]
fn extensible_dataset_with_inline_attributes_survives_torn_sector_append_power_loss(
    #[case] origin: ExtensibleDatasetOrigin,
    #[case] settings: FileSpaceSettings,
    #[case] index_kind: ExtensibleIndexKind,
    #[case] extra_attr_len: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("samples.h5");
    build_extensible_samples_dataset(&path, origin, settings, 0, index_kind, extra_attr_len);

    let (chunk_idx, types, dim_start, chunk_end, chunk_len) =
        inspect_extensible_dataset_dataspace_tail(&path, "samples");
    let header_chunk_start = chunk_end - chunk_len;
    if !matches!(origin, ExtensibleDatasetOrigin::CommitAttributeSplit) {
        assert_eq!(chunk_idx, 0);
        assert_eq!(
            types.last().copied(),
            Some(MessageType::DATASPACE),
            "expected DATASPACE last in chunk 0 for {origin:?}, got {types:?}"
        );
        if extra_attr_len >= 110 {
            assert!(
                chunk_len > PHYSICAL_SECTOR_SIZE,
                "expected >512 B chunk 0 for extra_attr_len={extra_attr_len}, got {chunk_len}"
            );
        }
    }
    assert_eq!(
        dim_start / PHYSICAL_SECTOR_SIZE,
        (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
        "publish range [{dim_start}..{chunk_end}) straddles a 512-byte sector for {origin:?}"
    );

    if settings.persist() {
        assert_storage_accounted(&path, settings);
    }

    let base = std::fs::read(&path).unwrap();
    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
        )
        .unwrap();
        let mut dataset = file.dataset("samples").unwrap();
        dataset.append(&[4i32, 5, 6, 7]).unwrap();
        dataset.append(&[8i32, 9, 10, 11]).unwrap();
        drop(dataset);
        file.close().unwrap();
    }
    let recording = disk_log::finish();
    assert!(!recording.operations.is_empty());

    let mut dimension_publish_writes = 0usize;
    let mut header_publish_writes = 0usize;
    for op in &recording.operations {
        if let DiskOp::Write { offset, bytes } = op {
            let write_end = *offset + bytes.len() as u64;
            if *offset < chunk_end && write_end > header_chunk_start {
                assert_eq!(write_end, chunk_end);
                assert_eq!(
                    *offset / PHYSICAL_SECTOR_SIZE,
                    (write_end - 1) / PHYSICAL_SECTOR_SIZE,
                    "header publish write [{offset}..{write_end}) straddles a 512-byte sector"
                );
                if *offset == dim_start {
                    dimension_publish_writes += 1;
                }
                header_publish_writes += 1;
            }
        }
    }
    assert_eq!(dimension_publish_writes, 2);
    let expected_header_writes = match index_kind {
        ExtensibleIndexKind::SingleChunk => 4,
        ExtensibleIndexKind::ExtensibleArray | ExtensibleIndexKind::FixedArray => 2,
    };
    assert_eq!(header_publish_writes, expected_header_writes);

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(trace.final_image(), on_disk.as_slice());

    let allowed: [Vec<i32>; 3] = [(0..4).collect(), (0..8).collect(), (0..12).collect()];
    let mut observed_lengths = BTreeSet::new();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_eof_within_image(state.bytes())?;
        let mut non_header_write_tore = false;
        for torn in state.torn_operations() {
            if let DiskOp::Write { offset, bytes } = &recording.operations[torn.operation_index] {
                let write_end = *offset + bytes.len() as u64;
                if *offset < chunk_end && write_end > header_chunk_start {
                    return Err(format!(
                        "object header DATASPACE publish write tore: {torn:?}"
                    ));
                }
                non_header_write_tore = true;
            }
        }
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let dataset = file
            .dataset("samples")
            .map_err(|error| format!("object header unreadable after power loss: {error:?}"))?;
        let shape = dataset
            .shape()
            .map_err(|error| format!("dataspace unreadable after power loss: {error:?}"))?;
        if shape != [4] && shape != [8] && shape != [12] {
            return Err(format!("unexpected post-tear dataset shape: {shape:?}"));
        }
        if !non_header_write_tore {
            let values = dataset
                .read::<i32>()
                .map_err(|error| format!("{error:?}"))?;
            if !allowed.contains(&values) {
                return Err(format!("unexpected post-tear dataset values: {values:?}"));
            }
            observed_lengths.insert(values.len());
        }
        Ok(())
    });
    report.assert_clean(&format!("append-single-sector-{origin:?}"));
    assert!(observed_lengths.contains(&4));
    assert!(observed_lengths.contains(&8));
    assert!(observed_lengths.contains(&12));
}

#[rstest]
#[case::commit_create_none_ub512(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::none(),
    512,
    145
)]
#[case::commit_create_fsm_ub4096(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    4_096,
    145
)]
#[case::commit_create_page_4096_nonpersistent_ub4096(
    ExtensibleDatasetOrigin::CommitCreate,
    FileSpaceSettings::page().with_persistence(false).build(),
    4_096,
    650
)]
#[case::commit_copy_page_512_ub512(
    ExtensibleDatasetOrigin::CommitCopy,
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build(),
    512,
    145
)]
#[case::commit_split_fsm_ub4096(
    ExtensibleDatasetOrigin::CommitAttributeSplit,
    FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build(),
    4_096,
    145
)]
fn commit_paths_keep_extensible_dataspace_tail_single_sector_with_userblocks(
    #[case] origin: ExtensibleDatasetOrigin,
    #[case] settings: FileSpaceSettings,
    #[case] userblock: u64,
    #[case] extra_attr_len: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("samples_ub.h5");
    build_extensible_samples_dataset(
        &path,
        origin,
        settings,
        userblock,
        ExtensibleIndexKind::ExtensibleArray,
        extra_attr_len,
    );

    let (chunk_idx, types, dim_start, chunk_end, _) =
        inspect_extensible_dataset_dataspace_tail(&path, "samples");
    if !matches!(origin, ExtensibleDatasetOrigin::CommitAttributeSplit) {
        assert_eq!(chunk_idx, 0);
        assert_eq!(types.last().copied(), Some(MessageType::DATASPACE));
    }
    assert_eq!(
        dim_start / PHYSICAL_SECTOR_SIZE,
        (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
        "publish range [{dim_start}..{chunk_end}) straddles a 512-byte sector"
    );
}

#[rstest]
#[case::none(FileSpaceSettings::none())]
#[case::fsm_aggr(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(1).build())]
#[case::page_512(
    FileSpaceSettings::page()
        .with_persistence(true)
        .with_page_size(FileSpacePageSize::try_from(512).unwrap())
        .build()
)]
#[case::page_4096(FileSpaceSettings::page().with_persistence(true).with_threshold(1).build())]
fn nil_padded_oversized_extensible_dataset_survives_torn_sector_append_power_loss(
    #[case] settings: FileSpaceSettings,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("nil_padded_samples.h5");

    let mut builder = FileBuilder::new();
    builder
        .with_libver_bounds(LibVer::V110, LibVer::V114)
        .with_file_space_settings(settings);
    for variant in 0..32usize {
        let ds = builder.create_dataset(&format!("samples_{variant}"));
        ds.with_data::<i32>(&[0, 1, 2, 3])
            .with_chunks(&[4])
            .with_maxshape(&[MaxExtent::unlimited()]);
        let pad_len = 860 + variant * 16;
        ds.set_attr("pad", AttrValue::String("p".repeat(pad_len)));
    }
    builder.write(&path).unwrap();

    let mut nil_padded_target = None;
    for variant in 0..32usize {
        let name = format!("samples_{variant}");
        let (chunk_idx, types, dim_start, chunk_end, chunk_len) =
            inspect_extensible_dataset_dataspace_tail(&path, &name);
        assert_eq!(chunk_idx, 0);
        assert!(chunk_len > PHYSICAL_SECTOR_SIZE);
        assert_eq!(types.last().copied(), Some(MessageType::DATASPACE));
        assert_eq!(
            dim_start / PHYSICAL_SECTOR_SIZE,
            (chunk_end - 1) / PHYSICAL_SECTOR_SIZE,
            "{name} publish range [{dim_start}..{chunk_end}) straddles a 512-byte sector"
        );
        if types.len() >= 3
            && types[types.len() - 3] == MessageType::NIL
            && types[types.len() - 2] == MessageType::DATA_LAYOUT
        {
            nil_padded_target = Some((name, chunk_end - chunk_len, dim_start, chunk_end));
        }
    }
    let (target, header_chunk_start, dim_start, chunk_end) =
        nil_padded_target.expect("at least one variant must emit NIL padding before DATASPACE");

    let base = std::fs::read(&path).unwrap();
    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::Always),
        )
        .unwrap();
        let mut dataset = file.dataset(&target).unwrap();
        dataset.append(&[4i32, 5, 6, 7]).unwrap();
        drop(dataset);
        file.close().unwrap();
    }
    let recording = disk_log::finish();
    let mut header_publish_writes = 0usize;
    for op in &recording.operations {
        if let DiskOp::Write { offset, bytes } = op {
            let write_end = *offset + bytes.len() as u64;
            if *offset < chunk_end && write_end > header_chunk_start {
                assert_eq!(*offset, dim_start);
                assert_eq!(write_end, chunk_end);
                assert_eq!(
                    *offset / PHYSICAL_SECTOR_SIZE,
                    (write_end - 1) / PHYSICAL_SECTOR_SIZE
                );
                header_publish_writes += 1;
            }
        }
    }
    assert_eq!(header_publish_writes, 1);

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_eof_within_image(state.bytes())?;
        let mut non_header_write_tore = false;
        for torn in state.torn_operations() {
            if let DiskOp::Write { offset, bytes } = &recording.operations[torn.operation_index] {
                let write_end = *offset + bytes.len() as u64;
                if *offset < chunk_end && write_end > header_chunk_start {
                    return Err(format!("NIL-padded header publish write tore: {torn:?}"));
                }
                non_header_write_tore = true;
            }
        }
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let dataset = file
            .dataset(&target)
            .map_err(|error| format!("object header unreadable after power loss: {error:?}"))?;
        let shape = dataset
            .shape()
            .map_err(|error| format!("dataspace unreadable after power loss: {error:?}"))?;
        if shape != [4] && shape != [8] {
            return Err(format!("unexpected post-tear dataset shape: {shape:?}"));
        }
        if !non_header_write_tore {
            let values = dataset
                .read::<i32>()
                .map_err(|error| format!("{error:?}"))?;
            if values != vec![0, 1, 2, 3] && values != vec![0, 1, 2, 3, 4, 5, 6, 7] {
                return Err(format!("unexpected post-tear dataset values: {values:?}"));
            }
        }
        Ok(())
    });
    report.assert_clean("append-nil-padded-single-sector");
}

#[test]
fn repeated_small_staged_appends_and_close_truncation_survive_power_loss() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("deferred_tail_power_loss.h5");
    let initial: Vec<u64> = (0..40).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("rows")
        .with_data::<u64>(&initial)
        .with_shape(&[40])
        .with_chunks(&[64])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();

    let base = std::fs::read(&path).unwrap();
    let total_appends = 6u64;
    let mut mid_loop_bytes = Vec::new();
    let mut mid_loop_rows = 0usize;

    disk_log::start();
    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_locking(FileLocking::Disabled),
        )
        .unwrap();
        for step in 0..total_appends {
            let next_value = 40 + step;
            file.dataset("rows")
                .unwrap()
                .append_staged(|append| {
                    append.append::<u64>(&[next_value]);
                })
                .unwrap();
            file.commit().unwrap();
            if step == 3 {
                mid_loop_bytes = std::fs::read(&path).unwrap();
                mid_loop_rows = 40 + usize::try_from(step + 1).unwrap();
            }
        }
        file.close().unwrap();
    }
    let recording = disk_log::finish();
    let final_len = std::fs::metadata(&path).unwrap().len();
    assert!(
        (mid_loop_bytes.len() as u64) > final_len,
        "mid-loop image must retain deferred tail before close ({} vs {final_len})",
        mid_loop_bytes.len()
    );

    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert_eq!(
        trace.final_image(),
        std::fs::read(&path).unwrap().as_slice()
    );

    let mut pre_truncate_slack_state: Option<Vec<u8>> = None;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        require_eof_within_image(state.bytes())?;
        let file =
            File::from_bytes(state.bytes().to_vec()).map_err(|error| format!("{error:?}"))?;
        let rows = file
            .dataset("rows")
            .map_err(|error| format!("dataset open failed: {error:?}"))?
            .read::<u64>()
            .map_err(|error| format!("dataset read failed: {error:?}"))?;
        let count = rows.len();
        let expected_max = 40 + usize::try_from(total_appends).unwrap();
        if count < 40 || count > expected_max {
            return Err(format!("unexpected row count {count}"));
        }
        let expected: Vec<u64> = (0..count as u64).collect();
        if rows != expected {
            return Err(format!("corrupted rows for count {count}: {rows:?}"));
        }
        let sb_eof = file.superblock().eof_address().get();
        if pre_truncate_slack_state.is_none()
            && count == expected_max
            && sb_eof < state.bytes().len() as u64
        {
            pre_truncate_slack_state = Some(state.bytes().to_vec());
        }
        Ok(())
    });
    report.assert_clean("deferred-session-tail-truncation-append-loop");

    let slack_bytes = pre_truncate_slack_state
        .expect("close must publish lowered superblock EOF before truncating");

    for (label, snapshot, expected_before) in [
        ("mid_loop", mid_loop_bytes, mid_loop_rows),
        (
            "pre_truncate_slack",
            slack_bytes,
            40 + usize::try_from(total_appends).unwrap(),
        ),
    ] {
        let recovered_path = dir.path().join(format!("recover_{label}.h5"));
        std::fs::write(&recovered_path, &snapshot).unwrap();
        let reopened = File::open_rw(&recovered_path).unwrap();
        reopened
            .dataset("rows")
            .unwrap()
            .append_staged(|append| {
                append.append::<u64>(&[expected_before as u64]);
            })
            .unwrap();
        reopened.commit().unwrap();
        reopened.close().unwrap();

        let disk_len = std::fs::metadata(&recovered_path).unwrap().len();
        let verified = File::open(&recovered_path).unwrap();
        assert_eq!(
            verified.file_size(),
            disk_len,
            "{label}: EOF must match file size"
        );
        assert_eq!(
            verified.superblock().eof_address().get(),
            disk_len,
            "{label}: superblock EOF must match truncated file length"
        );
        assert_eq!(
            verified.dataset("rows").unwrap().read::<u64>().unwrap(),
            (0..=expected_before as u64).collect::<Vec<u64>>()
        );
        verified.close().unwrap();
    }
}

fn assert_storage_accounted(path: &Path, settings: FileSpaceSettings) {
    let engine = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    if settings.strategy() != FileSpaceStrategy::Page {
        engine.storage_snapshot().assert_exact();
        return;
    }
    drop(engine);
    let page = settings.page_size().get();
    let file = File::open(path).unwrap();
    let base = file.superblock().base_address().get();
    let mut expected: Vec<(u64, u64)> = Vec::new();
    if let Some(report) = file.persisted_free_sections().unwrap() {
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
                    expected.push((base + start, end - start));
                } else {
                    if start < aligned_start {
                        expected.push((base + start, aligned_start - start));
                    }
                    if aligned_end < end {
                        expected.push((base + aligned_end, end - aligned_end));
                    }
                }
            }
        }
    }
    expected.sort_unstable();
    file.close().unwrap();
    let engine = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    engine.storage_snapshot().assert_classified(&expected);
}
