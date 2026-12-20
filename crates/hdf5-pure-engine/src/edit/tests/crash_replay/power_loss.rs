use std::collections::BTreeSet;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_metadata::__private::superblock::{self, LocatedSuperblock};
use rstest::rstest;
use test_util::disk_log;
use test_util::disk_log::DiskOp;
use test_util::power_loss::PowerLossConfig;
use test_util::power_loss::PowerLossTrace;

use crate::ChunkIndex;
use crate::File;
use crate::FileAccessProperties;
use crate::FileBuilder;
use crate::SyncPolicy;
use crate::WriteMarkPolicy;
use crate::error::Error;
use crate::error::FormatError;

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
    let base_len = base.len();
    let trace = PowerLossTrace::parse(base, &recording).unwrap();
    assert_eq!(trace.epochs().len(), 1);
    assert_eq!(trace.epochs()[0].barrier(), None);

    let mut checked_pre_session_states = 0usize;
    let report = trace.check_states(&PowerLossConfig::default(), |state| {
        if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice()) {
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
        if state.bytes().get(..SUPERBLOCK_V2_SIZE) != Some(base_header.as_slice()) {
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
