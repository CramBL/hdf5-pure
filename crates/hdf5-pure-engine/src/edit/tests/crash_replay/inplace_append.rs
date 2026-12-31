use std::path::Path;

use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;

use super::support::{self, CHUNK, ROUND, ROUNDS, Recording, Verdict, WARMUP};
use crate::edit::{AppendBuilder, AppendTarget, SyncPolicy, WriteEngine};
use crate::error::Error;
use crate::file_lock::FileLocking;
use crate::object_path::ObjectPathBuf;
use crate::writer::FileBuilder;

// Appends 30 then 34 elements per round on a shuffled dataset to rewrite a partial trailing chunk.
#[test]
fn regrowing_a_filtered_trailing_chunk_survives_a_crash_at_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_filtered.h5");
    warmed_shuffled_base(&path);

    let rec = Recording::of("append-filtered-tail", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        for r in 0..ROUNDS {
            let base = WARMUP + r * ROUND;
            support::append(&mut s, base, 30);
            support::append(&mut s, base + 30, ROUND - 30);
        }
        drop(s);
    });

    rec.assert_positioned(2, 1);
    let hi = WARMUP + ROUNDS * ROUND;
    rec.replay_every_prefix(
        dir.path(),
        |p| support::appended_prefix_is_intact(p, WARMUP, hi),
        |p| support::appended_all_the_way(p, hi),
    );
}

// Replays writes across appends and `finalize_persist` on a paged file with persisted free space.
#[test]
fn appending_to_a_paged_file_survives_a_crash_at_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_paged.h5");
    support::warmed_base(&path, true);

    let rec = Recording::of("append-paged", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        for r in 0..ROUNDS {
            support::append(&mut s, WARMUP + r * ROUND, ROUND);
        }
        s.finalize_persist().unwrap();
        drop(s);
    });

    rec.assert_positioned(2, 1);
    let hi = WARMUP + ROUNDS * ROUND;
    rec.replay_every_prefix(
        dir.path(),
        |p| support::appended_prefix_is_intact(p, WARMUP, hi),
        |p| support::appended_all_the_way(p, hi),
    );
}

#[test]
fn a_crashed_append_can_be_reopened_and_appended_to() {
    const RECOVER_ROUNDS: i32 = ROUNDS;

    // Appends 40 full chunks on recovery to reach past the interrupted allocation boundary.
    const RECOVER_CHUNKS: i32 = 40;
    const RECOVER_APPEND: i32 = RECOVER_CHUNKS * ROUND;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recover.h5");
    support::warmed_base(&path, false);

    let rec = Recording::of("recover", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        for r in 0..RECOVER_ROUNDS {
            support::append(&mut s, WARMUP + r * ROUND, ROUND);
        }
        drop(s);
    });

    rec.assert_positioned(2, 1);
    let hi = WARMUP + RECOVER_ROUNDS * ROUND;
    rec.replay_every_prefix(
        dir.path(),
        |p| {
            match support::appended_prefix_is_intact(p, WARMUP, hi) {
                Verdict::Clean => {}
                other @ (Verdict::Loud(_) | Verdict::Silent(_)) => return other,
            }
            let before = crate::reader::File::open(p)
                .and_then(|f| f.dataset("d")?.read::<i32>())
                .expect("just read it")
                .len() as i32;
            // Catch panics from following an uninitialized index pointer so the sweep records
            // every failing prefix.
            let reopened = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled)?;
                s.set_sync_policy(SyncPolicy::OnClose);
                let mut b = AppendBuilder::new();
                b.append::<i32>(&(before..before + RECOVER_APPEND).collect::<Vec<_>>());
                s.append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()), &b)?;
                drop(s);
                Ok::<(), Error>(())
            }));
            // Classify a reopen or append failure on a readable prefix as `Verdict::Silent`,
            // since an uninitialized index block is hidden from reads until a later append.
            match reopened {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    return Verdict::Silent(std::format!(
                        "reads cleanly at {before} elements, but reopening and appending fails: {e:?}"
                    ));
                }
                Err(panic) => {
                    let why = panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic.downcast_ref::<&str>().copied())
                        .unwrap_or("(non-string panic)").to_owned();
                    return Verdict::Silent(std::format!(
                        "reads cleanly at {before} elements, but reopening and appending panics: {why}"
                    ));
                }
            }
            support::appended_prefix_is_intact(p, before + RECOVER_APPEND, before + RECOVER_APPEND)
        },
        |p| support::appended_all_the_way(p, hi),
    );
}

#[test]
fn appending_into_a_persisted_hole_survives_a_crash_at_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reserved.h5");
    warmed_base_with_a_persisted_hole(&path);
    let before = std::fs::metadata(&path).unwrap().len();

    let rec = Recording::of("reserved", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        for r in 0..REUSE_ROUNDS {
            support::append(&mut s, WARMUP + r * ROUND, ROUND);
        }
        drop(s);
    });

    let after = std::fs::metadata(&path).unwrap().len();
    let appended = (REUSE_ROUNDS * ROUND) as u64 * 4;
    assert!(
        after < before + appended / 2,
        "the recorded session grew the file from {before} to {after} while appending \
         {appended} bytes, so it appended at end-of-file and no reservation was swept"
    );
    rec.assert_positioned(1, 0);

    let hi = WARMUP + REUSE_ROUNDS * ROUND;
    rec.replay_every_prefix(
        dir.path(),
        |p| inspect_reused_append_prefix(p, WARMUP, hi),
        |p| support::appended_all_the_way(p, hi),
    );
}

/// Builds a warmed baseline dataset with a shuffle filter.
///
/// Shuffle preserves uncompressed chunk sizes so the file spans enough gather pages while using
/// filtered chunk index records whose rewritten chunks match their previous byte length.
fn warmed_shuffled_base(path: &Path) {
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_data::<i32>(&(0..CHUNK as i32).collect::<Vec<_>>())
        .with_shape(&[CHUNK])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK])
        .with_shuffle();
    b.write(path).unwrap();

    let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    let mut n = ROUND;
    while n < WARMUP {
        support::append(&mut s, n, ROUND);
        n += ROUND;
    }
    drop(s);
}

/// Builds a warmed file with an interior [`REUSE_HOLE`]-byte persisted free-space hole.
///
/// Deleting `victim` in the setup session records the interior hole in the persisted free-space
/// managers before recording starts, so subsequent appends allocate from that hole without a
/// commit inside the recorded window.
fn warmed_base_with_a_persisted_hole(path: &Path) {
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.create_dataset("d")
        .with_data::<i32>(&[0i32])
        .with_shape(&[1])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[CHUNK]);
    b.create_dataset("victim")
        .with_data::<i32>(&vec![7i32; REUSE_HOLE / 4]);
    // Allocates `ceiling` above `victim` so deleting `victim` leaves an interior hole that commit
    // does not truncate away at end-of-file.
    b.create_dataset("ceiling").with_data::<i32>(&[9i32, 9, 9]);
    b.write(path).unwrap();

    let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    let mut n = 1i32;
    while n < WARMUP {
        let take = ROUND.min(WARMUP - n);
        support::append(&mut s, n, take);
        n += take;
    }
    s.delete(&ObjectPathBuf::parse("victim").unwrap()).unwrap();
    s.commit().unwrap();
    s.close_session(false).unwrap();
    drop(s);
}

/// Checks the appended prefix, retained ceiling, and exclusion of live chunks from free sections.
fn inspect_reused_append_prefix(path: &Path, lo: i32, hi: i32) -> Verdict {
    match support::appended_prefix_is_intact(path, lo, hi) {
        Verdict::Clean => {}
        other @ (Verdict::Loud(_) | Verdict::Silent(_)) => return other,
    }
    let ceiling = crate::reader::File::open(path).and_then(|f| f.dataset("ceiling")?.read::<i32>());
    match ceiling {
        Ok(v) if v == vec![9, 9, 9] => {}
        Ok(v) => return Verdict::Silent(std::format!("`ceiling` reads as {v:?}")),
        Err(e) => return Verdict::Loud(std::format!("{e:?}")),
    }
    support::persisted_free_space_holds_nothing_live(path)
}

/// Bytes of interior free space available across the recorded append rounds.
const REUSE_HOLE: usize = 2 << 20;

/// Recorded append rounds for the interior-hole reuse sweep.
const REUSE_ROUNDS: i32 = 20;
