use test_util::disk_log::{self, DiskOp};

use crate::File;
use crate::chunk_index_inplace::test_allocations::BlockAllocations;
use crate::edit::{SyncPolicy, WriteEngine};
use crate::file_lock::FileLocking;
use crate::image::WriteBuffering;

use super::publication_cost::{PublicationCost, WriteCostError, WriteCoverage};
use super::support::{self, ROUND, ROUNDS, Recording, Tally, WARMUP};

#[test]
fn crash_states_read_back_with_and_without_write_gathering() {
    const ROUNDS_EACH: i32 = 20;
    let hi = WARMUP + ROUNDS_EACH * ROUND;

    let sweep = |label: &str, mode: Option<WriteBuffering>| -> Tally {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("compare.h5");
        support::warmed_base(&path, false);
        let rec = Recording::of(label, &path, |p| {
            let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
            s.set_sync_policy(SyncPolicy::OnClose);
            if let Some(mode) = mode {
                s.set_write_buffering(mode).unwrap();
            }
            for r in 0..ROUNDS_EACH {
                support::append(&mut s, WARMUP + r * ROUND, ROUND);
            }
            drop(s);
        });
        rec.assert_positioned(1, 0);
        rec.replay_every_prefix(
            dir.path(),
            |p| support::appended_prefix_is_intact(p, WARMUP, hi),
            |p| support::appended_all_the_way(p, hi),
        )
    };

    // `None` keeps the default write gathering for a locked read-write session.
    let gathered = sweep("compare-gathered", None);
    let straight = sweep("compare-unbuffered", Some(WriteBuffering::Unbuffered));

    // Unbuffered mode writes each patch separately, yielding more replay prefixes than gathered
    // mode.
    assert!(
        straight.total > gathered.total,
        "the unbuffered sweep should stop at more instants than the gathered one, \
         but swept {} prefixes against {}",
        straight.total,
        gathered.total
    );
}

// Sweeps unbuffered appends across chunks 300..320 inside an already allocated super block.
#[test]
fn publishing_into_a_live_super_block_survives_a_crash_at_every_write() {
    // Under default Extensible Array parameters, the array allocates a super block at chunk 244
    // and its second data block at chunk 308.
    const START_ROUNDS: i32 = 300;
    const ROUNDS_EACH: i32 = 20;
    let lo = START_ROUNDS * ROUND;
    let hi = lo + ROUNDS_EACH * ROUND;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("live_super.h5");
    support::warmed_base(&path, false);
    {
        let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        let mut n = WARMUP;
        while n < lo {
            support::append(&mut s, n, ROUND);
            n += ROUND;
        }
        drop(s);
    }

    let rec = Recording::of("live-super", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        s.set_write_buffering(WriteBuffering::Unbuffered).unwrap();
        for r in 0..ROUNDS_EACH {
            support::append(&mut s, lo + r * ROUND, ROUND);
        }
        drop(s);
    });
    assert!(
        !BlockAllocations::read(&rec.base, "d")
            .super_blocks
            .is_empty()
    );
    let allocated = rec.assert_positioned(1, 0);
    assert!(
        allocated.super_blocks.is_empty(),
        "the window must publish into a live super block"
    );
    rec.replay_every_prefix(
        dir.path(),
        |p| support::appended_prefix_is_intact(p, lo, hi),
        |p| support::appended_all_the_way(p, hi),
    );
}

#[test]
fn publishing_a_dimension_in_a_wide_header_survives_a_crash_at_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wide_header.h5");
    support::warmed_base_padded(&path, true, HEADER_PAD, None);

    let rec = Recording::of("wide-header", &path, |p| {
        let mut s = WriteEngine::open_with_locking(p, FileLocking::Enabled).unwrap();
        s.set_sync_policy(SyncPolicy::OnClose);
        for r in 0..ROUNDS {
            support::append(&mut s, WARMUP + r * ROUND, ROUND);
        }
        s.finalize_persist().unwrap();
        drop(s);
    });

    rec.assert_publishes_across_a_gather_page();
    let hi = WARMUP + ROUNDS * ROUND;
    rec.replay_every_prefix(
        dir.path(),
        |p| support::appended_prefix_is_intact(p, WARMUP, hi),
        |p| support::appended_all_the_way(p, hi),
    );
}

// The oracle separates publication writes, allocation content, and zero-filled EOF padding.
#[rstest::rstest]
#[case::unpadded(0, false)]
#[case::narrow(2_000, false)]
#[case::near_boundary(3_800, false)]
#[case::aligned_to_next_page(3_900, false)]
#[case::crossing(4_000, true)]
#[case::wide(4_200, true)]
#[case::two_pages(8_300, true)]
fn publication_writes_stay_complete_across_gather_pages(
    #[case] pad: usize,
    #[case] wide: bool,
    #[values(false, true)] gathered: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cost.h5");
    support::warmed_base_padded(&path, true, pad, None);
    let base = std::fs::read(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.set_sync_policy(SyncPolicy::OnClose);
    if !gathered {
        engine
            .set_write_buffering(WriteBuffering::Unbuffered)
            .unwrap();
    }
    disk_log::start();
    support::append(&mut engine, WARMUP, ROUND);
    let recording = disk_log::finish();
    let completed = engine
        .image()
        .read_exact_at(0, usize::try_from(engine.image().len()).unwrap())
        .unwrap();
    drop(engine);
    let mut replayed = base.clone();
    for operation in &recording.operations {
        operation.apply(&mut replayed);
    }
    assert_eq!(replayed, completed);
    let cost = PublicationCost::read(&base, &completed);
    assert_eq!(cost.crosses_page(), wide);
    let counts = cost.count(&recording.operations).unwrap();
    assert_eq!(counts.publications, 4);
    assert!(counts.content >= 2);
    assert!(counts.content <= cost.content_allocations());
    if !gathered {
        assert_eq!(counts.content, cost.content_allocations());
    }
    assert!(counts.padding <= 1);
    assert_eq!(
        recording.operations.len(),
        counts.content + counts.publications + counts.padding
    );
    let altered = cost.split_dimension(&recording.operations);
    let mut altered_image = base;
    for operation in &altered {
        operation.apply(&mut altered_image);
    }
    assert_eq!(altered_image, completed);
    assert_eq!(
        cost.count(&altered).unwrap_err(),
        WriteCostError::Coverage(WriteCoverage {
            range: cost.dimension,
            writes: 2,
        })
    );
    let collapsed = [DiskOp::Write {
        offset: 0,
        bytes: completed.clone(),
    }];
    assert_eq!(
        cost.count(&collapsed).unwrap_err(),
        WriteCostError::MultipleRoles { operation: 0 }
    );
    let mut extra = recording.operations.clone();
    extra.push(DiskOp::Write {
        offset: 0,
        bytes: vec![completed[0]],
    });
    assert_eq!(
        cost.count(&extra).unwrap_err(),
        WriteCostError::UnattributedWrite {
            operation: recording.operations.len()
        }
    );
    let file = File::from_bytes(completed).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        (0..WARMUP + ROUND).collect::<Vec<_>>()
    );
}

#[test]
fn a_publish_writes_from_the_byte_it_changed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("from.h5");
    support::warmed_base(&path, false);

    let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    let cost = [0, 1].map(|i| {
        disk_log::start_write_ranges(0);
        support::append(&mut s, WARMUP + i * ROUND, ROUND);
        disk_log::take_write_ranges()
            .iter()
            .map(|&(_, bytes)| bytes)
            .sum::<u64>()
    });
    drop(s);
    assert!(
        cost[1] < cost[0],
        "an append that touches a later slot of the same block must write fewer \
         bytes than one that touches an earlier slot, but the two cost {cost:?}"
    );
}

/// Attribute padding in bytes that separates the dimension and checksum across gather pages.
const HEADER_PAD: usize = 4096;
