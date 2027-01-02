use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MaxExtent;
use test_util::range;
use test_util::temp;
use test_util_hdf5::dataset::Unlimited;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::chunk_holes;
use test_util_hdf5::file_space::persisted::PersistedStrategy;
// Shared with `tests/main/paged_staged_commit.rs`, which holds the staged commit to
// the same invariant this holds the in-place append's reserve to (issue #387).
use test_util_hdf5::paged;
use test_util_hdf5::session;

use super::support::{self, CEILING_ELEMS, RECLAIM_PAGE};

/// Build `name` as a rank-1, unlimited, chunked i32 dataset of length zero.
fn create_log(session: &File, name: &str) {
    session
        .root()
        .create_dataset(name, |b| {
            b.with_data::<i32>(&[])
                .with_shape(&[0])
                .with_chunks(&[1024])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    session.commit().unwrap();
}

/// An immediate [`Dataset::append`] must allocate its chunks out of the free
/// space a prior commit left, exactly as `create_dataset` + `commit` does
/// (issue #349). Before the fix the append always extended end-of-file, so the
/// replacement dataset doubled the file and did not move into the hole its
/// predecessor vacated.
#[test]
fn immediate_append_reuses_a_freed_hole() {
    let payload: Vec<i32> = (0..16384).collect();
    let path = temp::temp_path("hdf5_pure_fs_immediate_append_reuse.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let session = File::open_rw(&path).unwrap();
    create_log(&session, "log");
    session.dataset("log").unwrap().append(&payload).unwrap();
    let after_first = std::fs::metadata(&path).unwrap().len();

    // A ceiling above the churned region: without a live object after it, the
    // deletion below leaves a free run reaching end-of-file that the commit
    // truncates away, and the test would pass on truncation, not on reuse.
    session
        .root()
        .create_dataset("ceiling", |b| {
            b.with_data::<i32>(&[9; 1024]);
        })
        .unwrap();
    session.commit().unwrap();

    session.root().delete("log").unwrap();
    session.commit().unwrap();
    let freed = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();
    assert!(
        freed >= payload.len() as u64 * 4,
        "the deleted dataset's chunks should be reusable (only {freed} bytes are)"
    );

    create_log(&session, "log2");
    session.dataset("log2").unwrap().append(&payload).unwrap();
    session.close().unwrap();
    let after_second = std::fs::metadata(&path).unwrap().len();

    assert!(
        after_second < after_first + freed / 2,
        "the second append should have moved into the {freed}-byte hole, not \
         extended the file (was {after_first}, now {after_second})"
    );
    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("log2").unwrap().read::<i32>().unwrap(),
        payload
    );
    // Reuse must not have written over either survivor.
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        [9; 1024]
    );
}

/// An immediate append onto a file that **persists** its free-space managers may
/// spend only space it has first taken *out* of them (issue #387), and takes a
/// hole out whenever the append fits in it, however far under a batch the hole
/// is (issue #413).
///
/// The managers are a durable record, and an append has no superblock repoint of
/// its own to update that record with. So the bytes it writes must already be
/// ones no manager advertises: the session draws what it can, republishes the
/// managers without it, and spends only from there. What it must never do is
/// write into a hole the published managers still offer. Through a clean close
/// as much as a crash, that would leave the next session (this crate or the C
/// library) allocating over a live chunk.
///
/// The hole here is far smaller than one reserve batch. That used to mean nothing
/// was drawn and the append extended end-of-file, so a persisting file whose
/// deleted objects were all under a megabyte grew forever. Now the hole is drawn
/// and spent: the file does not grow, the session's reusable space falls by what
/// the append placed, and the managers on disk afterwards advertise nothing a
/// live chunk occupies. That is the safety half of this, and holds whichever
/// way the draw is sized.
#[test]
fn a_persisting_file_reuses_a_hole_smaller_than_a_batch() {
    let payload: Vec<i32> = (0..16384).collect();
    let payload_bytes = payload.len() as u64 * 4;
    let path = temp::temp_path("hdf5_pure_fs_immediate_append_persisting.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    // Comfortably larger than the payload, so the hole still holds the whole
    // append after the commits below have placed their own tails inside it,
    // and still well under the batch an append reserves at most, so this is a
    // hole the old floor declined.
    b.create_dataset("scratch")
        .with_data::<i32>(&vec![7; payload.len() + 1024]);
    b.create_dataset("ceiling").with_data::<i32>(&[9, 9, 9]);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    let session = File::open_rw(&path).unwrap();
    session.root().delete("scratch").unwrap();
    session.commit().unwrap();
    // After the commit that creates the dataset, so the staged path's own
    // (legitimate) reuse is not counted against the append.
    create_log(&session, "log");
    let freed = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();
    assert!(freed >= payload_bytes, "expected a sizable hole");
    let size_before = session.file_size();

    session.dataset("log").unwrap().append(&payload).unwrap();
    assert_eq!(
        session.file_size(),
        size_before,
        "the append fits in the hole, so the file must not grow"
    );
    let left = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();
    assert!(
        left + payload_bytes <= freed,
        "the append must have spent the hole: {freed} bytes were reusable before it \
         and {left} are after, for a {payload_bytes}-byte payload"
    );
    session.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("log").unwrap().read::<i32>().unwrap(), payload);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    let persisted: u64 = file
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    assert!(
        persisted + payload_bytes <= freed,
        "the managers must describe the hole less what the append placed in it \
         ({persisted} of {freed})"
    );
    drop(file);
    support::assert_no_persisted_free_space_holds_live_chunks(&path, &["log"]);
}

/// Elements the persisting-reuse tests churn: 2 MiB of `i32`.
///
/// Sized against the batch an append reserves out of the on-disk managers, which
/// is a megabyte: the payload has to be several of those, or the test would be
/// measuring a single draw, not a session that keeps drawing as it
/// appends. It is also what makes the hole the delete leaves worth drawing from
/// at all.
const REUSE_ELEMS: i32 = 512 * 1024;
/// Elements per chunk in those tests: 64 KiB chunks, four pages of the paged
/// fixture's 16 KiB page.
const REUSE_CHUNK: u64 = 16384;
/// Stage an empty unlimited chunked dataset and commit it.
fn create_reuse_log(session: &File, name: &str) {
    session
        .root()
        .create_dataset(name, |b| {
            b.with_data::<i32>(&[])
                .with_shape(&[0])
                .with_chunks(&[REUSE_CHUNK])
                .with_maxshape(&[MaxExtent::unlimited()]);
        })
        .unwrap();
    session.commit().unwrap();
}

/// The reporter's scenario for issue #387: append a large payload in place,
/// delete the dataset, commit, and append the same volume onto a replacement.
///
/// Returns the file size after each wave and the reusable free space before and
/// after the second one.
fn append_churn_on_a_persisting_file(
    strategy: FileSpaceStrategy,
    name: &str,
) -> (u64, u64, u64, u64) {
    let payload: Vec<i32> = (0..REUSE_ELEMS).collect();
    let path = temp::temp_path(name);
    let mut b = FileBuilder::new();
    let settings = file_space::build_settings(strategy, |managed| managed.with_persistence(true));
    b.with_file_space_settings(if strategy == FileSpaceStrategy::Page {
        settings.with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap())
    } else {
        settings
    });
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let session = session::open_rw(&path).unwrap();
    create_reuse_log(&session, "log");
    session.dataset("log").unwrap().append(&payload).unwrap();
    // A live object above the churned region, so the delete below leaves an
    // interior hole, not a run reaching end-of-file that the commit would
    // simply truncate away (which would let this pass on truncation, not
    // on reuse). Sized past every hole the file holds at this point and past a
    // page: a three-element one landed in a low hole and left the payload
    // trailing after all.
    session
        .root()
        .create_dataset("ceiling", |b| {
            b.with_data::<i32>(&vec![9i32; CEILING_ELEMS]);
        })
        .unwrap();
    session.commit().unwrap();
    let after_first = std::fs::metadata(&path).unwrap().len();

    session.root().delete("log").unwrap();
    session.commit().unwrap();
    session.sync().unwrap();
    let freed_before = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();

    create_reuse_log(&session, "log2");
    session.dataset("log2").unwrap().append(&payload).unwrap();
    let freed_after = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();
    session.close().unwrap();
    let after_second = std::fs::metadata(&path).unwrap().len();

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("log2").unwrap().read::<i32>().unwrap(),
        payload
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        vec![9i32; CEILING_ELEMS]
    );
    drop(file);
    support::assert_no_persisted_free_space_holds_live_chunks(&path, &["log2"]);

    (after_first, after_second, freed_before, freed_after)
}

/// Hold one run of [`append_churn_on_a_persisting_file`] to the reuse issue #387
/// requires: the second wave lands inside the hole the first one left, not
/// past it, and the reusable free space falls as it is spent.
fn assert_the_second_wave_reused_the_hole(first: u64, second: u64, before: u64, after: u64) {
    let payload_bytes = REUSE_ELEMS as u64 * 4;
    assert!(
        before >= payload_bytes,
        "the deleted dataset's chunks should be reusable (only {before} bytes are)"
    );
    assert!(
        second < first + payload_bytes / 2,
        "the second wave should have moved into the {before}-byte hole, not extended \
         the file (was {first}, now {second})"
    );
    assert!(
        after < before / 2,
        "the reusable free space should have fallen as the append spent it (was \
         {before}, now {after})"
    );
}

/// A file that persists its free-space managers reuses the hole a delete left,
/// through the in-place `Dataset::append` path (issue #387).
///
/// Before this the append always extended end-of-file on such a file, so the
/// second wave cost a whole extra copy of the payload while `reusable_free_bytes`
/// went on reporting the first copy's space as available.
#[test]
fn a_persisting_file_reuses_a_hole_it_has_taken_out_of_the_managers() {
    let (first, second, before, after) = append_churn_on_a_persisting_file(
        FileSpaceStrategy::FsmAggr,
        "hdf5_pure_fs_persisting_append_reuse.h5",
    );
    assert_the_second_wave_reused_the_hole(first, second, before, after);
}

/// The same on a paged file, where the reserve is drawn as raw-typed space so an
/// append spending it cannot put raw bytes in a metadata page (issue #387).
#[test]
fn a_paged_file_reuses_a_hole_it_has_taken_out_of_the_managers() {
    let (first, second, before, after) = append_churn_on_a_persisting_file(
        FileSpaceStrategy::Page,
        "hdf5_pure_fs_paged_append_reuse.h5",
    );
    assert_the_second_wave_reused_the_hole(first, second, before, after);
}

/// An append spending a reserve on a paged file leaves every page holding one
/// kind of byte (issue #387).
///
/// Page homogeneity is the invariant paging exists for and the one thing the
/// reference C library cannot report on (it reads a mixed file happily), so the
/// test above cannot replace this: reading every value back and finding the
/// managers truthful both hold perfectly well on a file whose pages have been
/// mixed. It is why the reserve is drawn through `PagedEdit::alloc_typed`, not
/// out of the flat list.
///
/// Many chunk-sized appends, not one large one, so the session exhausts a
/// reserve and draws again several times over, at a chunk width that is not a
/// divisor of the page. Every allocation out of the reserve then starts and ends
/// mid-page, where a page-sized one would stay aligned and hide any misfiling by
/// construction. A staged commit follows, so a *metadata* allocation is made
/// while those partly-spent pages are in the lists.
///
/// What this does **not** discriminate, stated plainly and not left to be
/// discovered: no mutation of the reserve's page typing has been found that fails
/// it. Drawing as metadata, not raw, is caught elsewhere. The draw is sized
/// on the raw list's own figure, so an allocator requested for metadata may not
/// serve it and `WriteEngine::take_raw_spans` asserts on the disagreement, or in a
/// release build draws nothing, which
/// `paged_group_churn_with_populated_datasets_reaches_a_steady_size` fails on as
/// growth, not here, and not as a mixed page. Returning the unspent
/// remainder to the metadata list does not fail this either, because placement
/// is best-fit and a large misfiled run is the last fragment a small metadata
/// allocation would choose. So this is a net for the mixing class (a raw append
/// packing into a live metadata page, a metadata allocation landing in a raw one)
/// and not a proof of the `PageType::Raw` argument, which rests on the
/// reasoning at `WriteEngine::take_raw_span` instead.
#[test]
fn a_paged_append_reserve_keeps_pages_homogeneous() {
    // Deliberately *not* a divisor of the page: 6,000 bytes of chunk against a
    // 16,384-byte page, so the reserve is spent in pieces that leave its unspent
    // remainder starting mid-page. A page-sized chunk would keep every allocation
    // page-aligned and no misfiling of that remainder could ever show.
    const CHUNK: u64 = 1500;
    // Comfortably more than two reserve batches once appended, so the run crosses
    // several draws.
    const ROUNDS: usize = 400;

    let path = temp::temp_path("hdf5_pure_fs_paged_reserve_homogeneous.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap()),
    );
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    // The hole the appends draw from: four megabytes of raw chunk data an earlier
    // commit gives back.
    b.create_dataset("victim")
        .with_data::<i32>(&vec![7i32; 1024 * 1024])
        .with_chunks(&[CHUNK]);
    b.create_dataset("ceiling")
        .with_data::<i32>(&vec![9i32; CEILING_ELEMS]);
    b.write(&path).unwrap();

    let session = session::open_rw(&path).unwrap();
    session.root().delete("victim").unwrap();
    session.commit().unwrap();
    session.sync().unwrap();
    let freed = session
        .reusable_space_stats()
        .unwrap()
        .reusable_free_bytes();
    assert!(
        freed > 2 * 1024 * 1024,
        "the fixture must leave more than two reserve batches to draw from, not {freed}"
    );

    create_reuse_log(&session, "log");
    let batch: Vec<i32> = (0..CHUNK as i32).collect();
    {
        let mut ds = session.dataset("log").unwrap();
        for round in 0..ROUNDS {
            ds.append(&batch).unwrap();
            if (round + 1) % 32 == 0 {
                session.sync().unwrap();
            }
        }
    }
    session.sync().unwrap();
    let spent = freed
        - session
            .reusable_space_stats()
            .unwrap()
            .reusable_free_bytes();

    // A staged commit after the appends: it allocates metadata (an object header,
    // the rewritten managers) and raw data of its own, so it is the write that
    // would take up a page-alignment remainder the draws left misfiled.
    session
        .root()
        .create_dataset("after", |b| {
            b.with_data::<i32>(&vec![5i32; 4096]);
        })
        .unwrap();
    session.commit().unwrap();
    session.close().unwrap();

    // The run has to have *spent* the reserve, or a session that quietly appended
    // at end-of-file would satisfy the homogeneity check trivially.
    assert!(
        spent >= ROUNDS as u64 * CHUNK * 4 / 2,
        "the appends should have come out of the hole, but reusable free space \
         fell by only {spent}"
    );

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("log").unwrap().read::<i32>().unwrap().len(),
        ROUNDS * CHUNK as usize
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        file.dataset("after").unwrap().read::<i32>().unwrap(),
        vec![5i32; 4096]
    );
    drop(file);
    support::assert_no_persisted_free_space_holds_live_chunks(&path, &["log"]);
    paged::assert_pages_homogeneous(&path, RECLAIM_PAGE, &["log", "keep", "ceiling", "after"]);
}
/// Repeated `Dataset::append_staged` + `commit` on a paged file does not strand
/// the index each flush supersedes (issue #388).
///
/// Each flush rebuilds the dataset's Extensible Array and frees the old one. The
/// appended chunks and the rebuilt index go down as one blob, which is what lets
/// the *next* flush prove that the index it supersedes sits in a raw page.
/// Placing them separately let reuse drop a chunk into the hole a previous index
/// left and strand the new index against nothing, and the file then accumulated
/// one dead index per flush.
#[test]
fn paged_staged_append_churn_does_not_leak_the_old_index() {
    const FLUSHES: usize = 200;
    const ROWS: usize = 16;

    let path = temp::temp_path("hdf5_pure_fs_paged_append_churn.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(RECLAIM_PAGE).unwrap()),
    );
    Unlimited::new("d", &[0i32; ROWS], ROWS as u64).add_to(&mut b);
    b.write(&path).unwrap();

    let f = session::open_rw(&path).unwrap();
    for flush in 0..FLUSHES {
        f.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[flush as i32; ROWS]);
            })
            .unwrap();
        f.commit().unwrap();
        if (flush + 1) % 8 == 0 {
            f.sync().unwrap();
        }
    }
    let stats = f.reusable_space_stats().unwrap();
    let used = f.file_size() - stats.reusable_free_bytes();
    // What the file legitimately holds: the live rows, plus the one live index
    // over them and the headers around it, which two pages cover comfortably.
    let payload = ((FLUSHES + 1) * ROWS * 4) as u64;
    let ceiling = payload + 2 * RECLAIM_PAGE;
    assert!(
        used <= ceiling,
        "{FLUSHES} staged appends left {used} bytes neither live nor reusable, \
         over the {ceiling} that {payload} bytes of rows plus two pages allow"
    );

    f.close().unwrap();
    let f = File::open(&path).unwrap();
    let want: Vec<i32> = core::iter::repeat_n(0, ROWS)
        .chain((0..FLUSHES).flat_map(|n| core::iter::repeat_n(n as i32, ROWS)))
        .collect();
    assert_eq!(f.dataset("d").unwrap().read::<i32>().unwrap(), want);
    drop(f);
    file_space::assert_eof_matches_physical_size(&path);
    // Reclaiming the superseded index is only worth doing if it is reclaimed
    // under the page type it actually sits in: filing a metadata region as raw
    // mixes a page (issue #261), and offering a live chunk as free hands the next
    // session the bytes the dataset is stored in (issue #387). Neither shows up
    // in the size ceiling above, which a wrong result satisfies best of all.
    paged::assert_pages_homogeneous(&path, RECLAIM_PAGE, &["d"]);
    support::assert_no_persisted_free_space_holds_live_chunks(&path, &["d"]);
}

#[test]
fn a_multi_chunk_staged_append_fills_chunk_sized_holes() {
    const CHUNK: usize = chunk_holes::CHUNK_ELEMENTS; // elements, so 256 bytes of i32 per chunk
    const APPENDED: usize = chunk_holes::APPENDED_CHUNKS;
    const METADATA_BYTES: usize = chunk_holes::METADATA_BYTES;
    let payload = (APPENDED * CHUNK * 4) as u64;

    for (strategy, page, name) in [
        (
            PersistedStrategy::FsmAggr,
            0,
            "hdf5_pure_fs_append_holes_flat.h5",
        ),
        (
            PersistedStrategy::Page,
            4096,
            "hdf5_pure_fs_append_holes_paged.h5",
        ),
    ] {
        let path = temp::temp_path(name);
        let (f, original_holes) = chunk_holes::prepare(&path, strategy);
        let reusable = f.reusable_free_sections().unwrap();
        let available = reusable
            .sections()
            .iter()
            .map(|section| (section.address().get(), section.length().get()))
            .collect::<Vec<_>>();
        for hole in &original_holes {
            assert_eq!(range::covered_len(&available, hole), hole.end - hole.start);
        }
        let raw_holes: Vec<_> = if page > 0 {
            available
                .iter()
                .filter(|&&(start, length)| {
                    original_holes
                        .iter()
                        .any(|hole| start < hole.end && hole.start < start + length)
                })
                .map(|&(start, length)| start..start + length)
                .collect()
        } else {
            reusable
                .sections()
                .iter()
                .map(|section| section.address().get()..section.end_address().get())
                .collect()
        };
        assert!(
            raw_holes
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u64>()
                >= payload,
            "{raw_holes:?}"
        );
        assert!(
            raw_holes
                .iter()
                .all(|range| range.end - range.start < payload),
            "{raw_holes:?}"
        );
        let (size_before, free_before) = (
            f.file_size(),
            f.reusable_space_stats().unwrap().reusable_free_bytes(),
        );
        assert!(
            free_before >= payload,
            "{name}: the fixture must free at least the bytes the append will place"
        );

        f.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&(0..(APPENDED * CHUNK) as i32).collect::<Vec<i32>>());
            })
            .unwrap();
        f.commit().unwrap();
        let chunks = f.dataset("d").unwrap().chunks().unwrap();
        assert_eq!(chunks.len(), APPENDED + 1);
        for chunk in chunks.into_iter().filter(|chunk| chunk.offset() != [0]) {
            assert!(
                raw_holes
                    .iter()
                    .any(|range| range.start <= chunk.address().get()
                        && chunk.address().get() + chunk.storage_size() <= range.end),
                "{chunk:?} lies outside {raw_holes:?}"
            );
            assert!(
                reusable.sections().iter().any(|section| {
                    section.address().get() <= chunk.address().get()
                        && chunk.address().get() + chunk.storage_size()
                            <= section.end_address().get()
                }),
                "{name}: {chunk:?} lies outside {reusable:?}"
            );
        }
        let (size_after, free_after) = (
            f.file_size(),
            f.reusable_space_stats().unwrap().reusable_free_bytes(),
        );
        assert!(
            size_after - size_before < payload,
            "{name}: an append of {payload} bytes of chunks into holes that fit them \
             must not grow the file by that much (grew {})",
            size_after - size_before
        );
        assert!(
            free_after < free_before,
            "{name}: the holes must be spent, not left untouched \
             ({free_before} before, {free_after} after)"
        );

        f.close().unwrap();
        // The paged half places the appended chunks and the rebuilt index into
        // holes. Both must land in raw pages, and neither may leave a live chunk
        // inside a region the managers advertise.
        if page > 0 {
            paged::assert_pages_homogeneous(&path, page, &["d"]);
        }
        support::assert_no_persisted_free_space_holds_live_chunks(&path, &["d"]);
        let f = File::open(&path).unwrap();
        assert_eq!(
            f.dataset("d").unwrap().read::<i32>().unwrap(),
            (0..CHUNK as i32)
                .chain(0..(APPENDED * CHUNK) as i32)
                .collect::<Vec<i32>>()
        );
        for i in 0..APPENDED {
            assert_eq!(
                f.dataset(&format!("spacer{i}"))
                    .unwrap()
                    .read::<i32>()
                    .unwrap(),
                (0..72).collect::<Vec<i32>>()
            );
        }
        if page > 0 {
            assert_eq!(f.root().groups().unwrap(), ["metadata_guard"]);
            let attrs = test_util_hdf5::attr::attrs_map(
                f.group("metadata_guard").unwrap().attrs().unwrap(),
            );
            assert_eq!(attrs.len(), 1);
            assert_eq!(
                attrs.get("padding"),
                Some(&AttrValue::U8Array(vec![0; METADATA_BYTES]))
            );
        }
        drop(f);
        file_space::assert_eof_matches_physical_size(&path);
    }
}
