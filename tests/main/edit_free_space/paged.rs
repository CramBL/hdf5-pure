use hdf5_pure::AttrValue;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::MaxExtent;
use hdf5_pure::SyncPolicy;
use hdf5_pure_core::__private::BaseAddressExt as _;
use test_util::file_space_info;
use test_util::temp;
use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::storage;

use super::support::{self, CEILING_ELEMS};

#[test]
fn open_rw_rejects_a_paged_file_whose_page_size_is_out_of_range() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out_of_range.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    b.write(&path).unwrap();
    let extension = {
        let file = File::open(&path).unwrap();
        let superblock = file.superblock();
        superblock
            .base_address()
            .resolve(superblock.superblock_extension_address().unwrap())
            .unwrap()
            .get()
    };
    file_space_info::replace_message(
        &path,
        extension,
        &file_space_info::non_persistent_version_1(
            Widths::EIGHT,
            file_space_info::PAGE,
            1,
            2 << 30,
        ),
    );

    let err = File::open_rw(&path).unwrap_err();
    let Error::Format(FormatError::InvalidFileSpacePageSize(page_size)) = err else {
        panic!("expected InvalidFileSpacePageSize, got {err:?}");
    };
    assert_eq!(page_size, 2 << 30);
}
#[test]
fn paged_commit_reuses_freed_space_within_its_page_type() {
    const ELEMS: usize = 32768;

    // A paged file segregates metadata and raw data by page, so it tracks free
    // space per page type and a commit may only draw from the list matching what
    // it is placing. It used to draw from none of them and always append.
    //
    // The file stays valid and every page stays homogeneous. The crosscheck
    // suite reads these files with libhdf5, which is where a
    // mixed page would show up.
    let path = temp::temp_path("hdf5_pure_fs_paged_reuse.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("big")
        .with_data::<f64>(&vec![1.0; ELEMS])
        .with_chunks(&[4096]);
    b.create_dataset("tail").with_data::<i32>(&[9; 16]);
    b.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
        s.root()
            .create_dataset("big2", |b| {
                b.with_data::<f64>(&vec![2.0; ELEMS]).with_chunks(&[4096]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    let end = std::fs::metadata(&path).unwrap().len();
    assert!(
        end < start + support::f64_data_bytes(ELEMS) / 4,
        "a paged file should reuse its freed raw pages rather than append past \
         them (start={start}, end={end})"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("big2").unwrap().read::<f64>().unwrap(),
        vec![2.0; ELEMS]
    );
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        f.dataset("tail").unwrap().read::<i32>().unwrap(),
        vec![9; 16]
    );
}
/// A paged file under delete-and-recreate churn stops growing and does not
/// spend a page per commit (issue #286).
///
/// Every commit on a persisting paged file rewrites the superblock extension and
/// the free-space manager blocks. Those used to be appended at a fresh
/// page-aligned end-of-file and padded out to a page boundary, with the padding
/// recorded nowhere: a workload that stayed within a fixed budget by deleting its
/// oldest objects still grew without bound, at roughly one page per commit, and
/// `reusable_free_bytes` accounted for a fraction of what the file had spent.
///
/// The assertion checks growth monotonicity, not a byte figure. The
/// file is allowed to reach whatever size the live data and its own layout need
/// over the first few rounds. What it may not do is keep climbing once the
/// workload is in its steady state, which is what an unreclaimed page per commit
/// looks like from the outside.
#[test]
fn paged_churn_reaches_a_steady_size() {
    const PAGE: u64 = 16384;
    const ROUNDS: usize = 12;
    const LIVE: usize = 2;

    let path = temp::temp_path("hdf5_pure_fs_paged_churn.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("seed").with_data::<i32>(&[0i32; 4]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
    );
    b.write(&path).unwrap();

    let rows: Vec<i32> = (0..500).map(|i| i % 97).collect();
    let mut sizes = Vec::new();
    for round in 0..ROUNDS {
        // A fresh session per round, since the defect's worst half only shows
        // across a close: free space is handed back to disk in a manager that
        // omits the page type, and until this fix a reopened session could never
        // spend it on metadata again.
        {
            let f = File::open_rw(&path).unwrap();
            f.root().create_group(&format!("g{round}")).unwrap();
            f.commit().unwrap();
            let g = f.group(&format!("g{round}")).unwrap();
            for name in ["a", "b"] {
                g.create_dataset(name, |b| {
                    b.with_data::<i32>(&rows)
                        .with_shape(&[rows.len() as u64])
                        .with_maxshape(&[MaxExtent::unlimited()])
                        .with_chunks(&[128]);
                })
                .unwrap();
            }
            f.commit().unwrap();
        }
        if round >= LIVE {
            let f = File::open_rw(&path).unwrap();
            f.root().delete(&format!("g{}", round - LIVE)).unwrap();
            f.commit().unwrap();
            drop(f);
            let persisted: u64 = File::open(&path)
                .unwrap()
                .persisted_free_sections()
                .unwrap()
                .unwrap()
                .free_bytes();
            let reopened = File::open_rw(&path).unwrap();
            let stats = reopened.reusable_space_stats().unwrap();
            drop(reopened);
            assert_eq!(
                stats.reusable_free_bytes(),
                persisted,
                "round {round}: free space the session can spend must be the free \
                 space the file records"
            );
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
    }

    // The steady state: the last third of the run adds nothing. Deleting one
    // round's group makes room for the next round's, and the commit tail lands in
    // the space the previous tail vacated.
    let settled = sizes[sizes.len() * 2 / 3];
    let last = *sizes.last().unwrap();
    assert_eq!(
        last, settled,
        "a paged file under steady churn must stop growing (sizes by round: {sizes:?})"
    );

    let f = File::open(&path).unwrap();
    for round in ROUNDS - LIVE..ROUNDS {
        let g = f.group(&format!("g{round}")).unwrap();
        for name in ["a", "b"] {
            assert_eq!(g.dataset(name).unwrap().read::<i32>().unwrap(), rows);
        }
    }
    drop(f);
    file_space::assert_eof_matches_physical_size(&path);
}

/// A paged commit's tail (the rewritten extension and manager blocks) is
/// placed in space the file already had free, without opening a page for
/// itself at end-of-file.
///
/// The size test above states the consequence. This states the mechanism, which a
/// size assertion alone would not distinguish from the file simply having room to
/// spare. The tail does not settle at one fixed address (best fit picks whatever
/// hole suits as the free list shuffles), so what is asserted is that whatever
/// address it takes was free *before* the commit that wrote it, which is exactly
/// what it never was while the tail could only append.
#[test]
fn a_paged_commit_tail_is_placed_in_free_space() {
    const PAGE: u64 = 16384;
    let path = temp::temp_path("hdf5_pure_fs_paged_tail_reuse.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("seed").with_data::<i32>(&[0i32; 4]);
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
    );
    b.write(&path).unwrap();
    let start_len = std::fs::metadata(&path).unwrap().len();

    // Three commits that change nothing but one attribute and the tail the commit
    // has to rewrite regardless.
    for i in 0..3 {
        let (before, before_capacity) = {
            let bytes = std::fs::read(&path).unwrap();
            let file = File::open_rw(&path).unwrap();
            let capacity: u64 = storage::manager_and_extension_extents(&file, &bytes)
                .iter()
                .map(|range| range.length())
                .sum();
            (file.reusable_free_sections().unwrap(), capacity)
        };
        let f = File::open_rw(&path).unwrap();
        let ch = char::from(b'a' + u8::try_from(i).unwrap());
        f.root()
            .set_attr("n", AttrValue::AsciiString(ch.to_string().repeat(600)))
            .unwrap();
        f.commit().unwrap();
        let before_close = f.reusable_free_sections().unwrap();
        drop(f);

        let bytes = std::fs::read(&path).unwrap();
        let f = File::open_rw(&path).unwrap();
        let after_capacity: u64 = storage::manager_and_extension_extents(&f, &bytes)
            .iter()
            .map(|range| range.length())
            .sum();
        let managers: Vec<u64> = f
            .file_space_info()
            .unwrap()
            .expect("a persisting file records its managers")
            .manager_addrs()
            .iter()
            .filter_map(|&a| match a {
                hdf5_pure::DecodedRelativeAddress::Defined(addr) => Some(addr.get()),
                hdf5_pure::DecodedRelativeAddress::Undefined => None,
            })
            .collect();
        assert!(
            !managers.is_empty(),
            "commit {i}: the file has free space, so it has managers to place"
        );
        for addr in managers {
            let in_before_commit = before.sections().iter().any(|section| {
                addr >= section.address().get() && addr < section.end_address().get()
            });
            let in_before_close = before_close.sections().iter().any(|section| {
                addr >= section.address().get() && addr < section.end_address().get()
            });
            assert!(
                in_before_commit || in_before_close,
                "commit {i}: a manager block landed at {addr}, which was not free \
                 before commit ({before:?}) or before close ({before_close:?}) — the tail appended instead of \
                 reusing"
            );
        }
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            start_len,
            "commit {i}: rewriting the tail must not grow the file"
        );
        // Free bytes plus manager and extension allocations stay constant when the file does not grow.
        if i > 0 {
            let before_total = before.free_bytes();
            let after_total: u64 = f.reusable_space_stats().unwrap().reusable_free_bytes();
            assert_eq!(
                after_total + after_capacity,
                before_total + before_capacity,
                "commit {i}: rewriting the tail must conserve free space"
            );
        }
    }
    file_space::assert_eof_matches_physical_size(&path);
}

/// Across a sweep of layouts, a paged commit that rewrites only its tail
/// conserves free space exactly.
///
/// The tail is sized against the free lists it then draws from, so its length and
/// the hole it lands in determine each other, and the arithmetic settles
/// differently depending on how the file happens to be laid out: whether the
/// chosen hole is consumed whole or merely shrunk, whether the remainder changes
/// which manager records it. A single fixture exercises one of those settlements.
/// Sweeping the filler size walks the tail through many, and the invariant is the
/// same in all of them: what the new tail takes is what the old one gave back,
/// to the byte. A tail that reserved more room than it filled would leave the
/// difference recorded by nobody, and the total would drop.
#[test]
fn a_paged_tail_conserves_free_space_across_layouts() {
    const PAGE: u64 = 16384;
    for filler in 0..64usize {
        let path = temp::temp_path(&format!("hdf5_pure_fs_paged_sweep_{filler}.h5"));
        let mut b = FileBuilder::new();
        b.create_dataset("seed")
            .with_data::<i32>(&(0..100 + filler as i32).collect::<Vec<i32>>());
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::try_from(PAGE).unwrap()),
        );
        b.write(&path).unwrap();

        // The first commit settles the tail into the file's own free space. From
        // the second on, each tail replaces the previous one and nothing else
        // moves.
        //
        // `OnClose` for the same reason as the flat sweep below: what these
        // sessions are read for is the free space each one leaves recorded, and
        // the ordering `Always` buys with two or three `fsync`s a commit is not
        // something any assertion here looks at.
        let mut totals = Vec::new();
        for i in 0..3 {
            let f = File::open_rw_with_options(
                &path,
                FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
            )
            .unwrap();
            f.root().set_attr("n", AttrValue::I64(i)).unwrap();
            f.commit().unwrap();
            drop(f);
            totals.push(
                File::open(&path)
                    .unwrap()
                    .persisted_free_sections()
                    .unwrap()
                    .unwrap()
                    .free_bytes(),
            );
        }
        assert_eq!(
            totals[1], totals[2],
            "filler {filler}: rewriting the tail must conserve free space, not \
             quietly retire some of it (totals {totals:?})"
        );
    }
}
/// A paged file reuses a freed hole across a close, not only within one session
/// (issue #358, which reported the opposite).
///
/// `paged_commit_reuses_freed_space_within_its_page_type` deletes and re-adds in
/// one session, where the hole is in the list that session has been carrying. Here
/// the delete and the re-add are separate sessions, so the second one discovers the
/// hole only from the per-page-type managers it seeds its free list from on open,
/// the paged counterpart of `persisted_chunked_free_space_is_reused_after_a_reopen`.
#[test]
fn paged_free_space_is_reused_after_a_reopen() {
    const ELEMS: usize = 32768;
    let path = temp::temp_path("hdf5_pure_fs_paged_persist_reuse.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("big")
        .with_data::<f64>(&vec![1.0; ELEMS])
        .with_chunks(&[4096]);
    // Above `big`, and more than a page of it, so deleting `big` leaves an
    // interior hole, not a run reaching end-of-file that the commit
    // releases: sixteen elements landed in a low hole and left the pages
    // trailing after all.
    b.create_dataset("tail")
        .with_data::<f64>(&vec![9.0f64; CEILING_ELEMS])
        .with_chunks(&[4096]);
    b.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();

    {
        let s = session::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
    }
    {
        let s = session::open_rw(&path).unwrap();
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(ELEMS),
            "the reopened session must recover the freed dataset's pages"
        );
        s.root()
            .create_dataset("big2", |b| {
                b.with_data::<f64>(&vec![2.0; ELEMS]).with_chunks(&[4096]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    let end = std::fs::metadata(&path).unwrap().len();
    assert!(
        end < start + support::f64_data_bytes(ELEMS) / 4,
        "a reopened paged session should write into the pages the delete freed \
         (start={start}, end={end})"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("big2").unwrap().read::<f64>().unwrap(),
        vec![2.0; ELEMS]
    );
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        f.dataset("tail").unwrap().read::<f64>().unwrap(),
        vec![9.0f64; CEILING_ELEMS]
    );
}
