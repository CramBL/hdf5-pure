use hdf5_pure::AttrValue;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FreeSection;
use hdf5_pure::SyncPolicy;
use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_format::__private::NUM_FILE_FSM_MANAGERS;
use test_util::file_space_info;
use test_util::free_space;
use test_util::temp;
use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::session;
use test_util_hdf5::storage;

#[test]
fn persisted_chunked_reclaim_is_disjoint_and_reusable() {
    // With persistence on, deleting a chunked dataset records its storage as
    // free sections that stay disjoint and are reused across reopen.
    let path = temp::temp_path("hdf5_pure_fs_chunked_persist.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1; 50]);
    b.create_dataset("comp")
        .with_data::<f64>(&vec![3.0; 4096])
        .with_chunks(&[512])
        .with_deflate(DeflateLevel::Six);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    {
        let s = session::open_rw(&path).unwrap();
        s.root().delete("comp").unwrap();
        s.commit().unwrap();
    }
    file_space::assert_eof_matches_physical_size(&path);

    let f = File::open(&path).unwrap();
    assert!(f.file_space_info().unwrap().unwrap().persist());
    let free = f.persisted_free_sections().unwrap().unwrap();
    let mut sections: Vec<_> = free.sections().copied().collect();
    sections.sort_by_key(FreeSection::address);
    for w in sections.windows(2) {
        assert!(
            w[0].end_address() <= w[1].address(),
            "persisted free regions must be disjoint after a chunked delete: {free:?}"
        );
    }
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1; 50]
    );
    test_util_hdf5::assertion::path_not_found(f.dataset("comp").unwrap_err(), "comp");
}

#[test]
fn persisted_free_space_survives_reopen_and_is_reused() {
    // A file created with persist = true keeps its freed space recorded on disk
    // (the FSHD/FSSE managers), so a freed region survives close/reopen and a
    // later session reuses it without growing the file. This is the cross-
    // session counterpart to the within-session reuse above.
    let path = temp::temp_path("hdf5_pure_fs_persist_roundtrip.h5");
    file_space::write_persisted_interior_hole(&path);

    // Session 1 deleted "big" and persisted its storage as free space.
    file_space::assert_eof_matches_physical_size(&path);

    // A fresh reader recovers the persisted free space across the reopen, and the
    // surviving datasets stay byte-exact alongside the on-disk managers.
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.file_space_settings()
            .unwrap()
            .map(|settings| settings.strategy()),
        Some(FileSpaceStrategy::FsmAggr)
    );
    assert!(f.file_space_info().unwrap().unwrap().persist());
    let free = f.persisted_free_sections().unwrap().unwrap();
    let total = free.free_bytes();
    assert!(
        total >= 1600
            && free
                .sections()
                .any(|section| section.length().get() >= 1600),
        "the deleted dataset's storage is persisted as a free section: {free:?}"
    );
    assert_eq!(f.dataset("a").unwrap().read::<i32>().unwrap(), vec![1; 100]);
    assert_eq!(f.dataset("c").unwrap().read::<i32>().unwrap(), vec![3; 100]);
    test_util_hdf5::assertion::path_not_found(f.dataset("big").unwrap_err(), "big");
    drop(f);

    // Session 2: opening seeds the free list from the persisted managers, so a
    // new dataset reuses the freed hole without appending its data at EOF.
    let eof_before = std::fs::metadata(&path).unwrap().len();
    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&[9; 300]);
            })
            .unwrap(); // 1200 bytes, fits the hole
        s.commit().unwrap();
    }
    file_space::assert_eof_matches_physical_size(&path);
    let eof_after = std::fs::metadata(&path).unwrap().len();
    assert!(
        eof_after < eof_before + 1200,
        "the new dataset should reuse the persisted free hole, not grow the file \
         by its full size (before={eof_before} after={eof_after})"
    );

    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().read::<i32>().unwrap(), vec![9; 300]);
    assert_eq!(f.dataset("a").unwrap().read::<i32>().unwrap(), vec![1; 100]);
    assert_eq!(f.dataset("c").unwrap().read::<i32>().unwrap(), vec![3; 100]);
    // Persistence remains armed: the file still records its free space on disk.
    assert!(f.file_space_info().unwrap().unwrap().persist());
}
#[test]
fn a_version_0_message_s_persisted_free_space_is_recovered_and_reused() {
    let path = temp::temp_path("hdf5_pure_fs_persist_version_0.h5");
    file_space::write_persisted_interior_hole(&path);
    let (extension, version_1, free) = {
        let f = File::open(&path).unwrap();
        (
            f.superblock()
                .base_address()
                .resolve(f.superblock().superblock_extension_address().unwrap())
                .unwrap()
                .get(),
            f.file_space_info().unwrap().unwrap(),
            f.persisted_free_sections().unwrap().unwrap(),
        )
    };
    let (version_0_managers, unused) = version_1
        .manager_addrs()
        .split_at(file_space_info::VERSION_0_MANAGERS);
    assert_eq!(
        unused,
        [hdf5_pure::DecodedRelativeAddress::Undefined;
            NUM_FILE_FSM_MANAGERS - file_space_info::VERSION_0_MANAGERS]
    );
    let v0_raw_managers: Vec<u64> = version_0_managers
        .iter()
        .map(|&m| match m {
            hdf5_pure::DecodedRelativeAddress::Defined(addr) => addr.get(),
            hdf5_pure::DecodedRelativeAddress::Undefined => u64::MAX,
        })
        .collect();
    file_space_info::replace_message(
        &path,
        extension,
        &file_space_info::version_0(
            Widths::EIGHT,
            file_space_info::ALL_PERSIST,
            version_1.threshold(),
            &v0_raw_managers,
        ),
    );

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.file_space_info().unwrap(),
        Some(
            FileSpaceInfoFields {
                strategy: FileSpaceStrategy::FsmAggr,
                persist: true,
                threshold: 1,
                version_1: None,
                manager_addrs: version_0_managers.to_vec(),
            }
            .build()
        )
    );
    assert_eq!(
        f.persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .copied()
            .collect::<Vec<_>>(),
        free.sections().copied().collect::<Vec<_>>()
    );
    drop(f);

    let eof_before = std::fs::metadata(&path).unwrap().len();
    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&[9; 300]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    file_space::assert_eof_matches_physical_size(&path);
    let eof_after = std::fs::metadata(&path).unwrap().len();
    assert!(
        eof_after < eof_before + 1200,
        "the new dataset reuses the free space the version 0 message persists \
         (before={eof_before} after={eof_after})"
    );
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("d").unwrap().read::<i32>().unwrap(), vec![9; 300]);
    assert_eq!(f.dataset("a").unwrap().read::<i32>().unwrap(), vec![1; 100]);
    assert_eq!(f.dataset("c").unwrap().read::<i32>().unwrap(), vec![3; 100]);
    assert!(f.file_space_info().unwrap().unwrap().persist());
}

#[test]
fn persisted_managers_stay_consistent_across_many_commits() {
    // Several persisting commits in a row: each supersedes the previous on-disk
    // managers and extension, recording them as free, so the file stays valid and
    // its tracked free space never double-counts or loses a region. Both this
    // crate and a fresh reader must agree on the result after every step.
    let path = temp::temp_path("hdf5_pure_fs_persist_multi.h5");
    let mut b = FileBuilder::new();
    for i in 0..6 {
        b.create_dataset(&format!("d{i}"))
            .with_data::<i32>(&vec![i; 200]);
    }
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    // Churn across multiple sessions: delete some, add some, each its own commit.
    for round in 0..4 {
        {
            let s = session::open_rw(&path).unwrap();
            s.root().delete(&format!("d{round}")).unwrap();
            s.root()
                .create_dataset(&format!("n{round}"), |b| {
                    b.with_data::<i32>(&vec![100 + round; 150]);
                })
                .unwrap();
            s.commit().unwrap();
        } // release the editor's lock before reading the file back
        // Free regions never overlap and the file remains valid after each round.
        file_space::assert_eof_matches_physical_size(&path);
        let f = File::open(&path).unwrap();
        assert!(f.file_space_info().unwrap().unwrap().persist());
        let free = f.persisted_free_sections().unwrap().unwrap();
        let mut sections: Vec<_> = free.sections().copied().collect();
        sections.sort_by_key(FreeSection::address);
        for w in sections.windows(2) {
            assert!(
                w[0].end_address() <= w[1].address(),
                "persisted free regions must be disjoint: {free:?}"
            );
        }
    }

    // Every surviving dataset reads back byte-exact.
    let f = File::open(&path).unwrap();
    for i in 4..6 {
        assert_eq!(
            f.dataset(&format!("d{i}")).unwrap().read::<i32>().unwrap(),
            vec![i; 200]
        );
    }
    for round in 0..4 {
        assert_eq!(
            f.dataset(&format!("n{round}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            vec![100 + round; 150]
        );
    }
    test_util_hdf5::assertion::path_not_found(f.dataset("d0").unwrap_err(), "d0");
}
#[test]
fn corrupt_persisted_section_is_skipped_not_fatal() {
    // A malformed free-space manager must not be trusted blindly: if a persisted
    // section claims a region past end-of-file, seeding it and later handing it
    // out would write out of bounds. The editor skips such a section instead, so
    // the open + commit still succeeds and the live data stays intact.
    let path = temp::temp_path("hdf5_pure_fs_persist_corrupt.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[5; 50]);
    b.create_dataset("victim").with_data::<i32>(&[6; 300]); // 1200-byte data block
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();
    {
        let s = session::open_rw(&path).unwrap();
        s.root().delete("victim").unwrap(); // frees the largest tracked section
        s.commit().unwrap();
    }

    // Find the largest persisted free section, then corrupt its offset to an
    // out-of-bounds address. FSSE groups sections by size, each group being a
    // `count`, a `size`, then `count` `(offset, class)` pairs. Locate the largest
    // section's `size` field and rewrite the offset that follows it. (Counts and
    // sizes are 1 and 8 bytes here.)
    let big_len = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .sections()
        .map(|section| section.length().get())
        .max()
        .expect("the deletion left a persisted free section");
    let mut bytes = std::fs::read(&path).unwrap();
    let file_len = bytes.len() as u64;
    let fsse = test_util::bytes::find_signature(&bytes, free_space::SECTIONS_SIGNATURE)
        .expect("a persisted file with a freed section has an FSSE block");
    // Past the block's signature(4), version(1) and manager address(8) sit the
    // sections themselves, each a size then an offset.
    let sections = fsse + 13;
    let size_pos = sections
        + test_util::bytes::find_signature(&bytes[sections..], &big_len.to_le_bytes())
            .expect("the largest section's size field is in the FSSE block");
    test_util::bytes::set_slice_at(&mut bytes, size_pos + 8, &(file_len + 4096).to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    // Add a dataset large enough that only the (corrupt) largest region could
    // satisfy it: without the bounds guard, the allocator would pick that region
    // and `write_at` an out-of-bounds address, panicking. The guard skips it, so
    // the data is appended instead and the commit succeeds.
    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&[9; 250]);
            })
            .unwrap(); // 1000 bytes
        s.commit().unwrap();
    }
    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![5; 50]
    );
    assert_eq!(
        f.dataset("added").unwrap().read::<i32>().unwrap(),
        vec![9; 250]
    );
}
#[test]
fn a_reused_flat_manager_tail_preserves_its_spare_allocation_across_reopen() {
    const FILLER: usize = 18;
    const KEEP_LEN: usize = 20;

    let path = temp::temp_path("hdf5_pure_fs_flat_tail_allocated_suffix.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("seed")
        .with_data::<i32>(&(0..100 + FILLER as i32).collect::<Vec<i32>>());
    for (index, len) in [256usize, 37, 91].into_iter().enumerate() {
        builder
            .create_dataset(&format!("scratch{index}"))
            .with_data::<i32>(&vec![7i32; len + FILLER]);
        builder
            .create_dataset(&format!("keep{index}"))
            .with_data::<i32>(&[9i32; KEEP_LEN]);
    }
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.write(&path).unwrap();

    let open = || {
        File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap()
    };

    {
        let file = open();
        file.root().delete("scratch0").unwrap();
        file.root().delete("scratch1").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    let spare_tail = {
        let file = open();
        file.root().delete("scratch2").unwrap();
        file.commit().unwrap();
        let physical_size = std::fs::metadata(&path).unwrap().len();
        file.close().unwrap();
        let spare = file_space::serialized_manager_padding(&path);
        assert!(
            spare > 0,
            "moving the persisted manager off the file tail must produce serialized section-list padding"
        );
        let bytes = std::fs::read(&path).unwrap();
        let reader = File::open(&path).unwrap();
        let manager_bytes: u64 = storage::manager_extents(&reader, &bytes)
            .iter()
            .map(|range| range.length())
            .sum();
        reader.close().unwrap();
        assert!(
            manager_bytes > spare,
            "the padding must be part of a larger manager allocation"
        );
        (spare, physical_size)
    };
    let (_, size_with_spare_tail) = spare_tail;

    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        size_with_spare_tail,
        "closing the writer must preserve the complete tail allocation"
    );
    let reader = File::open(&path).unwrap();
    let persisted_free: u64 = reader
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(reader);

    let reopened = open();
    let recovered = reopened.reusable_space_stats().unwrap();
    assert_eq!(
        recovered.reusable_free_bytes(),
        persisted_free,
        "reopen must recover the same reusable free-space total"
    );

    reopened
        .root()
        .set_attr("n", AttrValue::I64(10_000))
        .unwrap();
    reopened.commit().unwrap();
    assert!(
        std::fs::metadata(&path).unwrap().len() <= size_with_spare_tail,
        "rewriting the recovered manager tail should reuse its complete previous allocation"
    );
    reopened.close().unwrap();

    file_space::assert_eof_matches_physical_size(&path);
    let final_reader = File::open(&path).unwrap();
    assert_eq!(
        final_reader.dataset("seed").unwrap().read::<i32>().unwrap(),
        (0..100 + FILLER as i32).collect::<Vec<i32>>()
    );
    for index in 0..3 {
        assert_eq!(
            final_reader
                .dataset(&format!("keep{index}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            vec![9; KEEP_LEN]
        );
        let path = format!("scratch{index}");
        let err = final_reader.dataset(&path).unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, &path);
    }
}

/// A **non-paged** persisting file's commit tail (the rewritten extension and
/// its one `FSHD`/`FSSE` pair) is placed in space an earlier commit freed, the
/// same way the paged tail above is (issue #358).
///
/// The paged tail learned this first (issue #286). The flat one kept appending,
/// so every commit grew the file by a tail and freed its predecessor's, and a
/// `FileSpaceStrategy::FsmAggr` file under churn climbed forever while reporting
/// all of it as reusable. As above, the address is not fixed (best fit picks
/// whatever hole suits), so what is asserted is that the manager landed where the
/// file was already free, which is what it never was while the tail could only
/// append.
#[test]
fn a_persisting_commit_tail_is_placed_in_free_space() {
    let path = temp::temp_path("hdf5_pure_fs_flat_tail_reuse.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("seed").with_data::<i32>(&[0i32; 4]);
    b.create_dataset("scratch").with_data::<i32>(&[7i32; 256]);
    // A live object above the hole, so the deletion below leaves an interior hole,
    // not a run reaching end-of-file.
    b.create_dataset("ceiling").with_data::<i32>(&[9i32; 4]);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    // The hole the tail will move into: a fresh file has none, so the first tail
    // has nowhere to go but end-of-file.
    {
        let f = File::open_rw(&path).unwrap();
        f.root().delete("scratch").unwrap();
        f.commit().unwrap();
    }
    let start_len = std::fs::metadata(&path).unwrap().len();

    // Three commits that change nothing but one attribute and the tail the commit
    // has to rewrite regardless.
    for i in 0..3 {
        let before = File::open(&path)
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap();
        let f = File::open_rw(&path).unwrap();
        let ch = char::from(b'a' + u8::try_from(i).unwrap());
        f.root()
            .set_attr("n", AttrValue::AsciiString(ch.to_string().repeat(600)))
            .unwrap();
        f.commit().unwrap();
        let before_close = f.reusable_free_sections().unwrap();
        drop(f);

        let f = File::open(&path).unwrap();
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
            "commit {i}: the file has free space, so it has a manager to place"
        );
        for addr in managers {
            let in_before_commit = before.sections().any(|section| {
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
    }

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("seed").unwrap().read::<i32>().unwrap(), [0; 4]);
    assert_eq!(f.dataset("ceiling").unwrap().read::<i32>().unwrap(), [9; 4]);
}

/// The consequence of the test above, on the workload the issue describes: a
/// non-paged persisting file under delete-and-recreate churn stops growing
/// (issue #358).
///
/// Shaped like [`paged_churn_reaches_a_steady_size`]: the file may reach whatever
/// size its live data and layout need over the first rounds, but once the
/// workload is in its steady state it may not keep climbing. A tail appended per
/// commit is what climbing looks like from the outside: about 590 bytes a round
/// here, forever, with every one of them recorded as free.
#[test]
fn persisting_churn_reaches_a_steady_size() {
    const ROUNDS: usize = 20;
    const LIVE: usize = 2;

    let path = temp::temp_path("hdf5_pure_fs_flat_churn.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("seed").with_data::<i32>(&[0i32; 4]);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();

    let rows: Vec<i32> = (0..500).map(|i| i % 97).collect();
    let mut sizes = Vec::new();
    for round in 0..ROUNDS {
        // A fresh session per round, so each round's tail is placed from the free
        // list a reopen seeds out of the on-disk managers, not from one the
        // session has been carrying.
        {
            let f = File::open_rw(&path).unwrap();
            f.root().create_group(&format!("g{round}")).unwrap();
            f.commit().unwrap();
            let g = f.group(&format!("g{round}")).unwrap();
            for name in ["a", "b"] {
                g.create_dataset(name, |b| {
                    b.with_data::<i32>(&rows);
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
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
    }

    let settled = sizes[sizes.len() * 2 / 3];
    let last = *sizes.last().unwrap();
    assert_eq!(
        last, settled,
        "a persisting file under steady churn must stop growing (sizes by round: {sizes:?})"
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

/// Across a sweep of layouts, a non-paged persisting file whose commits rewrite
/// only the tail holds its size (issue #358).
///
/// The flat counterpart of [`a_paged_tail_conserves_free_space_across_layouts`],
/// asserting size, not the free-space total, because the two say different
/// things here: the flat tail may take a few more bytes than its blocks fill, so
/// consecutive commits legitimately record totals a section record apart, while
/// the file's *size* may not move at all once a tail is landing in free space.
///
/// A single fixture reaches one settlement of an arithmetic that depends on the
/// whole free list (the tail's length and the hole it lands in determine each
/// other), so this sweeps the filler size and the file carries three holes, not
/// one, which is what makes the settlement turn over as the tail moves. The
/// difference that buys is measured: requiring the tail to fill its reservation
/// exactly leaves `a_persisting_commit_tail_is_placed_in_free_space` passing, and
/// fails here from filler 18 on, where the file gains a tail per commit again.
#[test]
fn a_persisting_tail_holds_its_size_across_layouts() {
    for filler in 0..64usize {
        let path = temp::temp_path(&format!("hdf5_pure_fs_flat_sweep_{filler}.h5"));
        let mut b = FileBuilder::new();
        b.create_dataset("seed")
            .with_data::<i32>(&(0..100 + filler as i32).collect::<Vec<i32>>());
        // Three holes of unrelated sizes, not one, so the free list the
        // tail is sized against has several sections and its length turns over as
        // the tail moves between them.
        for (i, len) in [256usize, 37, 91].into_iter().enumerate() {
            b.create_dataset(&format!("scratch{i}"))
                .with_data::<i32>(&vec![7i32; len + filler]);
            b.create_dataset(&format!("keep{i}"))
                .with_data::<i32>(&[9i32; 4]);
        }
        b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
        b.write(&path).unwrap();

        // Nine sessions per filler, 576 across the sweep, and what each one is
        // read for is the size of the file it leaves behind. `SyncPolicy::Always`
        // would spend two or three `fsync`s per commit establishing an ordering
        // no assertion here looks at. `OnClose` defers durability
        // synchronization until close, where each session finalizes its
        // persisted managers and file length before the size is read.
        let open = |path: &std::path::Path| {
            File::open_rw_with_options(
                path,
                FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
            )
            .unwrap()
        };

        for i in 0..3 {
            let f = open(&path);
            f.root().delete(&format!("scratch{i}")).unwrap();
            f.commit().unwrap();
        }

        // The first of these settles the tail into a hole. From the second on,
        // each commit replaces an earlier tail and nothing else moves.
        let mut sizes = Vec::new();
        for i in 0..6 {
            let f = open(&path);
            f.root().set_attr("n", AttrValue::I64(i)).unwrap();
            f.commit().unwrap();
            drop(f);
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
        assert_eq!(
            sizes[1],
            *sizes.last().unwrap(),
            "filler {filler}: rewriting the tail must not grow the file (sizes {sizes:?})"
        );
        file_space::assert_eof_matches_physical_size(&path);
    }
}
