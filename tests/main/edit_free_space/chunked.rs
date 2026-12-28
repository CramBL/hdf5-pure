use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::MaxExtent;
use test_util::temp;
use test_util_hdf5::file_space;
use test_util_hdf5::session;

use super::support;

#[test]
fn deleting_filtered_chunked_dataset_reclaims_storage() {
    // A chunked, filtered (Fixed Array index) dataset's storage (chunk data
    // blocks plus the FAHD/FADB index) is reclaimed on delete. Deleting it
    // shrinks the file below its size with the dataset present, the survivor
    // stays byte-exact, and the file stays valid.
    let path = temp::temp_path("hdf5_pure_fs_chunked_filtered.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[42, 43, 44]);
    b.write(&path).unwrap();
    let size_keep_only = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root()
            .create_dataset("comp", |b| {
                b.with_data::<f64>(&vec![3.0; 4096])
                    .with_chunks(&[512])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
        s.commit().unwrap();
        let size_with_comp = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_with_comp > size_keep_only,
            "adding a chunked dataset should grow the file"
        );

        s.root().delete("comp").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_with_comp);
        let freed_bytes = s.reusable_space_stats().unwrap().reusable_free_bytes();
        assert!(
            freed_bytes > 0,
            "deleting the filtered chunked dataset should release reusable bytes"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete < size_with_comp,
            "deleting the chunked dataset should reclaim its storage \
             (was {size_with_comp}, now {size_after_delete})"
        );
        assert!(
            size_after_delete < size_keep_only + 4096,
            "deleting the filtered chunked dataset should truncate back near start \
             (start {size_keep_only}, now {size_after_delete})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![42, 43, 44]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("comp").unwrap_err(), "comp");
}

#[test]
fn deleting_unfiltered_chunked_dataset_truncates_fully() {
    // An unfiltered chunked dataset is laid out as one contiguous blob (chunk
    // data followed by the Fixed Array index, nothing between). Adding it at
    // end-of-file then deleting it in the same session reclaims the whole blob as
    // a trailing run, truncating the file back near its prior size on close.
    let path = temp::temp_path("hdf5_pure_fs_chunked_unfiltered.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        // 8 chunks of 512 f64 = 4096 bytes each.
        s.root()
            .create_dataset("big", |b| {
                b.with_data::<f64>(&vec![7.0; 4096]).with_chunks(&[512]);
            })
            .unwrap();
        s.commit().unwrap();
        let size_with_big = std::fs::metadata(&path).unwrap().len();
        assert!(size_with_big > size_start + 4096 * 8);

        s.root().delete("big").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_with_big);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(4096),
            "deleting the unfiltered chunked dataset should release all chunk bytes for reuse"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete + support::f64_data_bytes(4096) <= size_with_big,
            "closing after delete should reclaim the unfiltered chunk payload \
             (was {size_with_big}, now {size_after_delete})"
        );
        // The reclaimed blob formed a trailing run, so closing truncates the file
        // back near its starting size.
        assert!(
            size_after_delete < size_start + 4096,
            "deleting an unfiltered chunked dataset should truncate the file back \
             near its start (start {size_start}, after delete {size_after_delete})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("big").unwrap_err(), "big");
}

#[test]
fn deleting_paged_fixed_array_dataset_reclaims_storage() {
    // More than 1024 chunks puts the Fixed Array data block into its *paged*
    // layout (a page-init bitmap and per-page checksums). 1100 chunks of 16 f64
    // exercise that index-sizing path end to end: the whole index plus chunk
    // data is reclaimed on delete.
    let path = temp::temp_path("hdf5_pure_fs_paged_fa.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[7]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root()
            .create_dataset("paged", |b| {
                b.with_data::<f64>(&vec![1.0; 1100 * 16]).with_chunks(&[16]);
            })
            .unwrap(); // 1100 chunks > 1024 page size
        s.commit().unwrap();
        let size_with_paged = std::fs::metadata(&path).unwrap().len();

        s.root().delete("paged").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_with_paged);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(1100 * 16),
            "deleting the paged fixed-array dataset should release all chunk bytes for reuse"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete + support::f64_data_bytes(1100 * 16) <= size_with_paged,
            "deleting a paged fixed-array dataset should reclaim its storage \
             (was {size_with_paged}, now {size_after_delete})"
        );
        // The chunks and the index form one trailing run, so closing truncates
        // the file back near its start.
        assert!(size_after_delete < size_start + 4096);
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("paged").unwrap_err(), "paged");
}

#[test]
fn deleting_extensible_dataset_reclaims_storage() {
    // A dataset with an unlimited maximum dimension uses an Extensible Array chunk
    // index (EAHD/EAIB and, past the inline slots, data blocks). Deleting it
    // reclaims the whole index plus its chunk data.
    let path = temp::temp_path("hdf5_pure_fs_extensible.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[9]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        // 64 chunks of 64 f64: enough to spill past the index block's inline
        // slots into separate data blocks, exercising the data-block walk.
        s.root()
            .create_dataset("ext", |b| {
                b.with_data::<f64>(&vec![2.5; 4096])
                    .with_chunks(&[64])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
        s.commit().unwrap();
        let size_with_ext = std::fs::metadata(&path).unwrap().len();
        assert!(size_with_ext > size_start);

        s.root().delete("ext").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_with_ext);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(4096),
            "deleting the extensible dataset should release all chunk bytes for reuse"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete + support::f64_data_bytes(4096) <= size_with_ext,
            "deleting an extensible-array dataset should reclaim its storage \
             (was {size_with_ext}, now {size_after_delete})"
        );
        assert!(
            size_after_delete < size_start + 4096,
            "deleting the trailing extensible dataset should truncate back near start \
             (start {size_start}, now {size_after_delete})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![9]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("ext").unwrap_err(), "ext");
}

#[test]
fn deleting_single_chunk_dataset_reclaims_storage() {
    // A dataset whose single chunk covers the whole shape uses the single-chunk
    // index (the chunk address lives in the layout message, no separate index
    // structure). Deleting it reclaims that one chunk block.
    let path = temp::temp_path("hdf5_pure_fs_single_chunk.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[5, 6]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        // 1024 f64 = 8192 bytes in a single chunk, whose blob reclaims as one
        // trailing run.
        s.root()
            .create_dataset("one", |b| {
                b.with_data::<f64>(&vec![1.25; 1024]).with_chunks(&[1024]);
            })
            .unwrap(); // one chunk covers the whole dataset
        s.commit().unwrap();
        let size_with_one = std::fs::metadata(&path).unwrap().len();
        assert!(size_with_one > size_start + 8192);

        s.root().delete("one").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), size_with_one);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(1024),
            "deleting the single-chunk dataset should release its chunk bytes for reuse"
        );
        s.close().unwrap();
        let size_after_delete = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after_delete + support::f64_data_bytes(1024) <= size_with_one,
            "deleting a single-chunk dataset should reclaim its chunk \
             (was {size_with_one}, now {size_after_delete})"
        );
        // The 8192-byte chunk dominates, so closing truncates the file back near
        // its starting size.
        assert!(size_after_delete < size_start + 4096);
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![5, 6]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("one").unwrap_err(), "one");
}

#[test]
fn chunked_churn_within_session_stays_bounded() {
    // Repeatedly add then delete a sizable chunked dataset in one session. With
    // chunk + index reclaim and reuse the file must not grow without bound.
    let path = temp::temp_path("hdf5_pure_fs_chunked_churn.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&path).unwrap();

    let mut high_water = 0u64;
    {
        let s = File::open_rw(&path).unwrap();
        for i in 0..8 {
            s.root()
                .create_dataset("scratch", |b| {
                    b.with_data::<f64>(&vec![f64::from(i); 2048])
                        .with_chunks(&[256])
                        .with_deflate(DeflateLevel::Four);
                })
                .unwrap();
            s.commit().unwrap();
            high_water = high_water.max(std::fs::metadata(&path).unwrap().len());
            s.root().delete("scratch").unwrap();
            s.commit().unwrap();
        }
    }

    let final_size = std::fs::metadata(&path).unwrap().len();
    assert!(
        final_size < high_water,
        "chunked churn should reclaim space (peak {high_water}, final {final_size})"
    );

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), vec!["keep".to_owned()]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn deleting_subtree_with_chunked_members_reclaims() {
    // Deleting a group reclaims its chunked-dataset members' storage too (the
    // free walk descends the subtree).
    let path = temp::temp_path("hdf5_pure_fs_chunked_subtree.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1]);
    b.write(&path).unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let s = File::open_rw(&path).unwrap();
        s.root().create_group("grp").unwrap();
        s.root()
            .create_dataset("grp/a", |b| {
                b.with_data::<f64>(&vec![1.0; 4096]).with_chunks(&[512]);
            })
            .unwrap();
        s.root()
            .create_dataset("grp/b", |b| {
                b.with_data::<f64>(&vec![2.0; 2048])
                    .with_chunks(&[256])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
        s.commit().unwrap();
        let with_group = std::fs::metadata(&path).unwrap().len();

        s.root().delete("grp").unwrap();
        s.commit().unwrap();
        assert_eq!(s.file_size(), with_group);
        assert!(
            s.reusable_space_stats().unwrap().reusable_free_bytes()
                >= support::f64_data_bytes(4096),
            "deleting the chunked subtree should release member chunk bytes for reuse"
        );
        s.close().unwrap();
        let after = std::fs::metadata(&path).unwrap().len();
        assert!(
            after + support::f64_data_bytes(4096) <= with_group,
            "deleting a subtree with chunked members should reclaim them \
             (was {with_group}, now {after})"
        );
        assert!(
            after < size_start + 4096,
            "deleting the trailing chunked subtree should truncate back near start \
             (start {size_start}, now {after})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let file = File::open(&path).unwrap();
    test_util_hdf5::assertion::path_not_found(file.group("grp").unwrap_err(), "grp");
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1]
    );
}
#[test]
fn chunked_dataset_reuses_the_hole_a_chunked_delete_left() {
    const ELEMS: usize = 32768; // 256 KiB of raw data

    // The headline of issue #261. A chunked dataset's data region (chunk bytes
    // plus the index that addresses them) used to be *appended* unconditionally,
    // because its embedded addresses were computed from the end-of-file it was
    // about to land at. Sizing it before placing it lets it go into a freed region
    // instead, so delete-then-write of the same shape costs the file nothing.
    //
    // The hole is interior on purpose: `tail` sits above the deleted dataset, so
    // truncation cannot be what keeps the file small.
    let path = temp::temp_path("hdf5_pure_fs_chunked_reuse.h5");
    let mut b = FileBuilder::new();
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
        end < start + support::f64_data_bytes(ELEMS) / 10,
        "the replacement dataset should land in the hole the deleted one left, \
         not past it (start={start}, end={end})"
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
    test_util_hdf5::assertion::path_not_found(f.dataset("big").unwrap_err(), "big");
}

#[test]
fn filtered_chunked_dataset_reuses_freed_space() {
    const ELEMS: usize = 32768;

    // Same as above for a *filtered* dataset, whose compressed size is not known
    // until the pipeline has run: the placement is chosen from the compressed
    // set's size, so the filter pass still happens exactly once.
    let path = temp::temp_path("hdf5_pure_fs_chunked_reuse_filtered.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("big")
        .with_data::<f64>(&(0..ELEMS).map(|i| i as f64).collect::<Vec<f64>>())
        .with_chunks(&[4096])
        .with_deflate(DeflateLevel::Four);
    b.create_dataset("tail").with_data::<i32>(&[9; 16]);
    b.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();
    let hole = start; // an upper bound on what the deleted dataset can free

    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
        let after_delete = std::fs::metadata(&path).unwrap().len();
        s.root()
            .create_dataset("big2", |b| {
                b.with_data::<f64>(&(0..ELEMS).map(|i| i as f64).collect::<Vec<f64>>())
                    .with_chunks(&[4096])
                    .with_deflate(DeflateLevel::Four);
            })
            .unwrap();
        s.commit().unwrap();
        let end = std::fs::metadata(&path).unwrap().len();
        assert!(
            end < after_delete + hole / 10,
            "an identically filtered replacement should reuse the freed region \
             (after_delete={after_delete}, end={end})"
        );
    }

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(
        f.dataset("big2").unwrap().read::<f64>().unwrap(),
        (0..ELEMS).map(|i| i as f64).collect::<Vec<f64>>()
    );
    assert_eq!(
        f.dataset("tail").unwrap().read::<i32>().unwrap(),
        vec![9; 16]
    );
}

#[test]
fn reusing_a_chunked_hole_keeps_its_neighbors_byte_exact() {
    const ELEMS: usize = 16384;

    // Reuse writes over a dead interior region, so the test that matters is what
    // happens to the *live* bytes on either side of it. Both neighbors (one
    // below the hole, one above) must read back exactly, and every chunk of the
    // dataset written into the hole must too.
    let path = temp::temp_path("hdf5_pure_fs_chunked_reuse_neighbors.h5");
    let below: Vec<f64> = (0..2048).map(|i| f64::from(i) * 0.5).collect();
    let above: Vec<i32> = (0..2048).map(|i| i * 3).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("below").with_data::<f64>(&below);
    b.create_dataset("victim")
        .with_data::<f64>(&vec![7.0; ELEMS])
        .with_chunks(&[2048]);
    b.create_dataset("above").with_data::<i32>(&above);
    b.write(&path).unwrap();

    let replacement: Vec<f64> = (0..ELEMS).map(|i| (i % 97) as f64).collect();
    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("victim").unwrap();
        s.commit().unwrap();
        s.root()
            .create_dataset("fresh", |b| {
                b.with_data::<f64>(&replacement).with_chunks(&[2048]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    file_space::assert_eof_matches_physical_size(&path);
    let f = File::open(&path).unwrap();
    assert_eq!(f.dataset("below").unwrap().read::<f64>().unwrap(), below);
    assert_eq!(f.dataset("above").unwrap().read::<i32>().unwrap(), above);
    assert_eq!(
        f.dataset("fresh").unwrap().read::<f64>().unwrap(),
        replacement
    );
}
#[test]
fn persisted_chunked_free_space_is_reused_after_a_reopen() {
    const ELEMS: usize = 32768;

    // The cross-session case: one session deletes a chunked dataset, a *later*
    // one writes a fresh one. The second session learns about the hole only from
    // the on-disk managers it seeds its free list from, so this pins the seeding
    // and the chunked placement together.
    let path = temp::temp_path("hdf5_pure_fs_chunked_persist_reuse.h5");
    let mut b = FileBuilder::new();
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("big")
        .with_data::<f64>(&vec![1.0; ELEMS + 4096])
        .with_chunks(&[4096]);
    b.create_dataset("tail").with_data::<i32>(&[9; 16]);
    b.write(&path).unwrap();
    let start = std::fs::metadata(&path).unwrap().len();

    {
        let s = session::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
    }
    {
        let s = session::open_rw(&path).unwrap();
        s.root()
            .create_dataset("big2", |b| {
                b.with_data::<f64>(&vec![2.0; ELEMS]).with_chunks(&[4096]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    let end = std::fs::metadata(&path).unwrap().len();
    assert!(
        end < start + support::f64_data_bytes(ELEMS) / 10,
        "the second session should reuse the hole the first one persisted \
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
}
