use hdf5_pure::AddressRange;
use hdf5_pure::AttrValue;
use hdf5_pure::Chunk;
use hdf5_pure::ChunkIndex;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FreeSection;
use hdf5_pure::Layout;
use hdf5_pure::MaxExtent;
use hdf5_pure::MessageType;
use hdf5_pure::PhysicalAddress;
use hdf5_pure::SyncPolicy;
use hdf5_pure::UserblockSize;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::ExtensibleArrayHeaderLocator;
use hdf5_pure_format::__private::FormatWidths;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::plist::file_create::Sizeof;
use rstest::rstest;

use test_util::allocation_oracle::Coverage;
use test_util::allocation_oracle::Interval;
use test_util::userblock::Userblock;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::oracle;
use test_util_hdf5::native::absence;
use test_util_hdf5::session;
use test_util_hdf5::storage;

use super::support::{self, Driver};
use crate::test_util::file_space as oracle_test_util;

#[test]
fn we_read_c_library_persisted_free_space() {
    // libhdf5 writes a persisted FSM file with real free space (a deleted
    // dataset). hdf5-pure must follow the File Space Info manager addresses to the
    // on-disk FSHD/FSSE blocks and recover the freed sections.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_fsm.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: true,
                    threshold: 1,
                })
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((100,))
            .create("a")
            .unwrap()
            .write(&vec![1i32; 100])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((400,))
            .create("b")
            .unwrap()
            .write(&vec![2i32; 400])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((100,))
            .create("c")
            .unwrap()
            .write(&vec![3i32; 100])
            .unwrap();
        file.unlink("b").unwrap(); // frees b's storage into the persisted FSM
        file.close().unwrap();
    }

    let f = File::open(&path).unwrap();
    assert_eq!(
        f.file_space_settings()
            .unwrap()
            .map(|settings| settings.strategy()),
        Some(FileSpaceStrategy::FsmAggr)
    );
    assert!(f.file_space_info().unwrap().unwrap().persist());

    let free = f.persisted_free_sections().unwrap().unwrap();
    assert!(
        free.section_count() > 0,
        "expected persisted free sections from the deleted dataset"
    );
    // The freed regions are non-overlapping and account for real space (b held
    // 400 * 4 = 1600 bytes of raw data, freed as at least one large section).
    let total = free.free_bytes();
    assert!(
        total >= 1600,
        "freed space {total} should cover the dataset"
    );
    assert!(
        free.sections()
            .any(|section| section.length().get() >= 1600)
    );

    // Surviving datasets still read correctly alongside the persisted managers.
    assert_eq!(f.dataset("a").unwrap().read::<i32>().unwrap(), vec![1; 100]);
    assert_eq!(f.dataset("c").unwrap().read::<i32>().unwrap(), vec![3; 100]);
}

#[test]
fn c_library_reads_our_persisted_free_space() {
    // The mirror of `we_read_c_library_persisted_free_space`: hdf5-pure writes a
    // persisted file with real free space (a deleted dataset), and the reference
    // C library opens it, recovers the strategy, reads the survivors, and loads
    // the on-disk free-space managers we wrote.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_persisted.h5");

    // Create a persisted file, then free the interior dataset's storage in place.
    file_space::write_persisted_interior_hole(&path);

    // hdf5-pure's own reader recovers the persisted sections (covering "big").
    let ours = File::open(&path).unwrap();
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    assert!(
        total_ours >= 1600,
        "we persist the freed storage: {total_ours}"
    );
    drop(ours);

    // libhdf5 opens the same file: strategy and persist flag round-trip,
    // the survivors read byte-exact, and `H5Fget_freespace` parses our managers.
    let f = libhdf5::File::open(&path).unwrap();
    let strategy = f.create_plist().unwrap().get_file_space_strategy().unwrap();
    assert_eq!(
        strategy,
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold: 1,
        },
        "C library recovers our persisted FSM strategy"
    );
    assert_eq!(
        f.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 100]
    );
    assert_eq!(
        f.dataset("c").unwrap().read_raw::<i32>().unwrap(),
        vec![3; 100]
    );
    absence::assert_libhdf5_absent(&f.dataset("big").unwrap_err(), "big");

    // Loading the managers requires parsing our FSHD/FSSE blocks. The C library
    // reports at least the freed dataset's storage as free space.
    let free_c = f.free_space() as i64;
    assert!(
        free_c >= 1600,
        "C library loads our free-space managers and reports the freed space (got {free_c})"
    );
}

#[test]
fn c_library_accepts_reclaimed_v2_btree_chunk_storage_and_allocates_afterward() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2_btree_reclaim.h5");
    let raw_values = (0..40 * 40).collect::<Vec<i32>>();
    let filtered_values = vec![7i32; 40 * 40];
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: false,
                    persist: true,
                    threshold: 1,
                })
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((
                libhdf5::Extent::resizable(40),
                libhdf5::Extent::resizable(40),
            ))
            .chunk((4, 4))
            .create("raw")
            .unwrap()
            .write_raw(&raw_values)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((
                libhdf5::Extent::resizable(40),
                libhdf5::Extent::resizable(40),
            ))
            .chunk((4, 4))
            .deflate(6)
            .create("filtered")
            .unwrap()
            .write_raw(&filtered_values)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((4,))
            .create("keep")
            .unwrap()
            .write(&[1, 2, 3, 4])
            .unwrap();
        file.close().unwrap();
    }

    let (raw_bytes, filtered_bytes) = {
        let before = File::open(&path).unwrap();
        let raw = before.dataset("raw").unwrap();
        let filtered = before.dataset("filtered").unwrap();
        assert_eq!(raw.chunk_index().unwrap(), Some(ChunkIndex::BTreeV2));
        assert_eq!(filtered.chunk_index().unwrap(), Some(ChunkIndex::BTreeV2));
        let raw_bytes: u64 = raw.chunks().unwrap().iter().map(Chunk::storage_size).sum();
        let filtered_bytes: u64 = filtered
            .chunks()
            .unwrap()
            .iter()
            .map(Chunk::storage_size)
            .sum();
        (raw_bytes, filtered_bytes)
    };
    assert!(filtered_bytes < raw_bytes);

    {
        let session = session::open_rw(&path).unwrap();
        session.root().delete("raw").unwrap();
        session.root().delete("filtered").unwrap();
        session.commit().unwrap();
    }

    let ours = File::open(&path).unwrap();
    for name in ["raw", "filtered"] {
        let err = ours.dataset(name).unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, name);
    }
    assert_eq!(
        ours.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    let free_after_delete = ours.persisted_free_sections().unwrap().unwrap();
    let free_ours = free_after_delete.free_bytes();
    assert!(
        free_ours >= raw_bytes + filtered_bytes,
        "persisted free space {free_ours} must include every raw v2 B-tree chunk"
    );
    drop(ours);

    let c = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&c.dataset("raw").unwrap_err(), "raw");
    absence::assert_libhdf5_absent(&c.dataset("filtered").unwrap_err(), "filtered");
    assert_eq!(
        c.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert!(
        c.free_space() >= raw_bytes + filtered_bytes,
        "the C library must accept the persisted managers containing the reclaimed chunks"
    );
    drop(c);

    // libhdf5 allocates after it has loaded hdf5-pure's persisted managers.
    // The allocator may choose a reusable section or newly extended file space. This
    // crosscheck verifies that both libraries accept the resulting file.
    let reused = vec![11i32; 40 * 40];
    {
        let c = libhdf5::File::open_rw(&path).unwrap();
        c.new_dataset::<i32>()
            .shape((
                libhdf5::Extent::resizable(40),
                libhdf5::Extent::resizable(40),
            ))
            .chunk((4, 4))
            .create("reused")
            .unwrap()
            .write_raw(&reused)
            .unwrap();
        c.close().unwrap();
    }

    let after_reuse = File::open(&path).unwrap();
    let reused_dataset = after_reuse.dataset("reused").unwrap();
    assert_eq!(reused_dataset.chunks().unwrap().len(), 100);
    assert_eq!(reused_dataset.read::<i32>().unwrap(), reused);
}

#[test]
fn c_library_reads_managers_we_placed_mid_file() {
    // A file's first persisted free-space managers have no earlier free region to occupy,
    // which places them at end-of-file. Once a file has free space, later commits can place
    // managers in it (issue #358). libhdf5 then has to find the extension and managers
    // below live data and accept an `eoa_fsm_fsalloc` that spans the whole file. Several commits
    // ensure the final managers moved into space an earlier set vacated.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_persisted_mid_file.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("a").with_data::<i32>(&[1; 100]);
    // Freed below, and large enough that every tail these commits write fits in
    // what it leaves however the free list fragments.
    b.create_dataset("big").with_data::<i32>(&vec![7; 4000]);
    b.create_dataset("c").with_data::<i32>(&[3; 100]);
    b.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    b.write(&path).unwrap();
    let mut sizes = Vec::new();
    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("big").unwrap();
        s.commit().unwrap();
        for i in 0..4 {
            s.root().set_attr("n", AttrValue::I64(i)).unwrap();
            s.commit().unwrap();
            sizes.push(std::fs::metadata(&path).unwrap().len());
        }
        // A dataset larger than every hole, so it is written past everything and
        // the managers this commit rewrites, drawn from holes below it, end up
        // with live data above them whichever hole they land in.
        s.root()
            .create_dataset("above", |b| {
                b.with_data::<i32>(&vec![5; 8000]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    assert_eq!(
        sizes[1],
        *sizes.last().unwrap(),
        "each rewrite of the managers should land in space an earlier one left, \
         leaving the file the size it was (sizes {sizes:?})"
    );

    let ours = File::open(&path).unwrap();
    let managers: Vec<u64> = ours
        .file_space_info()
        .unwrap()
        .expect("a persisting file records its managers")
        .manager_addrs()
        .iter()
        .filter_map(|&a| match a {
            hdf5_pure::DecodedRelativeAddress::Defined(stored) => Some(stored.get()),
            hdf5_pure::DecodedRelativeAddress::Undefined => None,
        })
        .collect();
    assert!(!managers.is_empty(), "the file has free space to record");
    let Layout::Contiguous {
        storage: hdf5_pure::ContiguousStorage::Allocated(above),
        ..
    } = ours.dataset("above").unwrap().layout().unwrap()
    else {
        panic!("`above` is a contiguous dataset with allocated storage");
    };
    let above = above.get();
    for m in &managers {
        assert!(
            *m < above,
            "a manager at {m} should sit in a hole below the data appended after \
             it, at {above}"
        );
    }
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(ours);

    // libhdf5 reads the same file: survivors byte-exact, and its own
    // free-space total, which it can only get by parsing the managers we placed
    // mid-file, agrees with ours to the byte.
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 100]
    );
    assert_eq!(
        f.dataset("c").unwrap().read_raw::<i32>().unwrap(),
        vec![3; 100]
    );
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "the C library's free-space total must match the managers we wrote"
    );
    drop(f);

    // And *writes* to it. This is the path that consumes `eoa_fsm_fsalloc`: a
    // read-write open loads the free-space managers, frees the blocks holding
    // them, and takes the file's end-of-allocation back to that recorded value.
    // A reused tail records that value as the whole file, not as its own start.
    // Reading proves the C library parses what we wrote. Only this proves it acts
    // on it without losing the file.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.new_dataset::<i32>()
            .shape((30,))
            .create("added")
            .unwrap()
            .write(&(0..30).collect::<Vec<i32>>())
            .unwrap();
        f.close().unwrap();
    }
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("c").unwrap().read_raw::<i32>().unwrap(),
        vec![3; 100]
    );
    assert_eq!(
        f.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        (0..30).collect::<Vec<i32>>()
    );
    drop(f);
    // Our own reader survives the C library's rewrite of the same file.
    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("c").unwrap().read::<i32>().unwrap(),
        vec![3; 100]
    );
    assert_eq!(
        ours.dataset("above").unwrap().read::<i32>().unwrap(),
        vec![5; 8000]
    );
}

#[test]
fn libhdf5_reads_and_edits_a_reused_manager_with_spare_allocation() {
    const FILLER: usize = 18;
    const KEEP_LEN: usize = 20;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reused_manager_spare_allocation.h5");
    let seed = (0..100 + FILLER as i32).collect::<Vec<i32>>();
    let mut builder = FileBuilder::new();
    builder.create_dataset("seed").with_data::<i32>(&seed);
    for (index, len) in [256usize, 37, 91].into_iter().enumerate() {
        builder
            .create_dataset(&format!("scratch{index}"))
            .with_data::<i32>(&vec![7; len + FILLER]);
        builder
            .create_dataset(&format!("keep{index}"))
            .with_data::<i32>(&[9; KEEP_LEN]);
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
    let spare = {
        let file = open();
        file.root().delete("scratch2").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
        file_space::serialized_manager_padding(&path)
    };
    assert!(spare > 0, "the fixture must write an oversized allocation");
    let reader = File::open(&path).unwrap();
    let persisted_free = reader
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(reader);

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(native.free_space(), persisted_free);
    assert_eq!(
        native.dataset("seed").unwrap().read_raw::<i32>().unwrap(),
        seed
    );
    for index in 0..3 {
        assert_eq!(
            native
                .dataset(&format!("keep{index}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![9; KEEP_LEN]
        );
        absence::assert_libhdf5_absent(
            &native.dataset(&format!("scratch{index}")).unwrap_err(),
            &format!("scratch{index}"),
        );
    }
    native.close().unwrap();

    let added = (0..30).collect::<Vec<i32>>();
    let native = libhdf5::File::open_rw(&path).unwrap();
    native
        .new_dataset::<i32>()
        .shape((30,))
        .create("added")
        .unwrap()
        .write(&added)
        .unwrap();
    native.close().unwrap();

    let reader = File::open(&path).unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(reader.dataset("seed").unwrap().read::<i32>().unwrap(), seed);
    assert_eq!(
        native.dataset("seed").unwrap().read_raw::<i32>().unwrap(),
        seed
    );
    assert_eq!(
        reader.dataset("added").unwrap().read::<i32>().unwrap(),
        added
    );
    assert_eq!(
        native.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        added
    );
    for index in 0..3 {
        assert_eq!(
            reader
                .dataset(&format!("keep{index}"))
                .unwrap()
                .read::<i32>()
                .unwrap(),
            vec![9; KEEP_LEN]
        );
        assert_eq!(
            native
                .dataset(&format!("keep{index}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![9; KEEP_LEN]
        );
    }
    assert_eq!(
        native.free_space(),
        reader
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .free_bytes()
    );
}

#[rstest]
fn libhdf5_reads_its_file_after_an_edit_reuses_the_free_space_it_persisted(
    #[values(0, 512)] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_persisted_edited.h5");
    let freed = support::write_c_persisted_with_a_hole(
        &path,
        Driver::Sec2,
        Sizeof::Bytes8,
        Sizeof::Bytes8,
        userblock,
    );
    let stamped = Userblock::read(&path, usize::try_from(userblock).unwrap());
    let persisted = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert!(
        persisted.sections().any(|section| {
            section.address().get() == freed - userblock && section.length().get() == 1600
        }),
        "{persisted:?}"
    );

    let session = session::open_rw(&path).unwrap();
    let reusable = session.reusable_free_sections().unwrap();
    assert_eq!(reusable.section_count(), persisted.section_count());
    let mut stored_sections: Vec<_> = persisted.sections().copied().collect();
    stored_sections.sort_by_key(FreeSection::address);
    for (physical, stored) in reusable.sections().iter().zip(&stored_sections) {
        let physical_address: PhysicalAddress = physical.address();
        let stored_address: RelativeAddress = stored.address();
        assert_eq!(physical_address.get(), stored_address.get() + userblock);
        assert_eq!(physical.length(), stored.length());
    }
    session
        .root()
        .create_dataset("d", |builder| {
            builder.with_data::<i32>(&[9; 300]);
        })
        .unwrap();
    session.commit().unwrap();
    session.close().unwrap();
    let ours = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();

    let f = libhdf5::File::open(&path).unwrap();
    let d = f.dataset("d").unwrap();
    assert_eq!(
        file_space::libhdf5_contiguous_extent(&d),
        freed..freed + 1200
    );
    assert_eq!(d.read_raw::<i32>().unwrap(), vec![9; 300]);
    assert_eq!(
        f.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 400]
    );
    assert_eq!(
        f.dataset("big").unwrap().read_raw::<i32>().unwrap(),
        vec![4; 5000]
    );
    assert_eq!(f.free_space(), ours.free_bytes());
    support::assert_section_map(
        &ours,
        &file_space::libhdf5_free_sections(&f).unwrap(),
        f.size() - userblock,
    );
    drop(d);
    f.close().unwrap();
    stamped.assert_unchanged(&path);
}

#[rstest]
fn libhdf5_reads_relocated_persisted_free_space_and_writes_to_the_file(
    #[values(0, 512)] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_persisted_relocated.h5");
    let mut builder = FileBuilder::new();
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
        builder.with_userblock_content(b"relocated managers");
    }
    builder.create_dataset("a").with_data::<i32>(&[1; 100]);
    builder.create_dataset("b").with_data::<i32>(&[2; 400]);
    builder.create_dataset("c").with_data::<i32>(&[3; 100]);
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.write(&path).unwrap();
    let stamped = Userblock::read(&path, usize::try_from(userblock).unwrap());

    let first = session::open_rw(&path).unwrap();
    first.root().delete("b").unwrap();
    first.commit().unwrap();
    first.close().unwrap();
    let second = session::open_rw(&path).unwrap();
    second
        .root()
        .create_dataset("d", |builder| {
            builder.with_data::<i32>(&[9; 300]);
        })
        .unwrap();
    second.commit().unwrap();
    second.root().delete("c").unwrap();
    second.commit().unwrap();
    second.close().unwrap();
    let ours = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert!(ours.section_count() > 0);

    let f = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold: 1,
        }
    );
    assert_eq!(
        f.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1; 100]
    );
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![9; 300]
    );
    absence::assert_libhdf5_absent(&f.dataset("c").unwrap_err(), "c");
    assert_eq!(f.free_space(), ours.free_bytes());
    support::assert_section_map(
        &ours,
        &file_space::libhdf5_free_sections(&f).unwrap(),
        f.size() - userblock,
    );
    f.new_dataset::<i32>()
        .shape((50,))
        .create("e")
        .unwrap()
        .write(&[5; 50])
        .unwrap();
    f.close().unwrap();

    let reader = File::open(&path).unwrap();
    assert_eq!(
        reader.dataset("e").unwrap().read::<i32>().unwrap(),
        vec![5; 50]
    );
    assert_eq!(
        reader.dataset("d").unwrap().read::<i32>().unwrap(),
        vec![9; 300]
    );
    stamped.assert_unchanged(&path);
}

#[rstest]
#[case::settled_spare(1, true)]
#[case::no_sections(4_096, false)]
fn c_library_reads_our_fresh_persisting_file(#[case] threshold: u64, #[case] has_sections: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_fresh_persist.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(threshold),
    );
    b.write(&path).unwrap();

    let total_ours: u64 = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    assert_eq!(total_ours != 0, has_sections);

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: false,
            persist: true,
            threshold,
        }
    );
    assert_eq!(
        f.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    let free_c = f.free_space() as i64;
    assert_eq!(free_c as u64, total_ours);
}

/// A file the commit shortened by releasing the free run at its end is read back
/// by the reference library: data, strategy, and free-space total alike
/// (issue #418).
///
/// The release publishes a *smaller* end-of-file and then truncates the file to
/// it, so the two figures the C library cross-checks on open (the superblock's
/// end-of-file and the length of the file it is opening) move together, and the
/// free-space managers it parses must not list any section above either. `h5stat`
/// reads the same total through `H5Fget_freespace`, which can only report it
/// by loading the FSHD/FSSE blocks the release rewrote. A section pointing past
/// the shortened file would be one it hands to the next writer.
///
/// Both strategies, because the run is released in whole pages on a paged file
/// and in bytes on a flat one, and then the C library writes into the shortened
/// file and hdf5-pure reads the result.
#[test]
fn c_library_reads_our_file_after_a_release_shortened_it() {
    const ROWS: usize = 65536;

    let dir = tempfile::tempdir().unwrap();
    let payload: Vec<i32> = (0..ROWS as i32).collect();

    for (label, strategy, paged) in [
        ("flat", FileSpaceStrategy::FsmAggr, false),
        ("paged", FileSpaceStrategy::Page, true),
    ] {
        let path = dir.path().join(format!("ours_released_{label}.h5"));
        let mut b = FileBuilder::new();
        let settings = file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true).with_threshold(0)
        });
        b.with_file_space_settings(if paged {
            settings.with_page_size(FileSpacePageSize::try_from(16384).unwrap())
        } else {
            settings
        });
        b.create_dataset("keep").with_data::<i32>(&[1, 2, 3, 4]);
        b.write(&path).unwrap();

        let peak = {
            let file = File::open_rw(&path).unwrap();
            file.root()
                .create_group_with("scratch", |g| {
                    for c in 0..2 {
                        g.create_dataset(&format!("c{c}"), |b| {
                            b.with_data::<i32>(&payload)
                                .with_shape(&[ROWS as u64])
                                .with_chunks(&[512])
                                .with_maxshape(&[MaxExtent::unlimited()]);
                        });
                    }
                })
                .unwrap();
            file.commit().unwrap();
            let peak = file.file_size();
            file.root().delete("scratch").unwrap();
            file.commit().unwrap();
            file.close().unwrap();
            peak
        };

        let len = std::fs::metadata(&path).unwrap().len();
        assert!(
            len < peak / 4,
            "{label}: the delete should have released the end of the file (peak \
             {peak}, now {len})"
        );

        oracle_test_util::checkpoint(&path, &format!("tail-truncation-{label}"), "rust-close");
        let ours = File::open(&path).unwrap();
        assert_eq!(ours.file_size(), len, "{label}: superblock EOF matches");
        let free_ours = ours.persisted_free_sections().unwrap().unwrap();
        for section in free_ours.sections() {
            let address: RelativeAddress = section.address();
            let (addr, size) = (address.get(), section.length().get());
            assert!(
                addr + size <= len,
                "{label}: a persisted section [{addr}, {}) runs past the {len}-byte \
                 file",
                addr + size
            );
        }
        let total_ours = free_ours.free_bytes();
        drop(ours);

        let f = libhdf5::File::open(&path).unwrap();
        assert_eq!(
            f.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
            vec![1, 2, 3, 4],
            "{label}: the C library reads the survivor out of the shortened file"
        );
        let free_c = f.free_space() as i64;
        assert_eq!(
            free_c as u64, total_ours,
            "{label}: the C free-space total matches the managers the release rewrote"
        );
        drop(f);

        // And the C library writes into the shortened file, which hdf5-pure reads.
        {
            let f = libhdf5::File::open_rw(&path).unwrap();
            f.new_dataset::<f64>()
                .shape((4,))
                .create("extra")
                .unwrap()
                .write(&[1.0f64, 2.0, 3.0, 4.0])
                .unwrap();
            f.close().unwrap();
        }
        let ours = File::open(&path).unwrap();
        assert_eq!(
            ours.dataset("extra").unwrap().read::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0],
            "{label}: hdf5-pure reads what the C library added"
        );
        assert_eq!(
            ours.dataset("keep").unwrap().read::<i32>().unwrap(),
            vec![1, 2, 3, 4]
        );
    }
}

#[rstest]
#[case::flat(false)]
#[case::paged(true)]
fn c_library_reads_our_file_after_an_append_reused_free_space(#[case] paged: bool) {
    let dir = tempfile::tempdir().unwrap();
    let (label, strategy) = if paged {
        ("paged", FileSpaceStrategy::Page)
    } else {
        ("flat", FileSpaceStrategy::FsmAggr)
    };

    let payload: Vec<i32> = (0..768 * 1024).collect();

    let path = dir.path().join(format!("ours_append_reuse_{label}.h5"));
    let mut b = FileBuilder::new();
    let settings = file_space::build_settings(strategy, |managed| managed.with_persistence(true));
    b.with_file_space_settings(if paged {
        settings.with_page_size(FileSpacePageSize::try_from(16384).unwrap())
    } else {
        settings
    });
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3, 4]);
    b.write(&path).unwrap();

    let make_log = |file: &File, name: &str| {
        file.root()
            .create_dataset(name, |b| {
                b.with_data::<i32>(&[])
                    .with_shape(&[0])
                    .with_chunks(&[16384])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
        file.commit().unwrap();
    };

    let initial_free;
    {
        let file = File::open_rw(&path).unwrap();
        make_log(&file, "log");
        file.dataset("log").unwrap().append(&payload).unwrap();
        // The deleted dataset's storage is below a live dataset.
        file.root()
            .create_dataset("ceiling", |b| {
                b.with_data::<i32>(&[9, 9, 9]);
            })
            .unwrap();
        file.commit().unwrap();
        let after_first = std::fs::metadata(&path).unwrap().len();

        file.root().delete("log").unwrap();
        file.commit().unwrap();

        make_log(&file, "log2");
        let before = file.reusable_free_sections().unwrap();
        initial_free = Coverage::new(before.sections().iter().map(|section| {
            Interval::new(section.address().get(), section.length().get()).unwrap()
        }));
        assert!(!initial_free.is_empty());
        file.dataset("log2").unwrap().append(&payload).unwrap();
        file.close().unwrap();

        let after_second = std::fs::metadata(&path).unwrap().len();
        // The file growth must be less than half the payload's byte length.
        let payload_bytes = size_of_val(&payload[..]) as u64;
        assert!(
            after_second < after_first + payload_bytes / 2,
            "{label}: the second append should have reused the hole (was \
             {after_first}, now {after_second}, payload {payload_bytes} bytes)"
        );
    }

    let manager_bytes = oracle::assert_manager_metadata_bytes(&path);
    let bytes = std::fs::read(&path).unwrap();
    let ours = File::open(&path).unwrap();
    let live = append_reuse_live_extents(&ours, &bytes);
    storage::assert_unavailable(&ours, &live);
    assert_eq!(
        storage::manager_extents(&ours, &bytes)
            .iter()
            .map(|range| range.length())
            .sum::<u64>(),
        manager_bytes,
    );
    let live = Coverage::new(
        live.into_iter()
            .map(|range| Interval::new(range.start().get(), range.length()).unwrap()),
    );
    let report = ours.persisted_free_sections().unwrap().unwrap();
    let free =
        Coverage::new(report.sections().map(|section| {
            Interval::new(section.address().get(), section.length().get()).unwrap()
        }));
    assert!(initial_free.difference(&live).difference(&free).is_empty());
    if !paged {
        assert!(file_space::serialized_manager_padding(&path) > 0);
        assert_eq!(
            Coverage::new([Interval::new(0, ours.file_size()).unwrap()]).difference(&live),
            free,
        );
    }
    oracle_test_util::checkpoint(&path, &format!("append-reuse-{label}"), "rust-close");
    assert_eq!(
        ours.dataset("log2").unwrap().read::<i32>().unwrap(),
        payload
    );
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(ours);

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged,
            persist: true,
            threshold: 1,
        },
        "{label}: C library recovers our strategy after an append reused free space"
    );
    assert_eq!(
        f.dataset("log2").unwrap().read_raw::<i32>().unwrap(),
        payload,
        "{label}: the C library reads every value the reusing append wrote"
    );
    assert_eq!(
        f.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        f.dataset("ceiling").unwrap().read_raw::<i32>().unwrap(),
        vec![9, 9, 9]
    );
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "{label}: C free-space total matches the managers the reservation rewrote"
    );
    drop(f);

    // libhdf5 writes another dataset before hdf5-pure reads every survivor.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.new_dataset::<f64>()
            .shape((4096,))
            .create("c_added")
            .unwrap()
            .write(&vec![2.5f64; 4096])
            .unwrap();
        f.close().unwrap();
    }
    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("log2").unwrap().read::<i32>().unwrap(),
        payload,
        "{label}: the C library's own allocation must not have landed on live chunks"
    );
    assert_eq!(
        ours.dataset("c_added").unwrap().read::<f64>().unwrap(),
        vec![2.5f64; 4096]
    );
    assert_eq!(
        ours.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        ours.dataset("ceiling").unwrap().read::<i32>().unwrap(),
        [9, 9, 9]
    );
    ours.close().unwrap();
}

/// Returns absolute offsets and lengths for the append fixture's complete live allocations.
///
/// Includes unused section-list capacity. The `log2` dataset must use an Extensible Array index
/// without secondary blocks.
fn append_reuse_live_extents(file: &File, bytes: &[u8]) -> Vec<AddressRange<PhysicalAddress>> {
    let mut extents = storage::file_metadata_extents(file, bytes);
    for dataset in ["keep", "ceiling", "log2"] {
        extents.extend(storage::header_extents(
            file,
            bytes,
            storage::root_object_address(file, bytes, dataset),
        ));
        extents.extend(
            file_space::raw_extents(file, dataset)
                .into_iter()
                .map(|range| {
                    AddressRange::new(PhysicalAddress::new(range.start), range.end - range.start)
                        .unwrap()
                }),
        );
    }
    let widths = FormatWidths {
        offsets: file.superblock().offset_size(),
        lengths: file.superblock().length_size(),
    };
    let header = hdf5_pure_metadata::__private::object_header::parse_with_base(
        bytes,
        AccessMode::ReadOnly,
        usize::try_from(storage::root_object_address(file, bytes, "log2").get()).unwrap(),
        widths,
        file.superblock().base_address(),
    )
    .unwrap();
    let layout = header
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    let DataLayout::Chunked {
        index:
            ChunkIndexLayout::ExtensibleArray {
                address: Some(address),
                ..
            },
        ..
    } = DataLayout::decode_prefix(&layout.data, widths)
        .unwrap()
        .into_value()
        .into_layout()
    else {
        panic!("expected an allocated Extensible Array index")
    };
    let region = |range: FileRange| {
        FileRegion::new(
            range,
            &bytes[usize::try_from(range.start().get()).unwrap()
                ..usize::try_from(range.end().get()).unwrap()],
        )
        .unwrap()
    };
    let locator =
        ExtensibleArrayHeaderLocator::new(widths, file.superblock().base_address(), address);
    let array = locator
        .parse(region(locator.parse_range().unwrap()))
        .unwrap();
    extents.push(array.range().range());
    let index = array.index_block().unwrap();
    extents.push(index.range().range());
    let index = index.parse(region(index.parse_range())).unwrap();
    assert_eq!(index.super_blocks().count(), 0);
    for block in index.data_blocks() {
        let block = block.unwrap();
        let range = block.range();
        block.parse(region(block.parse_range())).unwrap();
        extents.push(range.range());
    }
    extents
}
