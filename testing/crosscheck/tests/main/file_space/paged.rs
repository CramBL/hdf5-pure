use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FreeSection;
use hdf5_pure::MaxExtent;
use hdf5_pure::PhysicalAddress;
use hdf5_pure::SyncPolicy;
use hdf5_pure::UserblockSize;
use hdf5_pure_core::RelativeAddress;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::types::{FixedUnicode, TypeDescriptor};
use rstest::rstest;

use test_util::userblock::Userblock;
use test_util_hdf5::file_space;
use test_util_hdf5::native::absence;
use test_util_hdf5::paged;
use test_util_hdf5::session;

use super::support::{self, PAGE_SIZE};

#[rstest]
fn libhdf5_reads_its_paged_file_after_an_edit_reuses_the_free_space_it_persisted(
    #[values(0, PAGE_SIZE)] userblock: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_paged_persisted_edited.h5");
    support::write_c_paged(&path, userblock, 1, C_PAGED_DATASETS);
    let file = libhdf5::File::open_rw(&path).unwrap();
    let freed = file.dataset("b").unwrap().offset().unwrap();
    file.unlink("b").unwrap();
    file.close().unwrap();
    let stamped = Userblock::read(&path, usize::try_from(userblock).unwrap());
    let file = File::open(&path).unwrap();
    let persisted = file.persisted_free_sections().unwrap().unwrap();
    let big = file_space::contiguous_extent(&file, "big");
    drop(file);
    let last_page_of_big = (
        big.end - userblock,
        PAGE_SIZE - (big.end - userblock) % PAGE_SIZE,
    );
    assert_eq!(
        persisted.sections().any(|section| {
            section.address().get() == last_page_of_big.0
                && section.length().get() == last_page_of_big.1
        }),
        libhdf5::library_version() < (1, 12, 0),
        "{persisted:?}"
    );

    let session = session::open_rw(&path).unwrap();
    let reusable = session.reusable_free_sections().unwrap();
    let mut recovered: Vec<_> = persisted
        .sections()
        .copied()
        .filter(|section| {
            section.address().get() != last_page_of_big.0
                || section.length().get() != last_page_of_big.1
        })
        .collect();
    recovered.sort_by_key(FreeSection::address);
    assert_eq!(reusable.section_count(), recovered.len());
    for (physical, stored) in reusable.sections().iter().zip(&recovered) {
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
    for (value, &(name, len, _)) in (1..)
        .zip(C_PAGED_DATASETS)
        .filter(|&(_, &(name, ..))| name != "b")
    {
        assert_eq!(
            f.dataset(name).unwrap().read_raw::<i32>().unwrap(),
            vec![value; len],
            "{name}"
        );
    }
    assert_eq!(f.free_space(), ours.free_bytes());
    support::assert_section_map(
        &ours,
        &file_space::libhdf5_free_sections(&f).unwrap(),
        f.size() - userblock,
    );
    drop(d);
    f.close().unwrap();

    let f = libhdf5::File::open_rw(&path).unwrap();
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
fn libhdf5_reads_and_writes_our_edited_paged_file(#[values(0, PAGE_SIZE)] userblock: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_edited.h5");
    let mut builder = FileBuilder::new();
    if userblock > 0 {
        builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
        builder.with_userblock_content(b"paged managers");
    }
    builder.create_dataset("a").with_data::<i32>(&[1; 100]);
    builder.create_dataset("b").with_data::<i32>(&[2; 400]);
    builder.create_dataset("c").with_data::<i32>(&[3; 100]);
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(PAGE_SIZE).unwrap()),
    );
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
    paged::assert_consistent(&path, PAGE_SIZE);
    let ours = File::open(&path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert!(ours.section_count() > 0);

    let f = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        support::page(1)
    );
    assert_eq!(f.create_plist().unwrap().userblock(), userblock);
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

const C_PAGED_DATASETS: &[(&str, usize, CLayout)] = &[
    ("a", 400, CLayout::Contiguous),
    ("b", 400, CLayout::Contiguous),
    ("c", 400, CLayout::Contiguous),
    ("big", 5000, CLayout::Contiguous),
];

#[rstest]
#[case::a_power_of_two(16384)]
#[case::not_a_power_of_two(3000)]
fn c_library_reads_our_paged_file(#[case] page_size: u64) {
    // hdf5-pure writes a genuine paged (H5F_FSPACE_STRATEGY_PAGE) persisting file
    // with small and large datasets. libhdf5 must recover the
    // paged strategy, read every dataset, load the per-page-type free-space
    // managers (H5Fget_freespace parses our FSHD/FSSE blocks), and reopen the
    // file read-write to mutate it (proving the paged layout is consistent).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged.h5");

    paged::write_small_large_i32(&path, page_size);
    let small_a: Vec<i32> = (0..100).collect();
    let small_b: Vec<i32> = (0..400).collect();
    let big: Vec<i32> = (0..5000).collect();
    assert_eq!(std::fs::metadata(&path).unwrap().len() % page_size, 0);

    // hdf5-pure's own view of the tracked free space (SUPER + DRAW + LARGE tails).
    let ours = File::open(&path).unwrap();
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    assert!(total_ours > 0, "paged persist tracks page-tail free space");
    drop(ours);

    // libhdf5 recovers the paged strategy and reads every dataset.
    let f = libhdf5::File::open(&path).unwrap();
    let strategy = f.create_plist().unwrap().get_file_space_strategy().unwrap();
    assert_eq!(
        strategy,
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy"
    );
    assert_eq!(
        f.create_plist()
            .unwrap()
            .get_file_space_page_size()
            .unwrap(),
        page_size
    );
    assert_eq!(f.dataset("a").unwrap().read_raw::<i32>().unwrap(), small_a);
    assert_eq!(f.dataset("b").unwrap().read_raw::<i32>().unwrap(), small_b);
    assert_eq!(f.dataset("big").unwrap().read_raw::<i32>().unwrap(), big);

    // Loading the managers requires parsing our FSHD/FSSE blocks. The C library's
    // free-space total equals the sum of the sections we wrote.
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C library free-space total matches our paged managers"
    );
    drop(f);

    // libhdf5 reopens the paged file read-write and adds a dataset, then
    // reads everything back: the paged layout survives a C round-trip.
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
    assert_eq!(f.dataset("a").unwrap().read_raw::<i32>().unwrap(), small_a);
    assert_eq!(f.dataset("big").unwrap().read_raw::<i32>().unwrap(), big);
    assert_eq!(
        f.dataset("added").unwrap().read_raw::<i32>().unwrap(),
        (0..30).collect::<Vec<i32>>()
    );
}

#[test]
fn c_library_reads_our_paged_chunked_file() {
    // Paged interop for chunked datasets: hdf5-pure writes a paged persisting
    // file with a small chunked dataset and a large compressed (shuffle+deflate)
    // chunked dataset whose data begins a page-aligned run. libhdf5 must
    // read both, parse the managers, and reopen read-write.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_chunked.h5");

    paged::write_chunked_f64(&path, 16384);
    let small: Vec<f64> = (0..64).map(f64::from).collect();
    let big: Vec<f64> = (0..8000).map(|i| f64::from(i) * 0.5).collect();

    let ours = File::open(&path).unwrap();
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
            paged: true,
            persist: true,
            threshold: 0,
        },
    );
    assert_eq!(f.dataset("s").unwrap().read_raw::<f64>().unwrap(), small);
    assert_eq!(f.dataset("big").unwrap().read_raw::<f64>().unwrap(), big);
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space matches our managers"
    );
    drop(f);

    // C reopens read-write and appends a dataset without corrupting the file.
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
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(f.dataset("big").unwrap().read_raw::<f64>().unwrap(), big);
    assert_eq!(
        f.dataset("extra").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn c_library_reads_our_bounded_mutated_paged_file() {
    // hdf5-pure creates a genuine paged persisting file, then grows it through the
    // bounded backend, appending enough rows to force
    // extensible-array index growth so the append allocates metadata as well as
    // raw chunks (exercising page segregation). libhdf5 must then
    // recover the paged strategy, read every row, load the per-page-type managers
    // (H5Fget_freespace parses our FSHD/FSSE blocks), and reopen it read-write.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_mutated.h5");

    // Create with one chunk, then bounded-append to 5000 rows.
    paged::write_unlimited_i32(&path, 4096, true, 64, 64);
    {
        let file = session::open_rw(&path).unwrap();
        let mut ds = file.dataset("d").unwrap();
        ds.append(&(64..5000).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    // hdf5-pure's own view of the tracked free space after the mutation.
    let want: Vec<i32> = (0..5000).collect();
    let ours = File::open(&path).unwrap();
    assert_eq!(ours.dataset("d").unwrap().read::<i32>().unwrap(), want);
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(ours);

    // libhdf5 recovers the paged strategy and reads every row.
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy after a bounded mutation"
    );
    assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), want);
    // Loading the managers parses our rewritten FSHD/FSSE blocks. The C library's
    // free-space total equals the sum of the sections we wrote.
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space total matches our rewritten paged managers"
    );
    drop(f);

    // libhdf5 reopens the mutated paged file read-write and appends more
    // rows, then reads everything back: the paged layout survives a C round-trip.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        let ds = f.dataset("d").unwrap();
        ds.resize((5100,)).unwrap();
        ds.write_slice(&(5000..5100).collect::<Vec<i32>>(), 5000..5100)
            .unwrap();
        f.close().unwrap();
    }
    let f = libhdf5::File::open(&path).unwrap();
    let after = f.dataset("d").unwrap().read_raw::<i32>().unwrap();
    assert_eq!(after.len(), 5100);
    assert_eq!(after[..5000], want[..]);
    assert_eq!(after[5099], 5099);
}

#[test]
fn c_library_reads_our_staged_mutated_paged_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_staged.h5");

    paged::write_unlimited_i32(&path, 4096, true, 64, 64);
    {
        let file = session::open_rw(&path).unwrap();
        // A staged append (raw chunks + a rebuilt extensible-array index) and a
        // fresh contiguous dataset (raw data + a new object header), so the commit
        // allocates both page types and has to switch between them.
        let mut ds = file.dataset("d").unwrap();
        ds.append_staged(|b| {
            b.append::<i32>(&(64..2000).collect::<Vec<i32>>());
        })
        .unwrap();
        file.root()
            .create_dataset("added", |b| {
                b.with_data::<f64>(&vec![2.5f64; 512]);
            })
            .unwrap();
        file.commit().unwrap();
    }

    let want: Vec<i32> = (0..2000).collect();
    let ours = File::open(&path).unwrap();
    assert_eq!(ours.dataset("d").unwrap().read::<i32>().unwrap(), want);
    assert_eq!(
        ours.dataset("added").unwrap().read::<f64>().unwrap(),
        vec![2.5f64; 512]
    );
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(ours);

    // libhdf5 recovers the paged strategy and reads both datasets.
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy after a staged commit"
    );
    assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), want);
    assert_eq!(
        f.dataset("added").unwrap().read_raw::<f64>().unwrap(),
        vec![2.5f64; 512]
    );
    // Loading the managers parses the per-page-type FSHD/FSSE blocks the commit
    // wrote. The C library's free-space total equals the sum of our sections.
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space total matches our rewritten paged managers"
    );
    drop(f);

    // libhdf5 reopens the file read-write and appends: the paged layout the
    // staged commit produced survives a C round-trip.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        let ds = f.dataset("d").unwrap();
        ds.resize((2100,)).unwrap();
        ds.write_slice(&(2000..2100).collect::<Vec<i32>>(), 2000..2100)
            .unwrap();
        f.close().unwrap();
    }
    let f = libhdf5::File::open(&path).unwrap();
    let after = f.dataset("d").unwrap().read_raw::<i32>().unwrap();
    assert_eq!(after.len(), 2100);
    assert_eq!(after[..2000], want[..]);
    assert_eq!(after[2099], 2099);
}

#[test]
fn c_library_reads_our_paged_file_after_free_space_reuse() {
    // Issue #261: a paged file now draws on its own free space, so a delete
    // followed by a write of the same shape reuses the pages the delete released
    // without appending past them. Reuse is confined to the page type being
    // placed, which keeps every page holding one kind of byte. The C library
    // depends on that invariant for page buffering and cannot report on it directly. What
    // it *can* do is prove the result is a well-formed paged file: recover the
    // strategy, read every dataset back, and re-parse the rewritten per-page-type
    // managers into the same free-space total we record.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_reused.h5");

    let kept: Vec<f64> = (0..4096).map(|i| f64::from(i % 17)).collect();
    {
        let mut b = FileBuilder::new();
        b.create_dataset("victim")
            .with_data::<f64>(&vec![1.0; 8192])
            .with_chunks(&[1024]);
        b.create_dataset("ceiling").with_data::<f64>(&kept);
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(0)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
        b.write(&path).unwrap();
    }
    let size_before = std::fs::metadata(&path).unwrap().len();

    let replacement: Vec<f64> = (0..8192).map(|i| f64::from(i % 29)).collect();
    {
        let file = File::open_rw(&path).unwrap();
        file.root().delete("victim").unwrap();
        file.commit().unwrap();
        file.root()
            .create_dataset("replacement", |b| {
                b.with_data::<f64>(&replacement).with_chunks(&[1024]);
            })
            .unwrap();
        file.commit().unwrap();
    }

    let size_after = std::fs::metadata(&path).unwrap().len();
    assert!(
        size_after < size_before + 8192 * 8 / 4,
        "the replacement should reuse the freed raw pages (was {size_before}, \
         now {size_after})"
    );

    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("replacement").unwrap().read::<f64>().unwrap(),
        replacement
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
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy after a commit that reused free space"
    );
    assert_eq!(
        f.dataset("replacement").unwrap().read_raw::<f64>().unwrap(),
        replacement,
        "the C library resolves a chunk index placed in reused pages"
    );
    assert_eq!(
        f.dataset("ceiling").unwrap().read_raw::<f64>().unwrap(),
        kept
    );
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space total matches the managers the reusing commit rewrote"
    );
    drop(f);

    // And the file is still writable by the C library afterwards.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.new_dataset::<i32>()
            .shape([4])
            .create("c_added")
            .unwrap()
            .write_raw(&[1i32, 2, 3, 4])
            .unwrap();
        f.close().unwrap();
    }
    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("c_added").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        ours.dataset("replacement").unwrap().read::<f64>().unwrap(),
        replacement
    );
}

#[test]
fn c_library_reads_our_paged_file_after_a_cross_page_type_claim() {
    // Issue #286: a page holding nothing at all belongs to no page type, so either
    // kind may open one. That lets metadata reuse the pages a deleted
    // dataset's chunk data released, and lets free space survive a close at all
    // (whole free pages are recorded in the manager that specifies no type, so every
    // one of them comes back as raw). It is also the mechanism most able to break
    // page homogeneity, the invariant the C library depends on for page buffering
    // and cannot report on directly. What it can do is prove the result is a
    // well-formed paged file it reads, re-parses, and writes to.
    //
    // The shape below is what forces the claim: delete the chunked dataset to free
    // whole raw pages, then commit metadata too large for any metadata hole that
    // remains, so the allocator has to open one of those raw pages for it.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_crosstype.h5");

    let kept: Vec<f64> = (0..512).map(|i| f64::from(i % 17)).collect();
    {
        let mut b = FileBuilder::new();
        b.create_dataset("victim")
            .with_data::<f64>(&vec![1.0; 8192])
            .with_chunks(&[1024]);
        b.create_dataset("ceiling").with_data::<f64>(&kept);
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(0)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
        b.write(&path).unwrap();
    }

    let label = "x".repeat(3000);
    {
        let file = File::open_rw(&path).unwrap();
        file.root().delete("victim").unwrap();
        file.commit().unwrap();
        for i in 0..8 {
            file.root()
                .create_group_with(&format!("g{i}"), |g| {
                    g.set_attr("label", AttrValue::String(label.clone()));
                })
                .unwrap();
        }
        file.commit().unwrap();
    }

    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("ceiling").unwrap().read::<f64>().unwrap(),
        kept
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
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy after metadata opened a freed raw page"
    );
    for i in 0..8 {
        let group = f.group(&format!("g{i}")).unwrap();
        assert!(group.member_names().unwrap().is_empty());
        assert_eq!(group.attr_names().unwrap(), ["label"]);
        let attribute = group.attr("label").unwrap();
        assert_eq!(
            attribute.dtype().unwrap().to_descriptor().unwrap(),
            TypeDescriptor::FixedUnicode(3000)
        );
        assert_eq!(
            attribute
                .read_scalar::<FixedUnicode<3000>>()
                .unwrap()
                .as_str(),
            label
        );
    }
    assert_eq!(
        f.dataset("ceiling").unwrap().read_raw::<f64>().unwrap(),
        kept
    );
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space total matches the managers the claiming commit rewrote"
    );
    drop(f);

    // And the file is still writable by the C library afterwards.
    {
        let f = libhdf5::File::open_rw(&path).unwrap();
        f.new_dataset::<i32>()
            .shape([4])
            .create("c_added")
            .unwrap()
            .write_raw(&[5i32, 6, 7, 8])
            .unwrap();
        f.close().unwrap();
    }
    let ours = File::open(&path).unwrap();
    assert_eq!(
        ours.dataset("c_added").unwrap().read::<i32>().unwrap(),
        vec![5, 6, 7, 8]
    );
    assert_eq!(
        ours.dataset("ceiling").unwrap().read::<f64>().unwrap(),
        kept
    );
}

#[test]
#[cfg(target_endian = "little")]
fn pure_bounded_mutates_c_created_paged_file() {
    // The reverse direction: libhdf5 creates a genuine paged persisting file
    // with an unlimited chunked dataset, hdf5-pure grows it through the bounded
    // backend, and then both the C library and hdf5-pure read every row back
    // while the C library re-parses the rewritten managers.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_paged_pure_mutated.h5");

    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: true,
                    persist: true,
                    threshold: 1,
                })
                .file_space_page_size(4096)
            })
            .create(&path)
            .unwrap();
        let ds = file
            .new_dataset::<i32>()
            .chunk((64,))
            .shape((libhdf5::Extent::resizable(64),))
            .create("d")
            .unwrap();
        ds.write(&(0..64).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    // hdf5-pure grows the C-created paged file.
    {
        let file = session::open_rw(&path).unwrap();
        let mut ds = file.dataset("d").unwrap();
        ds.append(&(64..4000).collect::<Vec<i32>>()).unwrap();
        file.close().unwrap();
    }

    let want: Vec<i32> = (0..4000).collect();
    // hdf5-pure reads its own mutation back.
    let ours = File::open(&path).unwrap();
    assert_eq!(ours.dataset("d").unwrap().read::<i32>().unwrap(), want);
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(ours);

    // libhdf5 reads it back and re-parses the managers.
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 1,
        },
    );
    assert_eq!(f.dataset("d").unwrap().read_raw::<i32>().unwrap(), want);
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space matches our managers"
    );
}

#[test]
fn c_library_reads_our_paged_file_after_group_churn() {
    // The reclaim a paged file performs under delete-and-recreate churn is a claim
    // about which bytes are free, and the reference library is the reader that has
    // to agree with it (issue #388). hdf5-pure creates a paged persisting file,
    // then repeatedly creates and deletes a scratch group of empty resizable
    // chunked datasets, the shape whose chunk index the reclaim used to drop,
    // leaving the page it sat in unaccountable. libhdf5 must recover the
    // strategy, read the surviving objects, and report exactly the free space our
    // managers record, which it can only do by parsing the FSHD/FSSE blocks the
    // churn rewrote.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ours_paged_churn.h5");

    let mut b = FileBuilder::new();
    b.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(0)
            .with_page_size(FileSpacePageSize::try_from(16384).unwrap()),
    );
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3, 4]);
    b.write(&path).unwrap();

    {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        for cycle in 0..20 {
            let name = format!("scratch_{cycle}");
            file.root()
                .create_group_with(&name, |g| {
                    for i in 0..3 {
                        g.create_dataset(&format!("log{i}"), |b| {
                            b.with_data::<i32>(&[])
                                .with_shape(&[0])
                                .with_chunks(&[64])
                                .with_maxshape(&[MaxExtent::unlimited()]);
                        });
                    }
                })
                .unwrap();
            file.commit().unwrap();
            file.root().delete(&name).unwrap();
            file.commit().unwrap();
        }
        // One scratch group survives, so the file is not merely back to its
        // original shape when the C library reads it.
        file.root()
            .create_group_with("live", |g| {
                g.create_dataset("log", |b| {
                    b.with_data::<i32>(&[7i32, 8, 9])
                        .with_shape(&[3])
                        .with_chunks(&[2])
                        .with_maxshape(&[MaxExtent::unlimited()]);
                });
            })
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    let ours = File::open(&path).unwrap();
    let total_ours: u64 = ours
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    assert!(total_ours > 0, "the churn left free space to account for");
    drop(ours);

    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.create_plist().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 0,
        },
        "C library recovers our paged strategy after the churn"
    );
    assert_eq!(
        f.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        f.dataset("live/log").unwrap().read_raw::<i32>().unwrap(),
        vec![7, 8, 9]
    );
    let free_c = f.free_space() as i64;
    assert_eq!(
        free_c as u64, total_ours,
        "C free-space total matches the managers the churn rewrote"
    );
    drop(f);

    // And the C library reopens the churned file read-write and writes into it.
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
    let f = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        f.dataset("extra").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        f.dataset("live/log").unwrap().read_raw::<i32>().unwrap(),
        vec![7, 8, 9]
    );
}
