use std::path::Path;

use hdf5_pure::File;
use hdf5_pure::FreeSection;
use hdf5_pure::PersistedFreeSections;
use hdf5_pure_core::RelativeAddress;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::plist::file_create::SizeofInfo;

/// The file driver libhdf5 writes a file through.
#[derive(Clone, Copy, Debug)]
pub(super) enum Driver {
    /// The core driver, with the file as its backing store.
    Core,
    /// The default driver.
    Sec2,
}

/// Creates a file at `path` that persists its free-space managers, with libhdf5 through `driver`,
/// at the widths `sizeof_addr` and `sizeof_size` and after a userblock of `userblock` bytes, and
/// returns the file offset of the 1600 bytes the deleted dataset `b` held.
pub(super) fn write_c_persisted_with_a_hole(
    path: &Path,
    driver: Driver,
    sizeof_addr: Sizeof,
    sizeof_size: Sizeof,
    userblock: u64,
) -> u64 {
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|fapl| match driver {
            Driver::Core => fapl.libver_v110().core_filebacked(true),
            Driver::Sec2 => fapl.libver_v110(),
        })
        .with_fcpl(|fcpl| {
            fcpl.sizes(SizeofInfo {
                sizeof_addr,
                sizeof_size,
            })
            .userblock(userblock)
            .file_space_strategy(CStrategy::FreeSpaceManager {
                paged: false,
                persist: true,
                threshold: 1,
            })
        })
        .create(path)
        .unwrap();
    for (name, value, len) in [
        ("a", 1, 400),
        ("b", 2, 400),
        ("c", 3, 400),
        ("big", 4, 5000),
    ] {
        file.new_dataset::<i32>()
            .shape((len,))
            .create(name)
            .unwrap()
            .write(&vec![value; len])
            .unwrap();
    }
    let freed = file.dataset("b").unwrap().offset().unwrap();
    file.unlink("b").unwrap();
    file.close().unwrap();
    freed
}

pub(super) fn write_c_paged(
    path: &Path,
    userblock: u64,
    threshold: u64,
    datasets: &[(&str, usize, CLayout)],
) {
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_v110())
        .with_fcpl(|fcpl| {
            fcpl.userblock(userblock)
                .file_space_strategy(page(threshold))
                .file_space_page_size(PAGE_SIZE)
        })
        .create(path)
        .unwrap();
    for (value, &(name, len, layout)) in (1..).zip(datasets) {
        file.new_dataset::<i32>()
            .layout(layout)
            .shape((len,))
            .create(name)
            .unwrap()
            .write(&vec![value; len])
            .unwrap();
    }
    file.close().unwrap();
}

pub(super) fn assert_section_map(
    sections: &PersistedFreeSections,
    expected: &[(u64, u64)],
    boundary: u64,
) {
    let mut expected = expected.to_vec();
    expected.sort_unstable();
    assert_eq!(sections.section_count(), expected.len());
    assert_eq!(
        sections.free_bytes(),
        expected.iter().map(|&(_, length)| length).sum::<u64>()
    );
    let mut sorted_sections: Vec<_> = sections.sections().copied().collect();
    sorted_sections.sort_by_key(FreeSection::address);
    let mut previous_end = 0;
    for (section, (address, length)) in sorted_sections.iter().zip(expected) {
        assert!(length > 0);
        assert!(address >= previous_end);
        previous_end = address.checked_add(length).unwrap();
        assert!(previous_end <= boundary);
        let stored_address: RelativeAddress = section.address();
        assert_eq!(stored_address.get(), address);
        assert_eq!(section.length().get(), length);
    }
}

pub(super) fn assert_supported_free_sections(path: &Path) -> PersistedFreeSections {
    let buffered = File::from_bytes(std::fs::read(path).unwrap())
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    let streamed = File::open(path)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();
    assert_eq!(buffered, streamed);
    assert_eq!(
        buffered
            .managers()
            .iter()
            .map(|manager| manager.free_sections().section_count())
            .sum::<usize>(),
        buffered.section_count()
    );
    assert_eq!(
        buffered
            .managers()
            .iter()
            .map(|manager| manager.free_sections().free_bytes())
            .sum::<u64>(),
        buffered.free_bytes()
    );
    buffered
}

pub(super) fn page(threshold: u64) -> CStrategy {
    CStrategy::FreeSpaceManager {
        paged: true,
        persist: true,
        threshold,
    }
}

pub(super) fn fsm_aggr(persist: bool, threshold: u64) -> CStrategy {
    CStrategy::FreeSpaceManager {
        paged: false,
        persist,
        threshold,
    }
}

pub(super) const PAGE_SIZE: u64 = 4096;
