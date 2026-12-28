use std::path::Path;

use hdf5_pure::File;
use hdf5_pure::RelativeAddress;

/// The bytes a chunked dataset of `elems` `f64` elements occupies, near enough:
/// the chunk data itself, which dominates its index and header.
pub(super) fn f64_data_bytes(elems: usize) -> u64 {
    (elems * 8) as u64
}

/// No region the on-disk free-space managers advertise may overlap a live chunk
/// of any of `datasets`.
///
/// This is the safety half of issue #387. A manager offering space a chunk
/// occupies is not a stale number: the next session (this crate or libhdf5)
/// allocates straight out of those managers and would write over the top of live
/// data.
pub(super) fn assert_no_persisted_free_space_holds_live_chunks(path: &Path, datasets: &[&str]) {
    let file = File::open(path).unwrap();
    let free = file.persisted_free_sections().unwrap().unwrap();
    for name in datasets {
        for chunk in file.dataset(name).unwrap().chunks().unwrap() {
            let (lo, hi) = (
                chunk.address().get(),
                chunk.address().get() + chunk.storage_size(),
            );
            for section in free.sections() {
                let address: RelativeAddress = section.address();
                let (addr, len) = (address.get(), section.length().get());
                assert!(
                    addr >= hi || lo >= addr + len,
                    "the managers advertise [{addr}, {}) as free, which overlaps a live \
                     chunk of `{name}` at [{lo}, {hi})",
                    addr + len
                );
            }
        }
    }
}

/// A ceiling object big enough to be placed past end-of-file, not in one of the
/// file's holes (more than a page on a paged file), so that what a delete below
/// it leaves is an interior hole and not a run the commit releases (issue #418).
pub(super) const CEILING_ELEMS: usize = 4096;

/// The page size the paged reclaim tests create their files with. Large enough
/// that a page holds several objects, so reclaim operates across multi-object
/// pages.
pub(super) const RECLAIM_PAGE: u64 = 16384;
