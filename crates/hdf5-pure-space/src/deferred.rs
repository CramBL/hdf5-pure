use alloc::vec::Vec;
use core::mem;

use hdf5_pure_core::__private::ByteLength;

use crate::extent::Extent;
use crate::paged::FreeClass;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DeferredFrees {
    entries: Vec<(Extent, FreeClass)>,
    total_bytes: ByteLength,
}

impl DeferredFrees {
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: ByteLength::new(0),
        }
    }

    pub(crate) fn defer(&mut self, extent: Extent, class: FreeClass) {
        self.entries.push((extent, class));
        self.total_bytes =
            ByteLength::new(self.total_bytes.get().saturating_add(extent.len().get()));
    }

    pub(crate) fn defer_all(&mut self, extents: impl IntoIterator<Item = (Extent, FreeClass)>) {
        for (extent, class) in extents {
            self.defer(extent, class);
        }
    }

    pub(crate) fn take(&mut self) -> Vec<(Extent, FreeClass)> {
        self.total_bytes = ByteLength::new(0);
        mem::take(&mut self.entries)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) const fn total_bytes(&self) -> ByteLength {
        self.total_bytes
    }

    pub(crate) fn entries(&self) -> &[(Extent, FreeClass)] {
        &self.entries
    }

    pub(crate) fn overlapping(&self, extent: Extent) -> Option<Extent> {
        self.entries
            .iter()
            .map(|&(deferred, _)| deferred)
            .find(|deferred| deferred.overlaps(extent))
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::RelativeAddress;

    use super::DeferredFrees;
    use crate::extent::Extent;
    use crate::paged::{FreeClass, PageType};

    fn extent(start: u64, len: u64) -> Extent {
        Extent::new(RelativeAddress::new(start), ByteLength::new(len)).unwrap()
    }

    #[test]
    fn deferred_frees_track_entries_and_total_bytes_until_taken() {
        let mut deferred = DeferredFrees::new();
        assert!(deferred.is_empty());
        assert_eq!(deferred.total_bytes(), ByteLength::new(0));
        assert_eq!(deferred.entries(), &[]);

        let first = (extent(100, 64), FreeClass::Page(PageType::Meta));
        let second = (extent(512, 128), FreeClass::Page(PageType::Raw));
        let third = (extent(1024, 32), FreeClass::Dead);
        deferred.defer(first.0, first.1);
        deferred.defer_all([second, third]);

        assert!(!deferred.is_empty());
        assert_eq!(deferred.total_bytes(), ByteLength::new(224));
        assert_eq!(deferred.entries(), &[first, second, third]);

        let taken = deferred.take();
        assert_eq!(taken, [first, second, third]);
        assert!(deferred.is_empty());
        assert_eq!(deferred.total_bytes(), ByteLength::new(0));
        assert_eq!(deferred.entries(), &[]);
    }

    #[test]
    fn deferred_frees_saturate_total_bytes_without_overflow() {
        let mut deferred = DeferredFrees::new();
        deferred.defer(extent(0, u64::MAX - 10), FreeClass::Dead);
        deferred.defer(extent(0, 100), FreeClass::Dead);
        assert_eq!(deferred.total_bytes(), ByteLength::new(u64::MAX));
    }

    #[test]
    fn deferred_frees_report_overlapping_entries_and_ignore_adjacent_extents() {
        let mut deferred = DeferredFrees::new();
        let first = extent(100, 32);
        let second = extent(256, 64);
        deferred.defer(first, FreeClass::Page(PageType::Raw));
        deferred.defer(second, FreeClass::Dead);

        assert_eq!(deferred.overlapping(extent(68, 32)), None);
        assert_eq!(deferred.overlapping(extent(132, 124)), None);
        assert_eq!(deferred.overlapping(extent(320, 16)), None);
        assert_eq!(deferred.overlapping(extent(110, 8)), Some(first));
        assert_eq!(deferred.overlapping(extent(250, 16)), Some(second));
    }
}
