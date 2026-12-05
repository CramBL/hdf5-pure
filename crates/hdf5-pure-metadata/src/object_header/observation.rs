use alloc::vec::Vec;

use hdf5_pure_core::__private::{FileRange, ReadAt};
use hdf5_pure_core::{FormatError, PhysicalAddress};
use hdf5_pure_format::__private::{
    AccessMode, MessageFilter, ObjectHeader, ObjectReferenceCount, ObjectReferenceCountField,
};

use super::dispatch;
use super::{ObjectHeaderChunk, ObjectReferenceCountObserver};
use crate::address::ImageFormat;

/// A reference-count classification and an independently checked optional header allocation.
///
/// The count classification is preserved when complete allocation geometry cannot be established.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CountObservation {
    count: ObjectReferenceCount,
    allocation: Option<HeaderCountAllocation>,
}

impl CountObservation {
    /// Reads reference-count and allocation summaries through one complete object-header parse.
    ///
    /// Collects declared chunk ranges temporarily and retains only the count-containing allocation
    /// after checking their geometry. Requires the full parse and every count observation to
    /// succeed before returning either summary.
    ///
    /// # Errors
    ///
    /// Returns errors from [`dispatch::parse_from_source_with_chunk_observer`],
    /// [`ObjectReferenceCountObserver::observe`], or [`ObjectReferenceCountObserver::finish`].
    pub fn read(
        reader: &(impl ReadAt<PhysicalAddress> + ?Sized),
        access_mode: AccessMode,
        address: PhysicalAddress,
        format: ImageFormat,
    ) -> Result<Self, FormatError> {
        let observer = ObjectReferenceCountObserver::new(address);
        let mut observation_error = None;
        let mut allocations = Vec::new();
        let header = dispatch::parse_from_source_with_chunk_observer(
            reader,
            access_mode,
            address,
            format.widths(),
            format.address_map().effective_base(),
            MessageFilter::Only(&mut |kind, _| {
                observer.observe_message_type(kind);
                false
            }),
            &mut |chunk| {
                allocations.push(chunk.allocation());
                if observation_error.is_none() {
                    observation_error = observer.observe(chunk).err();
                }
            },
        )?;
        if let Some(error) = observation_error {
            return Err(error);
        }
        let count = observer.finish(&header)?;
        let allocation = match count {
            ObjectReferenceCount::Version1(field) | ObjectReferenceCount::Version2(field) => {
                HeaderCountAllocation::from_declared_chunks(field, &mut allocations, reader.len())
            }
            ObjectReferenceCount::Ambiguous
            | ObjectReferenceCount::ImplicitOne
            | ObjectReferenceCount::Unsupported(_) => None,
        };
        Ok(Self { count, allocation })
    }

    /// Returns the reference-count classification and its independently checked optional
    /// allocation.
    pub fn into_parts(self) -> (ObjectReferenceCount, Option<HeaderCountAllocation>) {
        let Self { count, allocation } = self;
        (count, allocation)
    }
}

/// The checked physical allocation of the object-header chunk storing a reference-count field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeaderCountAllocation {
    range: FileRange,
}

impl HeaderCountAllocation {
    /// Checks that `allocations` are nonempty, within `eof`, and disjoint, and returns the chunk
    /// allocation matching `field.chunk()` when it contains `field.range()`.
    pub fn from_declared_chunks(
        field: ObjectReferenceCountField,
        allocations: &mut [FileRange],
        eof: u64,
    ) -> Option<Self> {
        allocations.sort_unstable_by_key(|range| range.start());
        if allocations
            .iter()
            .any(|range| range.length() == 0 || range.end() > PhysicalAddress::new(eof))
            || allocations.windows(2).any(|pair| pair[0].overlaps(pair[1]))
        {
            return None;
        }
        let index = allocations
            .binary_search_by_key(&field.chunk().start(), |range| range.start())
            .ok()?;
        let &range = allocations.get(index)?;
        (range == field.chunk() && range.contains(field.range())).then_some(Self { range })
    }

    /// Returns the complete physical allocation of the count-containing header chunk.
    pub fn range(self) -> FileRange {
        self.range
    }
}

/// Parses the object header at `address` through `reader`, applying `filter` and an optional
/// chunk `observer`.
///
/// When `observer` is `Some`, invokes it for each header chunk in traversal order before
/// returning the parsed [`ObjectHeader`].
///
/// # Errors
///
/// Returns the errors of [`dispatch::parse_from_source_with_chunk_observer`] when `observer`
/// is `Some`, and of [`dispatch::parse_from_source_filtered`] when `observer` is `None`.
pub fn read_observed(
    reader: &(impl ReadAt<PhysicalAddress> + ?Sized),
    access_mode: AccessMode,
    address: PhysicalAddress,
    format: ImageFormat,
    filter: MessageFilter<'_>,
    observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
) -> Result<ObjectHeader, FormatError> {
    let widths = format.widths();
    let base = format.address_map().effective_base();
    match observer {
        Some(observer) => dispatch::parse_from_source_with_chunk_observer(
            reader,
            access_mode,
            address,
            widths,
            base,
            filter,
            observer,
        ),
        None => dispatch::parse_from_source_filtered(
            reader,
            access_mode,
            address.get(),
            widths,
            base,
            filter,
        ),
    }
}
