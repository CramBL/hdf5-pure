//! Global heap collection walking and object payload resolution.

#![cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "global_heap callers in reader, edit, and types require the std feature"
    )
)]

pub(crate) use hdf5_pure_metadata::__private::global_heap::GlobalHeapId;
pub(crate) use hdf5_pure_metadata::__private::global_heap::GlobalHeapReference;
pub(crate) use hdf5_pure_metadata::__private::global_heap::collect_members;
pub(crate) use hdf5_pure_metadata::__private::global_heap::visit_descriptor_payloads;
pub(crate) use hdf5_pure_metadata::__private::global_heap::walk_collection;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
