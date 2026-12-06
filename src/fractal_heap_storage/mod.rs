//! Proves the complete set of file allocations owned by supported fractal heaps.

#![cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "fractal_heap_storage callers in edit require the std feature"
    )
)]

pub(crate) use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapAllocation;
#[cfg(any(doc, test))]
pub(crate) use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorage;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap_storage::FractalHeapStorageError;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap_storage::collect_fractal_heap_storage_from_source;

#[test_util_hdf5::hdf5_bundled_tests]
#[cfg(all(test, feature = "deflate"))]
mod native_crosschecks;
#[cfg(test)]
mod tests;
