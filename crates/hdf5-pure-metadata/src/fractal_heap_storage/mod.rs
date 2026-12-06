//! Proves the complete set of file allocations owned by supported fractal heaps.
//!
//! The walker reads metadata through [`ReadAt`](hdf5_pure_core::__private::ReadAt) and parses
//! managed blocks through the validated
//! [`FractalHeapBlockLayout`](hdf5_pure_format::__private::FractalHeapBlockLayout). Checksummed
//! direct blocks require complete checksum validation before the walker records their ownership.
//! For huge objects, the walker reads the tracker metadata and accounts for encoded payload
//! extents. It compares the record count and summed decoded sizes with the heap header.

mod walk;

pub use self::walk::FractalHeapAllocation;
pub use self::walk::FractalHeapStorage;
pub use self::walk::FractalHeapStorageError;
pub use self::walk::collect_fractal_heap_storage_from_source;

#[cfg(test)]
mod tests;
