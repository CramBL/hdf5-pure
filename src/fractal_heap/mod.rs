//! Resolves managed, huge, and tiny objects stored in a fractal heap.

#[cfg(test)]
pub(crate) use hdf5_pure_format::__private::FractalHeapHeader;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap::HeapObjectReader;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap::HeapSource;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap::decode_direct_block;
pub(crate) use hdf5_pure_metadata::__private::fractal_heap::read_header_and_range_from_source;

#[cfg(test)]
pub(crate) mod test_source;
#[cfg(test)]
mod tests;
