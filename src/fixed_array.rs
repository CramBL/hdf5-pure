pub(crate) use hdf5_pure_metadata::__private::fixed_array::read_header;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_metadata::__private::fixed_array::{index_spans, read_chunks};
