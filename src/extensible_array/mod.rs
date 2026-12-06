#[cfg(test)]
pub(crate) mod test_allocations;

pub(crate) use hdf5_pure_metadata::__private::extensible_array::read_header;
#[cfg(test)]
pub(crate) use hdf5_pure_metadata::__private::extensible_array::{index_spans, read_chunks};
