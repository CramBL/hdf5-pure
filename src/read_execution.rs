//! Dataset read planning, chunk decoding, and output assembly without I/O.

#[cfg(test)]
pub(crate) use hdf5_pure_data::__private::decode_chunk;
pub(crate) use hdf5_pure_data::__private::{
    ChunkedRegionPlan, SelectedAssembly, WholeAssembly, WholeReadPlan, plan_chunked_region,
    plan_whole_read,
};
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_data::__private::{
    RegionReadPlan, decode_chunk_with_expected_len, decode_live_chunk_elements,
    live_chunk_byte_len, plan_region_read,
};
