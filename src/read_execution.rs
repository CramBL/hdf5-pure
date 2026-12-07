//! Dataset read planning, chunk decoding, and output assembly without I/O.

#[cfg(test)]
pub(crate) use hdf5_pure_data::__private::decode_chunk;
pub(crate) use hdf5_pure_data::__private::{
    ChunkDecoding, PreparedChunkedRegion, PreparedWholeRead, SelectedAssembly, WholeAssembly,
    prepare_chunked_region, prepare_whole_read,
};
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_data::__private::{
    PreparedRegionRead, decode_chunk_with_expected_len, decode_live_chunk_elements,
    live_chunk_byte_len, prepare_region_read,
};
