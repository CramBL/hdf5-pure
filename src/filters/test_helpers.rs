use core::num::NonZeroU32;

use hdf5_pure_filter::__private::ChunkContext;

pub(crate) fn basic_chunk_context<'a>(
    chunk_dims: &'a [u64],
    element_size: u32,
) -> ChunkContext<'a> {
    ChunkContext {
        chunk_dims,
        element_size: NonZeroU32::new(element_size).expect("a test's element size is non-zero"),
        element_type: None,
        scale_offset_type: None,
    }
}
