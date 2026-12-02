//! The chunk records of the Fixed Array and Extensible Array chunk indexes, and the element
//! encoding the two share.
//!
//! Both indexes store one element per slot: the address of the chunk, and for a filtered dataset
//! its stored size and filter mask. A slot no chunk occupies stores the undefined address. The
//! elements are defined in "[The Fixed Array Index][fixed]" and "[The Extensible Array
//! Index][extensible]" of the format specification, version 4.0.
//!
//! [fixed]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_fixedarr
//! [extensible]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_extarr

mod element;
pub(crate) mod write;

pub(crate) use self::element::{
    ArrayClient, InvalidElementEncoding, page_bit_mask, page_initialized,
};
#[cfg(test)]
pub(crate) use self::element::{CHUNK_BYTES, chunks, slotted};
pub use self::element::{
    ChunkElement, ChunkElementContext, ChunkElementEncoding, ChunkElementSequence, ChunkRecord,
    IndexSlots,
};
pub use self::write::PreparedChunkElement;
