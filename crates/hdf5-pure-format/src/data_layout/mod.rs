//! The Data Layout message (type 0x0008): a dataset's storage class and the
//! properties of that class.
//!
//! [`DecodedDataLayout`] decodes version 3 and version 4 compact, contiguous, and
//! chunked messages through [`DecodePrefix`][crate::codec::DecodePrefix] and
//! [`DecodeFrame`][crate::codec::DecodeFrame].
//! [`DataLayout::inspect_prefix`] and [`DataLayout::inspect_body`] also separate
//! a version 4 virtual layout header from a complete decoded layout.
//! [`PreparedDataLayout`] prepares version 3 and version 4 compact and contiguous
//! messages, and version 4 chunked messages, for encoding through
//! [`Encode`][crate::codec::Encode]. The
//! message is defined in "The Data Layout Message" of the
//! [format specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout

mod layout;
pub(crate) mod read;
#[cfg(test)]
mod tests;
pub(crate) mod write;

pub use self::layout::{
    BTreeV2IndexParameters, COMPACT_DATA_OFFSET, ChunkDimensionWidth, ChunkIndexFields,
    ChunkIndexLayout, ChunkedLayoutFlags, DONT_FILTER_PARTIAL_BOUND_CHUNKS, DataLayout,
    DataLayoutBody, DataLayoutInspection, EncodedIndexField, FilteredSingleChunk,
    IndexAddressField, LAYOUT_CLASS_COMPACT, LAYOUT_PROPERTIES_OFFSET, LayoutVersion,
    SINGLE_INDEX_WITH_FILTER, SingleChunkField, VirtualLayoutHeader,
};
pub use self::read::{DecodedChunkIndexParameters, DecodedChunkedLayout, DecodedDataLayout};
pub use self::write::{ChunkIndexV4, PreparedDataLayout};
