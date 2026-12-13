use alloc::vec::Vec;

use super::super::ChunkOptions;
use super::super::FilterKind;
use crate::FloatingPointType;
use crate::datatype::Datatype;
use crate::datatype::byte_order::DatatypeByteOrder;
use crate::datatype::layout::FloatingPointLayout;

pub(super) fn make_f64_type() -> Datatype {
    Datatype::FloatingPoint(
        FloatingPointType::from_layout(
            8,
            DatatypeByteOrder::LittleEndian,
            FloatingPointLayout::IEEE754_BINARY64,
        )
        .unwrap(),
    )
}

/// Returns [`ChunkOptions`] with `filters` applied in canonical order.
pub(super) fn filtered(filters: &[FilterKind]) -> ChunkOptions {
    let mut options = ChunkOptions::default();
    for &f in filters {
        options.set_filter(f);
    }
    options
}

/// Returns canonical filter options with explicit chunk dimensions.
#[cfg(feature = "deflate")]
pub(super) fn chunked(chunk_dims: &[u64], filters: &[FilterKind]) -> ChunkOptions {
    ChunkOptions {
        chunk_dims: Some(chunk_dims.to_vec()),
        ..filtered(filters)
    }
}

pub(super) fn f64_to_bytes(data: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(data.len() * 8);
    for &v in data {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

pub(super) fn bytes_to_f64(data: &[u8]) -> Vec<f64> {
    data.chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
