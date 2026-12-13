use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::num::NonZeroUsize;

use hdf5_pure_core::{Datatype, DatatypeByteOrder, FloatingPointLayout, FloatingPointType};
use hdf5_pure_filter::__private::ChunkContext;

use super::super::ChunkOptions;
use super::super::FilterKind;
use crate::scaleoffset;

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

/// Returns an `f64` [`ChunkContext`] with `chunk_dims`, including ZFP and scale-offset metadata.
pub(super) fn f64_chunk_context(chunk_dims: &[u64]) -> ChunkContext<'_> {
    ChunkContext {
        chunk_dims,
        element_size: NonZeroU32::new(8).expect("8 is non-zero"),
        element_type: hdf5_pure_data::__private::zfp_element_type_from_datatype(&make_f64_type()),
        scale_offset_type: scaleoffset::scale_offset_type_from_datatype(&make_f64_type()),
    }
}

pub(super) fn basic_chunk_context<'a>(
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

pub(super) fn nonzero_usize(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).expect("a test's element size is non-zero")
}
