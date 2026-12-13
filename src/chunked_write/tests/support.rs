use super::super::ChunkOptions;
use super::super::FilterKind;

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
