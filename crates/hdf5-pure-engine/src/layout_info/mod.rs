//! Public introspection of a dataset's on-disk storage layout and filter pipeline.
//!
//! [`Layout`] classifies storage layout while omitting on-disk encoding artifacts such as
//! message version numbers and chunk-index addresses. [`ChunkIndex`] identifies the chunk index
//! kind. [`Chunk`] exposes allocated chunk addresses, stored sizes, and filter masks.
//! [`Filter`] describes pipeline filters. Obtain them from the `Dataset` accessors
//! `layout`, `chunk_index`, `chunks`, and `filter_pipeline`.

mod filter;
mod layout;

pub use self::filter::FilterExt;
pub use self::filter::{CustomFilterId, Filter, FilterId, FilterParameters, ScaleOffsetParameters};
pub use self::layout::{Chunk, ChunkFilterView, ChunkIndex, FilterDisposition, Layout};
pub use self::layout::{ChunkExt, ChunkIndexExt};

#[cfg(test)]
mod tests;
