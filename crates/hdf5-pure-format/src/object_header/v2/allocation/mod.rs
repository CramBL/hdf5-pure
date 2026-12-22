//! Chunk planning and encoding for version 2 object-header allocations.

mod chunk;
mod continuation_chunk;
mod continued_chunk_zero;
mod encode;
mod geometry;
mod placement;
mod records;
mod tail_sector;

pub use continuation_chunk::ObjectHeaderContinuationChunk;
pub use continued_chunk_zero::ObjectHeaderContinuedChunkZero;
pub use encode::ObjectHeaderChunkEncoding;
pub use geometry::ObjectHeaderAllocationGeometry;
pub use placement::ObjectHeaderAllocation;
pub use tail_sector::HeaderTailSectorPlan;

#[cfg(test)]
mod tests;
