//! Chunk planning and encoding for version 2 object-header allocations.

mod anchor;
mod body;
mod chunk;
mod encode;
mod geometry;
mod placement;
mod records;

pub use anchor::ObjectHeaderAnchor;
pub use body::ObjectHeaderContinuationChunk;
pub use encode::ObjectHeaderChunkEncoding;
pub use geometry::ObjectHeaderAllocationGeometry;
pub use placement::ObjectHeaderAllocation;

#[cfg(test)]
mod tests;
