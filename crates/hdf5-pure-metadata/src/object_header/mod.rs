//! Object header traversal, message collection, and chunk observation for versions 1 and 2.

mod chunk;
mod context;
mod dispatch;
mod observation;
mod reference_count;
mod v1;
mod v2;

pub use chunk::ObjectHeaderChunk;
pub use dispatch::{
    parse, parse_filtered, parse_from_source, parse_from_source_filtered,
    parse_from_source_with_chunk_observer, parse_with_base,
};
pub use observation::{CountObservation, HeaderCountAllocation, read_observed};
pub use reference_count::ObjectReferenceCountObserver;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
