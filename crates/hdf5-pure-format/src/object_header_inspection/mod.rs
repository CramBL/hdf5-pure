//! Object header traversal, message collection, and chunk observation for versions 1 and 2.

mod chunk;
mod context;
mod dispatch;
mod reference_count;
mod v1;
mod v2;

pub use chunk::ObjectHeaderChunk;
pub use reference_count::ObjectReferenceCountObserver;

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
