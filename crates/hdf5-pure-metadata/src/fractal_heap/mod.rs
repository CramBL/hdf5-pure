//! Resolves managed, huge, and tiny objects stored in a fractal heap.
//!
//! [`HeapObjectReader`] binds its validation caches to one [`HeapSource`].

mod decode;
mod stored;

pub use self::decode::HeapObjectState;
pub use self::decode::HugeObjectReadLimits;
pub(crate) use self::decode::decode_direct_block;
pub use self::stored::HeapObjectReader;
pub use self::stored::HeapSource;
pub use self::stored::read_header_and_range_from_source;

#[cfg(test)]
mod tests;
