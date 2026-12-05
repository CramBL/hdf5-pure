//! Reads of global heap objects, such as the bytes of variable-length values.
//!
//! [`GlobalHeapReader`] walks each collection once, at the first read of one of its objects, and
//! reads the object headers as metadata, several headers to a read where they sit close together.

mod collection;

pub(crate) use self::collection::GlobalHeapId;
pub(crate) use self::collection::GlobalHeapReader;
pub(crate) use self::collection::collect_members;
pub(crate) use self::collection::walk_collection;

#[cfg(test)]
mod tests;
