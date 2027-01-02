//! Global heap collection walking and object payload resolution.
//!
//! [`GlobalHeapReader`] walks each collection once, at the first read of one of its objects, and
//! reads the object headers as metadata, several headers to a read where they sit close together.
//! [`visit_descriptor_payloads`] resolves variable-length descriptors through
//! [`GlobalHeapReference`] and reads their object payloads without interpreting the bytes.

mod collection;
mod resolve;

pub use self::collection::CachedGlobalHeapCollection;
pub use self::collection::GlobalHeapId;
pub use self::collection::GlobalHeapReader;
pub use self::collection::walk_collection;
pub use self::resolve::GlobalHeapCollectionCache;
pub use self::resolve::GlobalHeapObjectRef;
pub use self::resolve::GlobalHeapPayload;
pub use self::resolve::GlobalHeapReference;
pub use self::resolve::visit_descriptor_payloads;
pub use self::resolve::visit_descriptor_payloads_cached;

#[cfg(test)]
mod tests;
