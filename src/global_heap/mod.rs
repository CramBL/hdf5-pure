//! Global heap collection walking and object payload resolution.
//!
//! [`GlobalHeapReader`] walks each collection once, at the first read of one of its objects, and
//! reads the object headers as metadata, several headers to a read where they sit close together.
//! [`visit_descriptor_payloads`] resolves variable-length descriptors through
//! [`GlobalHeapReference`] and reads their object payloads without interpreting the bytes.

#![cfg_attr(
    all(not(feature = "std"), not(test)),
    expect(
        unused_imports,
        reason = "global_heap callers in reader, edit, and types require the std feature"
    )
)]

mod collection;
mod resolve;

pub(crate) use self::collection::GlobalHeapId;
#[cfg(any(doc, test))]
pub(crate) use self::collection::GlobalHeapReader;
pub(crate) use self::collection::collect_members;
pub(crate) use self::collection::walk_collection;
#[cfg(test)]
pub(crate) use self::resolve::GlobalHeapPayload;
pub(crate) use self::resolve::GlobalHeapReference;
pub(crate) use self::resolve::visit_descriptor_payloads;

#[cfg(test)]
mod tests;
