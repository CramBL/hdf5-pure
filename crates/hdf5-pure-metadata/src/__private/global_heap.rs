//! Global heap collection walking and object payload resolution.

pub use crate::global_heap::{
    CachedGlobalHeapCollection, GlobalHeapCollectionCache, GlobalHeapId, GlobalHeapObjectRef,
    GlobalHeapPayload, GlobalHeapReader, GlobalHeapReference, visit_descriptor_payloads,
    visit_descriptor_payloads_cached, walk_collection,
};
