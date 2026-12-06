//! Global heap collection walking and object payload resolution.

pub use crate::global_heap::{
    GlobalHeapId, GlobalHeapObjectRef, GlobalHeapPayload, GlobalHeapReader, GlobalHeapReference,
    collect_members, visit_descriptor_payloads, walk_collection,
};
