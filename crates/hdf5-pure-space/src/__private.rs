//! Free-space implementation types shared with the workspace.
//!
//! This module is outside the crate's compatibility guarantee and may change in any release.

pub use crate::admission::Release;
pub use crate::admission::ReturnedExtents;
pub use crate::admission::TrackedSpace;
pub use crate::aggregator::AGGREGATE_BLOCK_SIZE;
pub use crate::aggregator::AggregationAllocation;
pub use crate::aggregator::AggregationError;
pub use crate::aggregator::AggregationRelease;
pub use crate::aggregator::ClassicAggregators;
pub use crate::allocation::AllocationClass;
pub use crate::extent::Extent;
pub use crate::list::FreeList;
pub use crate::list::FreeListError;
pub use crate::list::IndexedFlatSpace;
pub use crate::list::trailing_run_start;
pub use crate::paged::FreeClass;
pub use crate::paged::PageTransition;
pub use crate::paged::PageType;
pub use crate::paged::PagedAllocationSnapshot;
pub use crate::paged::PagedAppend;
pub use crate::paged::PagedAppendPreview;
pub use crate::paged::PagedAppendSnapshot;
pub use crate::paged::PagedPaddingSnapshot;
pub use crate::paged::PagedPostFree;
pub use crate::paged::PagedSections;
pub use crate::paged::PagedTail;
pub use crate::persistence::ManagerKind;
pub use crate::persistence::ManagerSections;
pub use crate::persistence::PageParts;
pub use crate::persistence::TRAILING_RESERVE_TAILS;
pub use crate::session::FlatSpace;
pub use crate::session::PagedSpace;
pub use crate::session::ReclaimableTail;
pub use crate::session::SessionAppendSnapshot;
pub use crate::session::SessionSpace;
pub use crate::session::SessionSpaceSnapshot;

pub use crate::snapshot::AdmittedFreeSnapshot;
pub use crate::snapshot::PageClassEvidence;
pub use crate::snapshot::RetainedExtent;
pub use crate::snapshot::RetainedKind;

pub use crate::reservation::{
    EofPlacement, ReservationBatch, ReservationPlacement, ReservationRequest, ReusableReservation,
};
