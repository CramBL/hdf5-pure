//! Independent interval checks for allocation publication tests.
//!
//! Callers supply controlled-hole, persisted-free, and complete reachable coverage, together with
//! independently observed allocation facts. Complete allocation ranges include index storage
//! beyond the parsed bytes and manager padding. Check source bounds and raw-section overlaps
//! before combining overlapping intervals.
//!
//! Publication labels are diagnostic. Establish allocation facts and I/O ordering from separate
//! observations, and keep these helpers outside production allocation measurement regions.

mod inspect;
mod observation;

pub use self::inspect::{Context, Failure, PublicationState, Violation, inspect};
pub use self::observation::{
    Allocation, AllocationKind, AllocationState, Coverage, Interval, ObservationError,
};

#[cfg(test)]
mod tests;
