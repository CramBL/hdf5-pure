#![cfg(feature = "__libhdf5-1.10")]
//! Interoperability checks for staged and immediate appends to Extensible Array datasets.
//!
//! Independent libhdf5 observations cover values, chunk records, and persisted free-space totals.
//! Reclamation checks include sparse tails across supported record locations.

mod immediate;
mod staged;
mod unallocated;
