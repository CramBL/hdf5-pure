#![cfg(feature = "__libhdf5-1.10")]
//! Interoperability checks for datasets created with unallocated storage.

mod schemas;
mod support;
mod typed;

pub(super) use self::support::assert_deferred_layout;
