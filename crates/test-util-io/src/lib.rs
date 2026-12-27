//! Portable [`ReadAt`](hdf5_pure_core::__private::ReadAt) and [`Source`](hdf5_pure_core::Source)
//! test adapters.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod fail_rule;
mod read_at;
mod source;

pub use self::fail_rule::FailRule;
pub use self::read_at::{
    CountingReadAt, FailingReadAt, NonResidentBytes, ObservedReadAt, OriginReadAt,
    UnreachableReadAt,
};
pub use self::source::{
    CountingSource, FailingSource, MemorySource, OriginSource, RecordingSource, SharedSource,
};
