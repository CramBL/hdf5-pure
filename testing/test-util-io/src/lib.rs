//! Portable [`ReadAt`](hdf5_pure_core::__private::ReadAt) and [`Source`](hdf5_pure_core::Source)
//! test adapters.
//!
//! This crate depends only on `hdf5-pure-core` and builds with `no_std` and `alloc` under its
//! default features, with `std` enabling synchronized read recording. Standalone format-byte
//! builders live in `test-util`, and helpers that drive `hdf5-pure-engine` or reference C
//! libraries live in `test-util-hdf5`.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod fail_rule;
mod read_at;
mod source;

pub use self::fail_rule::FailRule;
pub use self::read_at::{
    CorruptOnceReadAt, CountingReadAt, FailingReadAt, NonResidentBytes, ObservedReadAt,
    OriginReadAt, UnreachableReadAt,
};
pub use self::source::{
    CountingSource, FailingSource, MemorySource, OriginSource, RecordingSource, SharedSource,
};
