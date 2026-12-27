#![cfg(feature = "__libhdf5-1.10")]
//! Dataset fill values and creation metadata read through libhdf5 and the pure reader.

#[cfg(target_pointer_width = "64")]
mod large_extents;
mod metadata;
mod partial_chunks;
mod typed;
