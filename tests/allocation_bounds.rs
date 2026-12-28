//! Allocation bounds for reads, writes, editing sessions, and repacks.
//!
//! Every bound here is a statement about how the work *scales* — a windowed read
//! allocates on the order of its window, a chunked read allocates a fixed number
//! of blocks per chunk — so it holds on every platform, where an exact count does
//! not. Those are pinned on one platform, by the snapshot tests here and in
//! `tests/allocation_baseline.rs`.
//!
//! Scaling is not the same as unbreakable, and the margins differ: some byte and
//! peak bounds have too much headroom to notice a `Vec` growth step, while
//! `BLOCKS_PER_CHUNK` sits about 3% above a measured
//! 3.00-per-chunk rate on purpose — one more allocation *inside the per-chunk
//! loop* is exactly what it exists to catch, and a growth step there would fail
//! it too. That is the trade it is meant to make.
//!
//! Measurements use [`allocation::measure`]. Read bounds include an output-size floor, and
//! statistics polls use a separate allocating control before asserting zero allocations.

// heapscope unwinds with the frame-pointer convention, which it implements for
// x86_64 and aarch64 only, and on any other target the profiler errors at
// startup.
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#![cfg(test)]

extern crate alloc;

#[path = "allocation_bounds/append.rs"]
mod append;
#[path = "allocation_bounds/commit.rs"]
mod commit;
#[path = "allocation_bounds/copy.rs"]
mod copy;
#[path = "allocation_bounds/damaged_size.rs"]
mod damaged_size;
#[path = "allocation_bounds/datatype_metadata.rs"]
mod datatype_metadata;
#[path = "allocation_bounds/extensible_array.rs"]
mod extensible_array;
#[path = "allocation_bounds/file_space.rs"]
mod file_space;
#[path = "allocation_bounds/format_encoding.rs"]
mod format_encoding;
#[path = "allocation_bounds/fragmented_session.rs"]
mod fragmented_session;
#[path = "allocation_bounds/free_space.rs"]
mod free_space;
#[path = "allocation_bounds/global_heap.rs"]
mod global_heap;
#[path = "allocation_bounds/object_header.rs"]
mod object_header;
#[path = "allocation_bounds/open_and_swmr.rs"]
mod open_and_swmr;
#[path = "allocation_bounds/read.rs"]
mod read;
#[path = "allocation_bounds/read_chunked.rs"]
mod read_chunked;
#[path = "allocation_bounds/repack.rs"]
mod repack;
#[path = "allocation_bounds/support.rs"]
mod support;
#[path = "allocation_bounds/write.rs"]
mod write;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();
