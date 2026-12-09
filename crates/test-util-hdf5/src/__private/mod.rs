//! Fixtures and observations shared by public API tests and owner-local inspection tests.

#[cfg(feature = "__libhdf5-1.10")]
pub mod array_index;
#[cfg(feature = "__libhdf5-1.10")]
pub mod c_object;
#[cfg(feature = "__libhdf5-1.10")]
pub mod creation_holes;
#[cfg(feature = "__libhdf5-1.10")]
pub mod heap_members;
mod index_header;
#[cfg(feature = "__libhdf5-1.10")]
pub mod ownership_append;
#[cfg(feature = "__libhdf5-1.10")]
pub mod unallocated_append;
pub mod width_workload;

pub use self::index_header::clear_index_header;
