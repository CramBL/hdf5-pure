//! File-space fixture builders and inspection helpers shared across edit and interoperability
//! tests.

#[cfg(feature = "__libhdf5-1.10")]
pub mod admission;
pub mod chunk_holes;
pub mod churn;
pub mod endurance;
mod fixtures;
#[cfg(feature = "__libhdf5-1.10")]
pub mod fragmentation;
mod inspect;
#[cfg(feature = "__libhdf5-1.10")]
pub mod oracle;
pub mod persisted;
pub mod publication;
mod settings;

pub use self::fixtures::{
    STRATEGY_DELETED_ELEMENTS, STRATEGY_DELETED_LEN, fragmented_session,
    write_interior_hole_source, write_persisted_interior_hole, write_persisting_unlimited_i32,
    write_strategy_triplet,
};
#[cfg(feature = "__libhdf5-1.10")]
pub use self::fixtures::{libhdf5_write_strategy_triplet, write_native_persisted_sections};
#[cfg(feature = "libhdf5")]
pub use self::inspect::libhdf5_contiguous_extent;
#[cfg(feature = "__libhdf5-1.10")]
pub use self::inspect::libhdf5_free_sections;
pub use self::inspect::{
    assert_eof_matches_physical_size, contiguous_extent, raw_extents, serialized_manager_padding,
};
pub use self::settings::{FileSpaceConfiguration, build_settings};
