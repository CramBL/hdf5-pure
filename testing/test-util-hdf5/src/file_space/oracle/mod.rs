//! Compares persisted free-space sections with an independent libhdf5 enumeration.
//!
//! [`assert_persisted_sections`] compares buffered and streaming facade reports with the C
//! enumeration at base-relative stored addresses and checks the recorded manager contents.
//! [`FreeSpaceOracleCheckpoint`] records paired free-section reports, creation properties,
//! and file sizes.

mod checkpoint;
mod inspect;
mod report;
mod section_map;

pub use self::checkpoint::{FreeSpaceOracleCheckpoint, observe};
pub use self::inspect::{assert_manager_metadata_bytes, assert_persisted_sections};
pub use self::section_map::{
    ExtentError, OracleError, SectionMap, enumeration_complete, enumeration_count,
};
