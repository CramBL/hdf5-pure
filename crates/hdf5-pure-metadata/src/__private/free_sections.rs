//! Persisted free-section discovery and section-range checks.

pub use crate::free_sections::{
    FreeSectionsError, ManagerLocation, PersistedManager, PersistedManagerRole,
    PersistedManagerSource, PersistedManagers, check_free_section_range, sort_and_check_sections,
};
