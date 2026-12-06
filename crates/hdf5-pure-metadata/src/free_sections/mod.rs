//! Discovers persisted free-space managers and checks free-section ranges and overlaps.

mod persisted;

pub use self::persisted::FreeSectionsError;
pub use self::persisted::ManagerLocation;
pub use self::persisted::PersistedManager;
pub use self::persisted::PersistedManagerRole;
pub use self::persisted::PersistedManagerSource;
pub use self::persisted::PersistedManagers;
pub use self::persisted::check_free_section_range;
pub use self::persisted::sort_and_check_sections;

#[cfg(test)]
mod tests;
