//! Reads persisted free-space manager headers, section lists, and physical allocations.

mod read;

pub use self::read::PersistedSections;
pub use self::read::read_persisted_allocations;
pub use self::read::read_persisted_sections;

#[cfg(test)]
mod tests;
