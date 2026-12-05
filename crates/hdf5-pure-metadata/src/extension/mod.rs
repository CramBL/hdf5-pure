//! Decoded superblock-extension facts within an unchanged source phase.

mod read;

pub use self::read::ExtensionMessages;
pub use self::read::ExtensionSummary;
pub use self::read::OpeningMetadata;
pub use self::read::SharedTableSummary;

#[cfg(test)]
mod tests;
