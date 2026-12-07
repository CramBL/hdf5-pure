//! Fill patterns and owned chunk padding derived from Fill Value messages.

mod pattern;

pub use self::pattern::{FillPattern, PaddingFill};

#[cfg(test)]
mod tests;
