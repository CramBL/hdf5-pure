//! Workloads and observations for comparisons of file address and length widths.

mod case;

pub use self::case::{Case, Index, Observation, Phase, Unsupported};

#[cfg(test)]
mod tests;
