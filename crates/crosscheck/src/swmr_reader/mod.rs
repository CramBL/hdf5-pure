//! Requests and observations for native reads of the rank-one dataset `d`.
//!
//! The `swmr-reader` fixture accepts a file path and a JSON-encoded [`Mode`] as arguments. It
//! writes and flushes [`START`] before opening the file. After reading the dataset and closing
//! the file, it writes one JSON-encoded [`Observation`]. On a native or infrastructure failure,
//! the fixture exits with a nonzero status.

mod protocol;

pub use self::protocol::{Failure, FailureKind, Mode, Observation, START, observe};

#[cfg(test)]
#[cfg(any(unix, windows))]
mod tests;
