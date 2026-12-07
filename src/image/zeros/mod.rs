//! Zero-filled image ranges emitted with a reusable scratch buffer.

mod emit;

#[cfg(test)]
use self::emit::ZERO_BATCH_BYTES;
pub(super) use self::emit::{appends, emit};

#[cfg(test)]
mod tests;
