//! Zero-filled image ranges emitted with a reusable scratch buffer.

mod emit;

#[cfg(test)]
pub(super) use self::emit::ZERO_BATCH_BYTES;
#[cfg(any(test, doc))]
pub(super) use self::emit::{ZeroEmitError, emit_with_scratch};
pub(super) use self::emit::{appends, emit};

#[cfg(test)]
mod tests;
