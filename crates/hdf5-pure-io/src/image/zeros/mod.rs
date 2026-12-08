//! Zero-filled image ranges emitted with a reusable scratch buffer.

mod emit;

pub use self::emit::ZERO_BATCH_BYTES;
pub use self::emit::ZeroEmitError;
pub use self::emit::appends;
pub use self::emit::emit;
pub use self::emit::emit_with_scratch;

#[cfg(test)]
mod tests;
