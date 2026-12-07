//! Stored-value element traits and decoders.

mod fixed_bytes;
mod stored;
#[cfg(test)]
mod tests;

pub use self::fixed_bytes::ByteArrayDecoder;
pub use self::stored::{AsciiDecoder, ElementDecoder, StoredElement};
