//! Fractal heap ID prefixes, payloads, and encoding.

mod frame;
mod huge;
mod managed;
mod tiny;
pub(crate) mod write;

pub use frame::{FractalHeapIdKind, FractalHeapIdLayout, FractalHeapIdView};
pub use huge::{HugeHeapIdEncoding, HugeIndirectKey, HugeIndirectKeyEncoding, HugeObjectReference};
pub use managed::ManagedHeapIdEncoding;
pub use tiny::TinyHeapIdEncoding;
