//! Backends and adapters for [`Source`](hdf5_pure_core::Source).

mod adapters;
mod bytes;
#[cfg(feature = "std")]
mod read_seek;

pub use self::adapters::BaseOffsetSource;
pub use self::adapters::SourceReader;
pub use self::adapters::ValidatedSource;
pub(crate) use self::adapters::{metadata_range, require_metadata_length};
pub use self::bytes::BytesSource;
#[cfg(feature = "std")]
pub use self::read_seek::ReadSeekSource;
