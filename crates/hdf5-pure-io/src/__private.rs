//! Portable storage I/O interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::byte_writer::ByteWriter;
#[cfg(feature = "std")]
pub use crate::byte_writer::IoWriter;
pub use crate::chunk_span::ChunkSpanReader;
pub use crate::chunk_span::MAX_SPAN_BYTES;
pub use crate::emission::Emission;
pub use crate::emission::EmissionError;
pub use crate::emission::Reservation;
pub use crate::image::BufferedStorage;
pub use crate::image::BufferedWrites;
pub use crate::image::FileImage;
pub use crate::image::InMemoryBackend;
pub use crate::image::ProbingSource;
pub use crate::image::StorageBackend;
pub use crate::image::StorageError;
pub use crate::image::WriteBuffering;
pub use crate::image::checked_range_end;
pub use crate::image::read_bounded;
pub use crate::image::zeros;
pub use crate::metadata_cache::LockedMetadataCache;
pub use crate::metadata_cache::MetadataCachingSource;
pub use crate::metadata_cache::MetadataReadCache;
pub use crate::source::BaseOffsetSource;
pub use crate::source::BytesSource;
#[cfg(feature = "std")]
pub use crate::source::ReadSeekSource;
pub use crate::source::SourceReader;
pub use crate::source::ValidatedSource;
