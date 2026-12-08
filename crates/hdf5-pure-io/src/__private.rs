//! Portable storage I/O interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::byte_sink::ByteSink;
#[cfg(feature = "std")]
pub use crate::byte_sink::WriteSink;
pub use crate::chunk_span::ChunkSpanReader;
pub use crate::chunk_span::MAX_SPAN_BYTES;
pub use crate::emission::Emission;
pub use crate::emission::EmissionError;
pub use crate::emission::Reservation;
pub use crate::image::BufferedWrites;
pub use crate::image::ByteStore;
pub use crate::image::FileImage;
pub use crate::image::HandleImage;
pub use crate::image::ImageError;
pub use crate::image::MirrorImage;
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
