//! Dataset fixtures, append modes, and filter pipelines shared by tests.
//!
//! [`Unlimited`] fixtures have rank one and an unlimited dimension. Native construction through
//! libhdf5 requires the `__libhdf5-1.10` feature.

mod append;
mod filter;
mod finite;
mod geometry;
mod read;
mod unlimited;
mod writer;

pub use self::append::{AppendMode, pure_append, pure_append_staged};
pub use self::filter::{Filter, Pipeline, SHUFFLE_DEFLATE_6, apply_filters};
pub use self::finite::{FiniteChunkIndex, write_finite_chunked_i32, write_single_chunk_i32};
#[cfg(feature = "__libhdf5-1.10")]
pub use self::finite::{
    write_native_empty_finite_chunked_i32, write_native_empty_single_chunk_i32,
};
pub use self::geometry::{
    INVALID_GEOMETRY_CASES, InvalidGeometryCase, WRITER_ONLY_INVALID_GEOMETRY_CASES,
};
#[cfg(feature = "libhdf5")]
pub use self::read::{read_libhdf5, read_libhdf5_strings};
pub use self::read::{read_pure, read_pure_strings};
pub use self::unlimited::{AppendInteropFixture, AppendRefusalFixture, Unlimited, incompressible};
pub use self::writer::{DatasetWriter, ScaleOffsetWriter};

#[cfg(test)]
mod tests;
