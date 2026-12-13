//! Malformed dataset geometry cases for writer and editor validation tests.

use hdf5_pure_core::MaxExtent;
use hdf5_pure_engine::DatasetBuilder;

/// A malformed dataset geometry request shared by writer and editor validation tests.
#[derive(Clone, Copy)]
pub struct InvalidGeometryCase {
    /// Describes the invalid geometry in assertion failures.
    pub label: &'static str,
    /// Applies the invalid geometry to a dataset builder.
    pub configure: fn(&mut DatasetBuilder),
    /// Identifies the expected [`hdf5_pure_core::FormatError::InvalidChunkGeometry`] reason.
    pub expected: &'static str,
}

/// Geometry errors both initial writes and in-place dataset creation must reject.
pub const INVALID_GEOMETRY_CASES: &[InvalidGeometryCase] = &[
    InvalidGeometryCase {
        label: "auto-chunked empty shape",
        configure: |builder| {
            builder
                .with_f64_data(&[])
                .with_shape(&[0])
                .with_maxshape(&[MaxExtent::Unlimited]);
        },
        expected: "explicit chunk dimensions",
    },
    InvalidGeometryCase {
        label: "chunk rank mismatch",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4, 5, 6])
                .with_shape(&[2, 3])
                .with_chunks(&[2]);
        },
        expected: "chunk dimensions must have the same rank",
    },
    InvalidGeometryCase {
        label: "zero chunk dim",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_chunks(&[0]);
        },
        expected: "chunk dimensions must all be non-zero",
    },
    InvalidGeometryCase {
        label: "maxshape rank mismatch",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Unlimited])
                .with_chunks(&[2]);
        },
        expected: "maxshape must have the same rank",
    },
    InvalidGeometryCase {
        label: "scalar with chunks",
        configure: |builder| {
            builder
                .with_f64_data(&[1.0])
                .with_shape(&[])
                .with_chunks(&[1]);
        },
        expected: "a scalar dataset cannot be chunked",
    },
    InvalidGeometryCase {
        label: "maxshape below shape",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Fixed(2)]);
        },
        expected: "maxshape must be at least the current shape",
    },
];

/// Additional geometry errors covered by complete-file writer validation tests.
pub const WRITER_ONLY_INVALID_GEOMETRY_CASES: &[InvalidGeometryCase] = &[
    InvalidGeometryCase {
        label: "auto-chunked empty inner dim",
        configure: |builder| {
            builder
                .with_i32_data(&[])
                .with_shape(&[4, 0])
                .with_maxshape(&[MaxExtent::Unlimited, MaxExtent::Unlimited]);
        },
        expected: "explicit chunk dimensions",
    },
    InvalidGeometryCase {
        label: "a fixed maximum at the unlimited marker",
        configure: |builder| {
            builder
                .with_i32_data(&[1, 2, 3, 4])
                .with_shape(&[4])
                .with_maxshape(&[MaxExtent::Fixed(u64::MAX)])
                .with_chunks(&[2]);
        },
        expected: "the format's unlimited marker",
    },
];
