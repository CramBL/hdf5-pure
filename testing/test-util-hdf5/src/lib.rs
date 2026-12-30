//! Test helpers that read, write, and inspect files through `hdf5-pure-engine`, and through the
//! reference C libraries behind the `libhdf5` and `__matio` features.
//!
//! This crate depends on `test-util`, `hdf5-pure-engine`, and lower implementation crates.
//! Standalone format-byte builders without implementation dependencies live in `test-util`, and
//! `no_std` + `alloc` `ReadAt` and `Source` adapters live in `test-util-io`.

extern crate alloc;

pub mod __private;
pub mod aggregation;
pub mod assertion;
pub mod attr;
pub mod dataset;
pub mod dense_attributes;
pub mod edit_model;
pub mod file_builder;
pub mod file_space;
pub mod fixed_string;
pub mod fixtures;
mod free_sections;
pub mod generic_large;
pub mod global_heap;
pub mod heap_allocations;
pub mod huge_links;
pub mod identity;
pub mod legacy;
pub mod legacy_attributes;
pub mod legacy_chunked;
pub mod legacy_compound;
pub mod lock;
pub mod lzf;
pub mod mat_file;
pub mod mat_struct_array;
pub mod modern;
#[cfg(feature = "libhdf5")]
pub mod native;
pub mod object_copy;
pub mod paged;
pub mod paged_index;
pub mod reader;
pub mod session;
pub mod storage;
pub mod symbol_table;
pub mod userblock;

/// Includes the annotated item when the helper's HDF5 1.10 capability is enabled.
///
/// The helper's `__libhdf5-1.10` feature is enabled for HDF5 1.10 or later. The item is omitted
/// when it is disabled. The invoking crate can use this attribute without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// #[test_util_hdf5::hdf5_1_10_tests]
/// #[test]
/// fn tracked_group_fixture_has_expected_label() {
///     assert_eq!(test_util_hdf5::native::dense_links::GroupOrder::Tracked.label(), "tracked");
/// }
/// ```
pub use test_util_macros::hdf5_1_10_tests;

/// Includes the annotated item when only the helper's HDF5 1.10 release tier is enabled.
///
/// The item is included when `__libhdf5-1.10` is enabled and `__libhdf5-1.12` is disabled.
/// The invoking crate can use this attribute without defining a release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// #[test_util_hdf5::hdf5_1_10_series_tests]
/// #[test]
/// fn linked_library_is_in_the_1_10_series() {
///     let (major, minor, _) = libhdf5::library_version();
///     assert_eq!((major, minor), (1, 10));
/// }
/// ```
pub use test_util_macros::hdf5_1_10_series_tests;

/// Includes the annotated item when the helper's HDF5 1.12 capability is enabled.
///
/// The helper's `__libhdf5-1.12` feature is enabled for HDF5 1.12 or later. The item is omitted
/// when it is disabled. The invoking crate can use this attribute without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// #[test_util_hdf5::hdf5_1_12_tests]
/// #[test]
/// fn linked_library_is_at_least_1_12() {
///     assert!(libhdf5::library_version() >= (1, 12, 0));
/// }
/// ```
pub use test_util_macros::hdf5_1_12_tests;

/// Includes the annotated item when the helper's `__libhdf5-bundled` feature is enabled.
///
/// The invoking crate can use this attribute without defining a matching feature of its own.
///
/// # Examples
///
/// ```test_harness
/// #[test_util_hdf5::hdf5_bundled_tests]
/// #[test]
/// fn bundled_library_has_the_expected_version() {
///     assert_eq!(libhdf5::library_version(), (2, 3, 1));
/// }
/// ```
pub use test_util_macros::hdf5_bundled_tests;
