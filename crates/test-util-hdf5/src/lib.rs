//! Test helpers that read or write a file through `hdf5-pure`'s own API, and through the
//! reference C libraries behind the `libhdf5` and `__matio` features.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]

pub mod __private;
#[cfg(feature = "libhdf5")]
pub mod absence;
pub mod aggregation;
#[cfg(feature = "__libhdf5-1.10")]
pub mod allocation_publication;
pub mod assertion;
pub mod attr;
#[cfg(feature = "libhdf5")]
pub mod attribute_versions;
#[cfg(feature = "__libhdf5-1.10")]
pub mod chunk_filter;
#[cfg(feature = "__libhdf5-1.10")]
pub mod creation_order;
pub mod dataset;
pub mod dataset_writer;
pub mod dense_attr;
pub mod dense_attributes;
#[cfg(feature = "libhdf5")]
pub mod dense_links;
#[cfg(feature = "__libhdf5-1.10")]
pub mod exotic_attributes;
#[cfg(feature = "libhdf5")]
pub mod file;
pub mod file_builder;
pub mod file_space;
#[cfg(feature = "__libhdf5-1.10")]
pub mod file_space_oracle;
pub mod fixed_string;
pub mod fixtures;
#[cfg(feature = "__libhdf5-bundled")]
pub mod fractal_heap;
mod free_sections;
pub mod free_space_churn;
pub mod free_space_endurance;
pub mod generic_large;
#[cfg(feature = "libhdf5")]
pub mod global_heap;
pub mod global_heap_fixture;
#[cfg(feature = "__libhdf5-1.10")]
pub mod group_filter;
pub mod heap_allocations;
#[cfg(feature = "libhdf5")]
pub mod heap_interop;
pub mod huge_links;
pub mod identity;
#[cfg(feature = "__libhdf5-1.10")]
pub mod large_page;
pub mod legacy;
pub mod legacy_attributes;
pub mod legacy_chunked;
pub mod legacy_compound;
pub mod lock;
pub mod lzf;
pub mod mat_file;
pub mod mat_struct_array;
pub mod modern;
#[cfg(feature = "__libhdf5-1.10")]
pub mod native_fixtures;
#[cfg(feature = "libhdf5")]
pub mod numeric;
pub mod object_copy;
#[cfg(feature = "__libhdf5-1.10")]
pub mod page_dense;
#[cfg(feature = "__libhdf5-1.10")]
pub mod page_managers;
#[cfg(feature = "__libhdf5-1.10")]
pub mod page_object_headers;
#[cfg(feature = "__libhdf5-1.10")]
pub mod page_publication;
pub mod paged;
pub mod paged_index;
pub mod reader;
#[cfg(feature = "libhdf5")]
pub mod region;
pub mod session;
#[cfg(feature = "libhdf5")]
pub mod soft_link;
#[cfg(feature = "__libhdf5-1.10")]
pub mod space_ownership;
pub mod storage;
pub mod symbol_table;
#[cfg(feature = "libhdf5")]
pub mod user_defined_link;
pub mod userblock;

/// Includes the supplied items when the helper's HDF5 1.10 capability is enabled.
///
/// The helper's `__libhdf5-1.10` feature is enabled for HDF5 1.10 or later. Items are omitted
/// when it is disabled. The invoking crate can use this macro without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_10_tests! {
///     #[test]
///     fn tracked_group_fixture_has_expected_label() {
///         assert_eq!(test_util_hdf5::dense_links::GroupOrder::Tracked.label(), "tracked");
///     }
/// }
/// ```
#[cfg(feature = "__libhdf5-1.10")]
#[macro_export]
macro_rules! hdf5_1_10_tests {
    ($($item:item)*) => { $($item)* };
}

/// Includes the supplied items when the helper's HDF5 1.10 capability is enabled.
///
/// The helper's `__libhdf5-1.10` feature is enabled for HDF5 1.10 or later. Items are omitted
/// when it is disabled. The invoking crate can use this macro without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_10_tests! {
///     #[test]
///     fn tracked_group_fixture_has_expected_label() {
///         assert_eq!(test_util_hdf5::dense_links::GroupOrder::Tracked.label(), "tracked");
///     }
/// }
/// ```
#[cfg(not(feature = "__libhdf5-1.10"))]
#[macro_export]
macro_rules! hdf5_1_10_tests {
    ($($item:item)*) => {};
}

/// Includes the supplied items when only the helper's HDF5 1.10 release tier is enabled.
///
/// Items are included when `__libhdf5-1.10` is enabled and `__libhdf5-1.12` is disabled.
/// The invoking crate can use this macro without defining a release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_10_series_tests! {
///     #[test]
///     fn linked_library_is_in_the_1_10_series() {
///         let (major, minor, _) = libhdf5::library_version();
///         assert_eq!((major, minor), (1, 10));
///     }
/// }
/// ```
#[cfg(all(feature = "__libhdf5-1.10", not(feature = "__libhdf5-1.12")))]
#[macro_export]
macro_rules! hdf5_1_10_series_tests {
    ($($item:item)*) => { $($item)* };
}

/// Includes the supplied items when only the helper's HDF5 1.10 release tier is enabled.
///
/// Items are included when `__libhdf5-1.10` is enabled and `__libhdf5-1.12` is disabled.
/// The invoking crate can use this macro without defining a release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_10_series_tests! {
///     #[test]
///     fn linked_library_is_in_the_1_10_series() {
///         let (major, minor, _) = libhdf5::library_version();
///         assert_eq!((major, minor), (1, 10));
///     }
/// }
/// ```
#[cfg(not(all(feature = "__libhdf5-1.10", not(feature = "__libhdf5-1.12"))))]
#[macro_export]
macro_rules! hdf5_1_10_series_tests {
    ($($item:item)*) => {};
}

/// Includes the supplied items when the helper's HDF5 1.12 capability is enabled.
///
/// The helper's `__libhdf5-1.12` feature is enabled for HDF5 1.12 or later. Items are omitted
/// when it is disabled. The invoking crate can use this macro without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_12_tests! {
///     #[test]
///     fn linked_library_is_at_least_1_12() {
///         assert!(libhdf5::library_version() >= (1, 12, 0));
///     }
/// }
/// ```
#[cfg(feature = "__libhdf5-1.12")]
#[macro_export]
macro_rules! hdf5_1_12_tests {
    ($($item:item)*) => { $($item)* };
}

/// Includes the supplied items when the helper's HDF5 1.12 capability is enabled.
///
/// The helper's `__libhdf5-1.12` feature is enabled for HDF5 1.12 or later. Items are omitted
/// when it is disabled. The invoking crate can use this macro without defining an HDF5
/// release feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_1_12_tests! {
///     #[test]
///     fn linked_library_is_at_least_1_12() {
///         assert!(libhdf5::library_version() >= (1, 12, 0));
///     }
/// }
/// ```
#[cfg(not(feature = "__libhdf5-1.12"))]
#[macro_export]
macro_rules! hdf5_1_12_tests {
    ($($item:item)*) => {};
}

/// Includes the supplied items when the helper's `__libhdf5-bundled` feature is enabled.
///
/// The invoking crate can use this macro without defining a matching feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_bundled_tests! {
///     #[test]
///     fn bundled_library_has_the_expected_version() {
///         assert_eq!(libhdf5::library_version(), (2, 2, 0));
///     }
/// }
/// ```
#[cfg(feature = "__libhdf5-bundled")]
#[macro_export]
macro_rules! hdf5_bundled_tests {
    ($($item:item)*) => { $($item)* };
}

/// Includes the supplied items when the helper's `__libhdf5-bundled` feature is enabled.
///
/// The invoking crate can use this macro without defining a matching feature of its own.
///
/// # Examples
///
/// ```test_harness
/// test_util_hdf5::hdf5_bundled_tests! {
///     #[test]
///     fn bundled_library_has_the_expected_version() {
///         assert_eq!(libhdf5::library_version(), (2, 2, 0));
///     }
/// }
/// ```
#[cfg(not(feature = "__libhdf5-bundled"))]
#[macro_export]
macro_rules! hdf5_bundled_tests {
    ($($item:item)*) => {};
}
