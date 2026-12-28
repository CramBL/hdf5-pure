//! Dense attribute observations through pure and native readers.
//!
//! Independent construction lives in [`test_util::dense_attributes`]. The assertion
//! helpers check complete contents separately from heap and attribute-index storage.
//!
//! # Examples
//!
//! ```
//! use hdf5_pure_core::DatatypeByteOrder;
//! use hdf5_pure_engine::File;
//! use test_util::dense_attributes::Fixture;
//! use test_util_hdf5::dense_attributes;
//!
//! let fixture = Fixture::Dataset;
//! let bytes = fixture.build();
//! let file = File::from_bytes(bytes.clone())?;
//! dense_attributes::assert_contents(&file, fixture, DatatypeByteOrder::LittleEndian);
//! dense_attributes::assert_storage(&file, &bytes, fixture, DatatypeByteOrder::LittleEndian);
//! # Ok::<(), hdf5_pure_engine::Error>(())
//! ```

mod fixtures;
mod observe;

pub use self::fixtures::{largest_managed_payload, nine_attrs};
pub use self::observe::{assert_contents, assert_storage};
#[cfg(feature = "libhdf5")]
pub use self::observe::{assert_libhdf5_contents, write_libhdf5};
