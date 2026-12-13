#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::LengthWidth;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::OffsetWidth;
pub use hdf5_pure_format::__private::FormatWidths;
