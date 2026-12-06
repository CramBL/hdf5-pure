//! Fill patterns for dataset initialization and filter parameters.
//!
//! The format crate parses and serializes Fill Value messages. This module
//! applies their bytes to unallocated storage and translates serialization
//! errors for file operations.

mod pattern;

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::FillValueMessage;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::FillValueView;

pub(crate) use self::pattern::FillPattern;
#[cfg(any(feature = "std", test))]
pub(crate) use self::pattern::PaddingFill;

#[cfg(test)]
mod tests;
