//! Fill patterns and Fill Value message types for dataset initialization and filter parameters.

pub(crate) use hdf5_pure_data::__private::FillPattern;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_data::__private::PaddingFill;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::FillValueMessage;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::FillValueView;

#[cfg(test)]
mod tests;
