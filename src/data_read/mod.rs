//! Raw data reading and typed conversion for HDF5 datasets.

mod decode;
mod primitive;
mod raw;
#[cfg(test)]
mod tests;

pub(crate) use hdf5_pure_data::__private::effective_numeric;

pub(crate) use self::decode::{
    NumericDecoder, read_as_f64, read_as_i64, read_as_strings, read_as_u64,
};
#[cfg(any(feature = "std", test))]
pub(crate) use self::decode::{
    read_as_f32, read_as_i8, read_as_i16, read_as_i32, read_as_u8, read_as_u16, read_as_u32,
};
pub(crate) use self::primitive::NumericReadTarget;
#[cfg(test)]
pub(crate) use self::raw::read_raw_data;
#[cfg(feature = "std")]
pub(crate) use self::raw::{read_raw_data_cached, read_raw_data_cached_from_source};
