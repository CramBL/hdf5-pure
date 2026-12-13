//! Raw dataset byte readers over resident buffers and stored-coordinate sources.

mod raw;

pub(crate) use hdf5_pure_data::__private::{
    read_as_f32, read_as_f64, read_as_i8, read_as_i16, read_as_i32, read_as_i64, read_as_strings,
    read_as_u8, read_as_u16, read_as_u32, read_as_u64,
};

#[cfg(test)]
use self::raw::TEST_WIDTHS;
#[cfg(test)]
pub(crate) use self::raw::read_raw_data;
pub(crate) use self::raw::read_raw_data_cached;
pub(crate) use self::raw::read_raw_data_cached_from_source;
pub use self::raw::read_raw_data_full;
#[cfg(test)]
use self::raw::read_raw_data_full_from_source;

#[cfg(test)]
mod tests;
