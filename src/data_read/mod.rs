//! Raw data reading and typed conversion for HDF5 datasets.

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use self::tests::reading::read_raw_data;
#[cfg(test)]
pub(crate) use hdf5_pure_data::__private::{
    read_as_f32, read_as_f64, read_as_i16, read_as_i32, read_as_i64, read_as_strings, read_as_u16,
    read_as_u32, read_as_u64,
};
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::data_read as raw;
