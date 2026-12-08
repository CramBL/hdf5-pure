//! Sequential byte sinks for file assembly, re-exported from `hdf5-pure-io`.

pub(crate) use hdf5_pure_io::__private::ByteSink;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_io::__private::WriteSink;
