//! HDF5 Filter Pipeline message parsing and serialization (message type 0x000B).
//!
//! Versions 1 and 2 are defined in "The Data Storage - Filter Pipeline Message" of the
//! [format specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter

mod pipeline;
pub(crate) mod write;

pub use self::pipeline::{FilterDescription, FilterPipeline, FilterPipelineError, VERSION_TWO};
pub use self::write::{FilterPipelineOutputTooSmall, PreparedFilterPipeline};
