//! The File Space Info message parser and writer.
//!
//! The parser reads versions 0 and 1 of the message into source-faithful fields, and
//! [`normalize_file_space_info_to_v1`] maps version 0 to the fields of version 1.
//! The writer writes version 1. HDF5 1.10.0 is the only release that writes version 0. The
//! addresses of the free-space managers follow the fixed fields only if the message persists free
//! space. The message is defined in "The File Space Info Message" of the [format specification,
//! version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo

mod message;
pub(crate) mod write;

pub use self::message::{
    DEFAULT_THRESHOLD, NUM_FILE_FSM_MANAGERS, normalize_file_space_info_to_v1,
    parse_file_space_info, serialize_file_space_info_v1,
};

#[cfg(test)]
mod tests;
