//! Datatype message bodies defined in "The Datatype Message" of the [format specification,
//! version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage

pub mod containers;
mod enumeration;
pub mod float_context;
pub mod leaf;
mod message;

pub use self::enumeration::{
    enum_with_padded_sequence_parent, float_enum_body, float_enum_dataset,
};
pub use self::message::{
    Class, DATATYPE_SIZE_BYTES, LegacyReference, VariableLengthSequence, array,
    committed_reference, complex, f64_le, fixed_string, header, object_reference, variable_length,
};
