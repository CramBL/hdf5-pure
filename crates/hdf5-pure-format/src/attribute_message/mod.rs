//! The Attribute message, which stores the name, datatype, dataspace, and data of one attribute.
//!
//! The message is defined in "The Attribute Message" of the [format specification, version
//! 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attribute

mod message;
pub(crate) mod read;
pub(crate) mod write;

pub use self::message::{
    AttributeContext, AttributeFieldRanges, AttributeInspection, AttributeMessage,
};
pub use self::read::DecodedAttribute;
pub use self::write::PreparedAttributeBody;

#[cfg(test)]
mod tests;
