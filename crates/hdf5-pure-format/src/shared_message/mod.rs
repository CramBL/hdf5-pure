//! The shared message reference, the body a message record holds in place of a shared message.
//!
//! The reference is defined in "Data Object Header Messages" of the [format specification, version
//! 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_dataobject_hdr_msg

mod reference;
pub(crate) mod write;

pub(crate) use self::reference::Unresolvable;
pub use self::reference::{
    DatatypeLocation, FHEAP_ID_LEN, SharedLocation, SharedMessageRef, SharedResolver,
};
pub use self::write::PreparedSharedReference;

#[cfg(test)]
mod tests;
