//! Datatype message layouts, retained descriptions, and parsing.

pub use self::representation::{
    CompoundV1Member, DatatypeMessage, DatatypeMessageMember, DatatypeProperties,
};
pub use self::version::{DatatypeVersion, FloatingPointByteOrder};
#[cfg(test)]
pub(super) use self::version::{FLOAT_BYTE_ORDER_HIGH_BIT, FLOAT_BYTE_ORDER_LOW_BIT};
pub use super::write::PreparedDatatype;

pub(super) mod atomic;
pub(super) mod compound_layout;
pub(super) mod decode;
pub(super) mod name_layout;
mod parse;
pub(super) mod representation;
pub(super) mod version;
