//! Shared datatype definitions, checked layouts, and element sizing.

pub(super) mod array;
pub(super) mod byte_order;
pub(super) mod complex;
pub(super) mod compound;
pub(super) mod compound_builder;
pub(super) mod compound_member;
pub(super) mod definition;
pub(super) mod enumeration;
pub(super) mod enumeration_builder;
mod formatting;
pub(super) mod layout;
pub(super) mod member_name;
pub(super) mod numeric_kind;
pub(super) mod opaque;
pub(super) mod reference;
pub(super) mod stored_size;
pub(super) mod string;
pub(super) mod variable_length;
