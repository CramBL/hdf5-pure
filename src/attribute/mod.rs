//! The attributes of an object, read through its object header.

pub(crate) use hdf5_pure_format::__private::AttributeMessage;
pub(crate) use hdf5_pure_metadata::__private::attribute::{
    decode_attribute, visit_dense_attribute_messages_from_source,
};
pub(crate) use hdf5_pure_metadata::__private::attribute::{
    extract_attributes_full, extract_attributes_full_from_bytes, extract_stored_attributes,
};

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

#[cfg(test)]
mod tests;
