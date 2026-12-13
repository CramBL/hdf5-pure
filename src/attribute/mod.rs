//! The attributes of an object, read through its object header.
//!
//! In compact storage the object header stores one Attribute message per attribute, and in dense
//! storage the reader selects the object's attribute heap or the file's shared-message heap from
//! each index record's flags. The version 0 Attribute Info message stores the object's heap address
//! and is defined in "The Attribute Info Message" of the [format specification, version 4.0][spec].
//! A parsed message is an [`AttributeMessage`].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo

pub(crate) use hdf5_pure_format::__private::AttributeMessage;
pub(crate) use hdf5_pure_metadata::__private::attribute::{
    AttributeCollectionError, InspectedAttributeCollection, StoredAttribute,
    inspect_attribute_collection,
};
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::attribute::{
    collect_dense_attribute_index_storage_extents, decode_attribute, extract_attributes_full,
    extract_attributes_full_from_bytes, extract_stored_attributes, extract_stored_attributes_with,
    inspect_attribute_info_storage, visit_dense_attribute_messages_from_source,
};

#[cfg(test)]
pub(crate) use self::tests::extract_attributes;

#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
mod native_crosschecks;

#[cfg(test)]
mod tests;
