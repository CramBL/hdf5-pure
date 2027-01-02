//! Compact and dense attribute reading, decoding, and storage inspection.
//!
//! In compact storage, the object header stores one Attribute message per attribute. In dense
//! storage, the object's fractal heap or the file's shared-message heap stores each attribute,
//! and the version 0 Attribute Info message stores the heap and version 2 B-tree index addresses,
//! as defined in "The Attribute Info Message" of the [format specification, version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo

mod cursor;
mod read;

pub use self::cursor::DenseAttributeCursor;
pub use self::cursor::DenseAttributeOrder;
pub use self::read::AttributeCollectionError;
pub use self::read::InspectedAttributeCollection;
pub use self::read::StoredAttribute;
pub use self::read::collect_dense_attribute_index_storage_extents;
pub use self::read::decode_attribute;
pub use self::read::extract_attributes_full;
pub use self::read::extract_attributes_full_from_bytes;
pub use self::read::extract_stored_attributes;
pub use self::read::extract_stored_attributes_with;
pub use self::read::find_attribute;
pub use self::read::find_attribute_from_bytes;
pub use self::read::inspect_attribute_collection;
pub use self::read::inspect_attribute_info_storage;
pub use self::read::visit_dense_attribute_messages_from_source;

#[cfg(test)]
mod tests;
