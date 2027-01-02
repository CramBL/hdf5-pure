//! Compact and dense attribute reading, decoding, and storage inspection.

pub use crate::attribute::AttributeCollectionError;
pub use crate::attribute::DenseAttributeCursor;
pub use crate::attribute::DenseAttributeOrder;
pub use crate::attribute::InspectedAttributeCollection;
pub use crate::attribute::StoredAttribute;
pub use crate::attribute::collect_dense_attribute_index_storage_extents;
pub use crate::attribute::decode_attribute;
pub use crate::attribute::extract_attributes_full;
pub use crate::attribute::extract_attributes_full_from_bytes;
pub use crate::attribute::extract_stored_attributes;
pub use crate::attribute::extract_stored_attributes_with;
pub use crate::attribute::find_attribute;
pub use crate::attribute::find_attribute_from_bytes;
pub use crate::attribute::inspect_attribute_collection;
pub use crate::attribute::inspect_attribute_info_storage;
pub use crate::attribute::visit_dense_attribute_messages_from_source;
