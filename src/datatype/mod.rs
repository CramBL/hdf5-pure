pub use hdf5_pure_core::CharacterSet;
pub use hdf5_pure_core::Datatype;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_core::ReferenceType;
#[cfg(test)]
pub use hdf5_pure_core::StringPadding;

#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::element_size_usize;
pub(crate) use hdf5_pure_format::__private::stored_element_size;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_format::__private::stored_element_size_usize;

pub use hdf5_pure_format::__private::EmbeddedReferenceSlots;
pub use hdf5_pure_format::__private::class_may_hold_object_address;
pub use hdf5_pure_format::__private::datatype_holds_file_address;
pub use hdf5_pure_format::__private::datatype_holds_object_address;
pub use hdf5_pure_format::__private::embedded_reference_slots;

#[cfg(test)]
pub(crate) mod byte_order;
#[cfg(test)]
pub(crate) mod layout;
