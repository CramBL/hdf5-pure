pub use hdf5_pure_core::CharacterSet;
pub use hdf5_pure_core::CompoundMember;
pub use hdf5_pure_core::Datatype;
pub use hdf5_pure_core::ReferenceType;
pub use hdf5_pure_core::StringPadding;

pub(crate) use hdf5_pure_data::__private::NumericDecodePlan;
pub(crate) use hdf5_pure_data::__private::NumericEncoding;
pub(crate) use hdf5_pure_data::__private::datatype_class_name;

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::element_size_usize;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::stored_element_size;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::stored_element_size_usize;
pub(crate) use hdf5_pure_format::__private::stored_type_size;

#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::EmbeddedReferenceSlots;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::class_may_hold_object_address;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::datatype_holds_file_address;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::datatype_holds_object_address;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::embedded_reference_slots;

pub(crate) mod byte_order;
pub(crate) mod layout;
