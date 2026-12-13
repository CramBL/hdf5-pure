//! Builder types for HDF5 datatypes, attributes, datasets, and groups.

#[cfg(all(test, feature = "serde"))]
pub(crate) use hdf5_pure_engine::__private::type_builders::AttrSpec;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::ContiguousProductionPlan;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::type_builders::DatasetBuilderExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::type_builders::FinishedGroupExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::type_builders::GroupBuilderExt;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::type_builders::ObjectRefPatch;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_engine::__private::type_builders::ObjectRefTarget;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::VlStringElement;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::VlStringStaging;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::build_attr_message;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::build_global_heap_collections;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::make_object_reference_type;
#[cfg(test)]
pub(crate) use hdf5_pure_engine::__private::type_builders::make_vlen_string_type;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::patch_vl_refs_masked_with_width;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::patch_vl_refs_with_width;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::type_builders::write_reference_address;
#[cfg(feature = "serde")]
pub(crate) use hdf5_pure_engine::FinishedGroup;
pub use hdf5_pure_engine::{
    CompoundTypeBuilder, DatasetBuilder, GroupBuilder, make_f32_type, make_f64_type, make_i8_type,
    make_i16_type, make_i32_type, make_i64_type, make_u8_type, make_u16_type, make_u32_type,
    make_u64_type,
};
#[cfg(feature = "std")]
pub use hdf5_pure_engine::{DatasetBlock, DatasetDataProducer};

#[cfg(test)]
mod tests;
