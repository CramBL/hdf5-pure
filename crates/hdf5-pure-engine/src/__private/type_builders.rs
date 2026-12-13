//! Internal builder extensions and staging helpers shared with the workspace.

pub use crate::type_builders::AttrSpec;
pub use crate::type_builders::AttributeSpecs;
pub use crate::type_builders::CommittedDatatype;
#[cfg(feature = "std")]
pub use crate::type_builders::ContiguousProductionPlan;
pub use crate::type_builders::DatasetBuilderExt;
pub use crate::type_builders::FinishedGroupExt;
pub use crate::type_builders::FinishedGroupParts;
pub use crate::type_builders::GroupBuilderExt;
pub use crate::type_builders::ObjectRefPatch;
pub use crate::type_builders::ObjectRefTarget;
pub use crate::type_builders::VlStringElement;
pub use crate::type_builders::VlStringStaging;
pub use crate::type_builders::build_attr_message;
pub use crate::type_builders::build_global_heap_collections;
pub use crate::type_builders::make_object_reference_type;
pub use crate::type_builders::make_vlen_string_type;
pub use crate::type_builders::patch_vl_refs_masked_with_width;
pub use crate::type_builders::patch_vl_refs_with_width;
pub use crate::type_builders::write_reference_address;
