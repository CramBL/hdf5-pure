//! Internal builder extensions and staging helpers shared with the workspace.

pub use crate::type_builders::AttrSpec;
pub use crate::type_builders::AttributeSpecs;
#[cfg(feature = "std")]
pub use crate::type_builders::ContiguousProductionPlan;
pub use crate::type_builders::DatasetBuilderExt;
pub use crate::type_builders::GroupBuilderExt;
pub use crate::type_builders::ObjectRefPatch;
pub use crate::type_builders::ObjectRefTarget;
pub use crate::type_builders::VlStringElement;
pub use crate::type_builders::VlStringStaging;
