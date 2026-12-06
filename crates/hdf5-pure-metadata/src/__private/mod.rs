//! Metadata implementation interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub mod attribute;
pub mod btree_v1;
pub mod btree_v2;
pub mod chunk_grid;
pub mod extensible_array;
pub mod fixed_array;
pub mod fractal_heap;
pub mod fractal_heap_storage;
pub mod free_sections;
pub mod free_space_manager;
pub mod global_heap;
pub mod group;
pub mod object_header;
pub mod shared_message;
pub mod sohm;
pub mod superblock;

pub use crate::address::AddressMap;
pub use crate::address::ImageBounds;
pub use crate::address::ImageFormat;
pub use crate::attribute_policy::AttributePolicy;
pub use crate::attribute_policy::AttributeStorage;
pub use crate::attribute_policy::DEFAULT_MAX_COMPACT;
pub use crate::extension::ExtensionMessages;
pub use crate::extension::ExtensionSummary;
pub use crate::extension::OpeningMetadata;
pub use crate::extension::SharedTableSummary;
pub use crate::filter_steps::FilterStepsRef;
pub use crate::object_graph::Expansion;
pub use crate::object_graph::GraphObject;
pub use crate::object_graph::HardLink;
pub use crate::object_graph::LinkIndex;
pub use crate::object_graph::ObjectGraph;
pub use crate::object_graph::ObjectId;
pub use crate::object_graph::ObjectIndex;
pub use crate::object_graph::ObjectTraversal;
pub use crate::object_graph::ObjectTree;
pub use crate::object_graph::TraversalBudget;
pub use crate::object_graph::TraversalError;
pub use crate::object_header::CountObservation;
pub use crate::object_header::HeaderCountAllocation;
pub use crate::object_header::ObjectHeaderChunk;
pub use crate::object_header::ObjectReferenceCountObserver;
pub use crate::object_path::LinkName;
pub use crate::object_path::LinkNameBuf;
pub use crate::object_path::ObjectPath;
pub use crate::object_path::ObjectPathBuf;
pub use crate::object_path::SoftLinkPath;
pub use crate::superblock::LocatedSuperblock;
pub use crate::view::PhysicalBytes;
pub use crate::view::PhysicalView;
pub use crate::view::RangeReader;
pub use crate::view::StoredBytes;
pub use crate::view::StoredView;
