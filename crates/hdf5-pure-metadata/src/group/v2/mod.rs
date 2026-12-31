//! Group child lookup, hard link listings, and path resolution through hard and soft links.
//!
//! Mixed-format readers parse the original image with its captured address map. Dense-storage
//! readers read at stored coordinates relative to the opened image's effective base.

mod cursor;
mod resolve;
pub mod storage;

pub use self::cursor::DenseGroupLinkCursor;
pub use self::cursor::DenseLinkIndexKind;
pub use self::resolve::ChildLookup;
pub use self::resolve::ChildTarget;
pub use self::resolve::GroupEntryProjection;
pub use self::resolve::ResolveError;
pub use self::resolve::collect_dense_group_index_storage_extents;
pub use self::resolve::find_child_target;
pub use self::resolve::find_child_target_from_bytes;
pub use self::resolve::find_group_link;
pub use self::resolve::find_group_link_from_bytes;
pub use self::resolve::resolve_dense_entries_from_source;
pub use self::resolve::resolve_group_entries;
pub use self::resolve::resolve_group_entries_from_bytes;
pub use self::resolve::resolve_link_path;
pub use self::resolve::resolve_path_any;
pub use self::resolve::resolve_path_any_from_bytes;
pub use self::resolve::resolve_read_path_any;
pub use self::resolve::resolve_read_path_any_from_bytes;

#[cfg(test)]
mod tests;
