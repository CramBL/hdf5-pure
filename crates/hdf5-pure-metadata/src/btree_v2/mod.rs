//! Traverses version 2 B-trees to read their records or enumerate their allocated storage.
//!
//! "Version 2 B-trees" of the [format specification, version 4.0][spec] defines separate `BTHD`
//! header, `BTIN` internal-node, and `BTLF` leaf-node layouts. The header's "Node Size" field is
//! the size in bytes of every B-tree node, not of the header. Its "Root Node Address" is undefined
//! for a tree with no records. Otherwise, "Depth" determines whether that root is a leaf or an
//! internal node. Record walks preserve tree order.
//! [`collect_btree_v2_storage_extents`] returns the header allocation and every
//! reachable full "Node Size" allocation in file-address order.
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2

mod cursor;
mod traversal;

pub use self::cursor::BTreeV2Cursor;
pub use self::cursor::BTreeV2ReadPolicy;
pub use self::traversal::BTreeV2Source;
pub use self::traversal::collect_btree_v2_records;
pub use self::traversal::collect_btree_v2_records_from_source;
pub use self::traversal::collect_btree_v2_storage_extents;
pub use self::traversal::search_btree_v2;

#[cfg(test)]
mod tests;
