//! The walk of a group's version 1 B-tree to its symbol table nodes.

mod traversal;
pub mod visit;

pub(crate) use self::traversal::collect_symbol_table_nodes;
pub(crate) use self::traversal::collect_symbol_table_nodes_from_source;

#[cfg(test)]
mod tests;
