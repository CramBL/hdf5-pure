use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{FormatError, RelativeAddress};
use hdf5_pure_format::__private::{BTreeV1Node, FormatWidths, Narrow};

use super::visit::{AdmittedV1Node, V1InternalNode, V1NodeLevel, V1TreeVisitState};
use crate::view::PhysicalBytes;

/// Returns the stored symbol table node addresses in B-tree traversal order.
///
/// Resolves node addresses using the context captured in `physical` and parses nodes in the
/// complete original image. Reports [`FormatError::UnexpectedEof`] with physical positions and
/// the complete image's byte length.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeNodeType`] if a node's type is not 0,
/// [`FormatError::InvalidBTreeSignature`] for a repeated or undefined node address, inconsistent
/// entry counts, or an incorrect child level, and [`FormatError::ResourceLimit`] if the traversal
/// exceeds its work limit.
/// Returns [`FormatError::AddressTooLarge`] if a node address exceeds the offset width.
/// Returns errors from address resolution and [`BTreeV1Node::parse_at`].
pub(crate) fn collect_symbol_table_nodes(
    physical: PhysicalBytes<'_>,
    btree_address: RelativeAddress,
    widths: FormatWidths,
) -> Result<Vec<RelativeAddress>, FormatError> {
    collect_group_nodes(
        |address| {
            BTreeV1Node::parse_at(
                physical.bytes(),
                physical
                    .address_map()
                    .to_physical(address)?
                    .get()
                    .to_usize()?,
                widths,
            )
        },
        widths,
        btree_address,
    )
}

/// Returns the stored symbol table node addresses in B-tree traversal order from `source`.
///
/// Reads each node's complete header before checking the signature, then its entries in use and
/// trailing key, through [`ReadAt::read_metadata`]. Uses the source's captured effective base
/// and preserves its metadata ownership, physical ranges, and cache behavior.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeNodeType`] if a node's type is not 0,
/// [`FormatError::InvalidBTreeSignature`] for a repeated or undefined node address, inconsistent
/// entry counts, or an incorrect child level, and [`FormatError::ResourceLimit`] if the traversal
/// exceeds its work limit.
/// Returns [`FormatError::AddressTooLarge`] if a node address exceeds the offset width.
/// Returns errors from address resolution, node parsing, and source metadata reads.
pub(crate) fn collect_symbol_table_nodes_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    btree_address: RelativeAddress,
    widths: FormatWidths,
) -> Result<Vec<RelativeAddress>, FormatError> {
    collect_group_nodes(
        |address| BTreeV1Node::parse_from_source(source, address, widths),
        widths,
        btree_address,
    )
}

fn collect_group_nodes(
    mut read: impl FnMut(RelativeAddress) -> Result<BTreeV1Node, FormatError>,
    widths: FormatWidths,
    root: RelativeAddress,
) -> Result<Vec<RelativeAddress>, FormatError> {
    let mut visits = V1TreeVisitState::new(root, widths.offsets);
    let mut result = Vec::new();
    while let Some(admitted) = visits.next()? {
        let node = GroupNode::parse(read(admitted.address())?, admitted)?;
        match node {
            GroupNode::Internal { level, children } => {
                visits.push_children(level, children.into_iter().map(Ok))?;
            }
            GroupNode::Leaf(children) => result.extend(children),
        }
    }
    Ok(result)
}

/// A group node with checked entry counts and a checked level.
enum GroupNode {
    Internal {
        level: V1InternalNode,
        children: Vec<RelativeAddress>,
    },
    Leaf(Vec<RelativeAddress>),
}

impl GroupNode {
    fn parse(node: BTreeV1Node, admitted: AdmittedV1Node) -> Result<Self, FormatError> {
        if node.children.len() != usize::from(node.entries_used)
            || node.keys.len() != usize::from(node.entries_used) + 1
        {
            return Err(FormatError::InvalidBTreeSignature);
        }
        Ok(match admitted.parse_level(node.node_level)? {
            V1NodeLevel::Internal(level) => Self::Internal {
                level,
                children: node.children,
            },
            V1NodeLevel::Leaf => Self::Leaf(node.children),
        })
    }
}
