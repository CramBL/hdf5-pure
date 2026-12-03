//! Admission and work accounting for version 1 B-tree metadata traversal.

use alloc::collections::BTreeSet;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::address::StoredAddress;
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// State for a depth-first traversal with unique metadata-node admission and a work limit.
///
/// Charges one unit for each admitted node and each queued child pointer. Leaf payload
/// addresses are outside this stack.
pub(crate) struct V1TreeVisitState<V = ()> {
    width: OffsetWidth,
    visited: BTreeSet<StoredAddress>,
    pending: Vec<PendingV1Node<V>>,
    work: u64,
    limit: u64,
}

impl V1TreeVisitState<()> {
    /// Starts a traversal with [`DEFAULT_WORK_LIMIT`] units of work.
    pub(crate) fn new(root: StoredAddress, width: OffsetWidth) -> Self {
        Self::with_limit(root, width, DEFAULT_WORK_LIMIT)
    }

    /// Starts a traversal with a caller-selected work limit.
    pub(crate) fn with_limit(root: StoredAddress, width: OffsetWidth, limit: u64) -> Self {
        Self::with_root_state_and_limit(root, (), width, limit)
    }

    /// Queues children with their parent's checked child level.
    ///
    /// The caller passes children in traversal order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ResourceLimit`] if queuing exceeds the work limit, or an error
    /// from `children`. Children queued before an error remain in the stack.
    pub(crate) fn push_children(
        &mut self,
        parent: V1InternalNode,
        children: impl Iterator<Item = Result<StoredAddress, FormatError>>,
    ) -> Result<(), FormatError> {
        self.push_children_with(parent, children.map(|child| child.map(|addr| (addr, ()))))
    }
}

impl<V> V1TreeVisitState<V> {
    /// Starts a traversal with per-node state and [`DEFAULT_WORK_LIMIT`] units of work.
    pub(crate) fn with_root_state(root: StoredAddress, root_state: V, width: OffsetWidth) -> Self {
        Self::with_root_state_and_limit(root, root_state, width, DEFAULT_WORK_LIMIT)
    }

    /// Starts a traversal with per-node state and a caller-selected work limit.
    pub(crate) fn with_root_state_and_limit(
        root: StoredAddress,
        root_state: V,
        width: OffsetWidth,
        limit: u64,
    ) -> Self {
        Self {
            width,
            visited: BTreeSet::new(),
            pending: Vec::from([PendingV1Node {
                address: root,
                expected_level: None,
                state: root_state,
            }]),
            work: 0,
            limit,
        }
    }

    /// Admits the next metadata node before the caller reads it.
    ///
    /// Returns `None` when the stack is empty.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if the address exceeds the offset width,
    /// [`FormatError::InvalidBTreeSignature`] if it is undefined or already visited, and
    /// [`FormatError::ResourceLimit`] if admission exceeds the work limit.
    pub(crate) fn next(&mut self) -> Result<Option<AdmittedV1Node<V>>, FormatError> {
        let Some(node) = self.pending.pop() else {
            return Ok(None);
        };
        let max = StoredAddress::undefined(self.width).get();
        if node.address.get() > max {
            return Err(FormatError::AddressTooLarge {
                address: node.address.get(),
                offset_size: self.width.get(),
            });
        }
        if node.address.is_undefined(self.width) || !self.visited.insert(node.address) {
            return Err(FormatError::InvalidBTreeSignature);
        }
        self.charge()?;
        Ok(Some(AdmittedV1Node {
            address: node.address,
            expected_level: node.expected_level,
            state: node.state,
        }))
    }

    /// Queues children and their associated per-node state with the parent's checked child level.
    ///
    /// The caller passes children in traversal order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ResourceLimit`] if queuing exceeds the work limit, or an error
    /// from `children`. Children queued before an error remain in the stack.
    pub(crate) fn push_children_with(
        &mut self,
        parent: V1InternalNode,
        children: impl Iterator<Item = Result<(StoredAddress, V), FormatError>>,
    ) -> Result<(), FormatError> {
        let start = self.pending.len();
        for child in children {
            self.charge()?;
            let (address, state) = child?;
            self.pending.push(PendingV1Node {
                address,
                expected_level: Some(parent.child_level),
                state,
            });
        }
        self.pending[start..].reverse();
        Ok(())
    }

    fn charge(&mut self) -> Result<(), FormatError> {
        let required = self.work.saturating_add(1);
        if self.work == u64::MAX || required > self.limit {
            return Err(FormatError::ResourceLimit {
                limit: self.limit,
                required,
            });
        }
        self.work = required;
        Ok(())
    }
}

struct PendingV1Node<V> {
    address: StoredAddress,
    expected_level: Option<u8>,
    state: V,
}

/// A defined, representable metadata-node address admitted once for a traversal.
///
/// Holds the expected child level when the node has a parent, and any caller-supplied per-node
/// state.
#[derive(Debug)]
pub(crate) struct AdmittedV1Node<V = ()> {
    address: StoredAddress,
    expected_level: Option<u8>,
    state: V,
}

impl<V> AdmittedV1Node<V> {
    /// Returns the stored address to read.
    pub(crate) fn address(&self) -> StoredAddress {
        self.address
    }

    /// Splits this admitted node into the stateless admission token and its per-node state.
    pub(crate) fn into_parts(self) -> (AdmittedV1Node<()>, V) {
        (
            AdmittedV1Node {
                address: self.address,
                expected_level: self.expected_level,
                state: (),
            },
            self.state,
        )
    }

    /// Checks the decoded level against the parent's expected child level.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidBTreeSignature`] if the levels differ.
    pub(crate) fn parse_level(self, level: u8) -> Result<V1NodeLevel, FormatError> {
        if self
            .expected_level
            .is_some_and(|expected| level != expected)
        {
            return Err(FormatError::InvalidBTreeSignature);
        }
        Ok(match level.checked_sub(1) {
            Some(child_level) => V1NodeLevel::Internal(V1InternalNode { child_level }),
            None => V1NodeLevel::Leaf,
        })
    }
}

/// A checked leaf level or an internal level with its expected child level.
pub(crate) enum V1NodeLevel {
    Internal(V1InternalNode),
    Leaf,
}

/// An internal node's checked child level.
pub(crate) struct V1InternalNode {
    child_level: u8,
}

/// The default allowance for admitted nodes and queued child pointers in one traversal.
const DEFAULT_WORK_LIMIT: u64 = 16_777_216;

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::address::StoredAddressExt;

    #[rstest]
    #[case::root(0, 1)]
    #[case::edge(1, 2)]
    #[case::child(2, 3)]
    fn visit_work_exhaustion_returns_resource_limit(#[case] limit: u64, #[case] required: u64) {
        let mut visits =
            V1TreeVisitState::with_limit(StoredAddress::ZERO, OffsetWidth::Eight, limit);
        let result = (|| {
            let root = visits.next()?.unwrap();
            let V1NodeLevel::Internal(parent) = root.parse_level(1)? else {
                panic!("expected internal root");
            };
            visits.push_children(parent, core::iter::once(Ok(StoredAddress::new(64))))?;
            visits.next()?;
            Ok::<(), FormatError>(())
        })();
        assert_eq!(
            result.unwrap_err(),
            FormatError::ResourceLimit { limit, required }
        );
    }

    #[test]
    fn completed_work_at_limit_succeeds() {
        let mut visits = V1TreeVisitState::with_limit(StoredAddress::ZERO, OffsetWidth::Eight, 1);
        assert_eq!(
            visits.next().unwrap().unwrap().address(),
            StoredAddress::ZERO
        );
        assert!(visits.next().unwrap().is_none());
    }

    #[rstest]
    #[case::two(OffsetWidth::Two)]
    #[case::four(OffsetWidth::Four)]
    #[case::eight(OffsetWidth::Eight)]
    fn undefined_root_returns_invalid_btree_signature(#[case] width: OffsetWidth) {
        let mut visits = V1TreeVisitState::new(StoredAddress::undefined(width), width);
        let error = visits.next().unwrap_err();
        assert_eq!(error, FormatError::InvalidBTreeSignature);
    }

    #[rstest]
    #[case::two(OffsetWidth::Two)]
    #[case::four(OffsetWidth::Four)]
    fn unrepresentable_root_returns_address_too_large(#[case] width: OffsetWidth) {
        let address = StoredAddress::undefined(width).get() + 1;
        let mut visits = V1TreeVisitState::new(StoredAddress::new(address), width);
        let error = visits.next().unwrap_err();
        assert_eq!(
            error,
            FormatError::AddressTooLarge {
                address,
                offset_size: width.get()
            }
        );
    }

    #[test]
    fn stateful_traversal_preserves_child_state_in_traversal_order() {
        let mut visits =
            V1TreeVisitState::with_root_state(StoredAddress::new(10), "root", OffsetWidth::Eight);
        let (root, state) = visits.next().unwrap().unwrap().into_parts();
        assert_eq!(root.address(), StoredAddress::new(10));
        assert_eq!(state, "root");

        let V1NodeLevel::Internal(parent) = root.parse_level(1).unwrap() else {
            panic!("expected internal root");
        };
        visits
            .push_children_with(
                parent,
                [
                    Ok((StoredAddress::new(20), "first")),
                    Ok((StoredAddress::new(30), "second")),
                ]
                .into_iter(),
            )
            .unwrap();

        let (first, first_state) = visits.next().unwrap().unwrap().into_parts();
        assert_eq!(
            (first.address(), first_state),
            (StoredAddress::new(20), "first")
        );
        let (second, second_state) = visits.next().unwrap().unwrap().into_parts();
        assert_eq!(
            (second.address(), second_state),
            (StoredAddress::new(30), "second")
        );
        assert!(visits.next().unwrap().is_none());
    }
}
