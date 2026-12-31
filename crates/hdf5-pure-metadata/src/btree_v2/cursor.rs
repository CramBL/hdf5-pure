use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{BaseAddressExt as _, FileRange, ReadAt};
use hdf5_pure_core::{BaseAddress, FormatError, RelativeAddress};
use hdf5_pure_format::__private::{
    BTreeV2CollectionRoot, BTreeV2Layout, BTreeV2Node, BTreeV2NodeHandle, BTreeV2NodeView,
    Narrow as _,
};

use crate::view::StoredBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BTreeV2ReadPolicy {
    ClampedNodeSize,
    ExactEncodedLen,
}

#[derive(Debug)]
pub struct BTreeV2Cursor {
    layout: BTreeV2Layout,
    read_policy: BTreeV2ReadPolicy,
    retain_records: bool,
    visited: BTreeSet<RelativeAddress>,
    work: u64,
    limit: u64,
    pending_root: Option<BTreeV2NodeHandle>,
    internal_stack: Vec<InternalFrame>,
    leaf_records: Vec<u8>,
    leaf_index: usize,
    leaf_count: usize,
}

impl BTreeV2Cursor {
    pub fn new(layout: BTreeV2Layout, read_policy: BTreeV2ReadPolicy) -> Self {
        Self::with_work_limit(layout, read_policy, DEFAULT_WORK_LIMIT)
    }

    pub fn with_work_limit(
        layout: BTreeV2Layout,
        read_policy: BTreeV2ReadPolicy,
        limit: u64,
    ) -> Self {
        Self::build(layout, read_policy, true, limit)
    }

    pub(super) fn for_storage_walk(layout: BTreeV2Layout) -> Self {
        Self::for_storage_walk_with_limit(layout, DEFAULT_WORK_LIMIT)
    }

    pub(super) fn for_storage_walk_with_limit(layout: BTreeV2Layout, limit: u64) -> Self {
        Self::build(layout, BTreeV2ReadPolicy::ClampedNodeSize, false, limit)
    }

    fn build(
        layout: BTreeV2Layout,
        read_policy: BTreeV2ReadPolicy,
        retain_records: bool,
        limit: u64,
    ) -> Self {
        let pending_root = match layout.collection_root() {
            BTreeV2CollectionRoot::Empty | BTreeV2CollectionRoot::LegacyEmpty => None,
            BTreeV2CollectionRoot::NonEmpty(root) => Some(root.handle()),
        };
        Self {
            layout,
            read_policy,
            retain_records,
            visited: BTreeSet::new(),
            work: 0,
            limit,
            pending_root,
            internal_stack: Vec::new(),
            leaf_records: Vec::new(),
            leaf_index: 0,
            leaf_count: 0,
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private B-tree v2 cursor behind #[doc(hidden)] __private"
    )]
    pub fn peek_record(
        &mut self,
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
    ) -> Result<Option<&[u8]>, FormatError> {
        let read_policy = self.read_policy;
        let node_size = self.layout.node_size().to_u64();
        self.peek_record_with(|node| match read_policy {
            BTreeV2ReadPolicy::ClampedNodeSize => {
                let address = node.address();
                let node_len = node_size
                    .min(
                        RelativeAddress::new(source.len())
                            .checked_distance_from(address)
                            .unwrap_or(0),
                    )
                    .to_usize()?;
                source.read_metadata(address, node_len)
            }
            BTreeV2ReadPolicy::ExactEncodedLen => {
                let length = node.encoded_len()?;
                let start =
                    BaseAddress::new(source.metadata_origin()?.get()).resolve(node.address())?;
                FileRange::new(start, length.to_u64())?;
                source.read_metadata(node.address(), length)
            }
        })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private B-tree v2 cursor behind #[doc(hidden)] __private"
    )]
    pub fn peek_record_from_bytes(
        &mut self,
        source: StoredBytes<'_>,
    ) -> Result<Option<&[u8]>, FormatError> {
        match self.read_policy {
            BTreeV2ReadPolicy::ClampedNodeSize => self.peek_record_with(|node| {
                let file_data = source.metadata_frame().bytes();
                let start = node.address().get().to_usize()?;
                file_data.get(start..).ok_or(FormatError::UnexpectedEof {
                    expected: start,
                    available: file_data.len(),
                })
            }),
            BTreeV2ReadPolicy::ExactEncodedLen => self.peek_record(&source),
        }
    }

    pub fn advance(&mut self) {
        if self.leaf_index < self.leaf_count {
            self.leaf_index += 1;
            return;
        }
        if let Some(frame) = self.internal_stack.last_mut()
            && frame.at_record
        {
            frame.index += 1;
            frame.at_record = false;
        }
    }

    pub fn buffered_len(&self) -> usize {
        self.leaf_count - self.leaf_index
    }

    pub(super) fn peek_record_with<B: AsRef<[u8]>>(
        &mut self,
        mut read_node: impl FnMut(BTreeV2Node<'_>) -> Result<B, FormatError>,
    ) -> Result<Option<&[u8]>, FormatError> {
        while self.current_record().is_none() {
            if !self.step_next_node(&mut read_node)? {
                return Ok(None);
            }
        }
        Ok(self.current_record())
    }

    pub(super) fn walk_storage<B: AsRef<[u8]>>(
        mut self,
        mut read_node: impl FnMut(BTreeV2Node<'_>) -> Result<B, FormatError>,
    ) -> Result<(), FormatError> {
        while self.step_next_node(&mut read_node)? {}
        Ok(())
    }

    fn step_next_node<B: AsRef<[u8]>>(
        &mut self,
        read_node: &mut impl FnMut(BTreeV2Node<'_>) -> Result<B, FormatError>,
    ) -> Result<bool, FormatError> {
        let Some((source, handle)) = self.next_pending_node() else {
            return Ok(false);
        };
        let address = handle.address();
        let width = self.layout.offset_width();
        debug_assert!(address.get() <= RelativeAddress::undefined(width).get());
        if address.is_undefined(width) || self.visited.contains(&address) {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
        let mut next_work = checked_work(self.work, self.limit)?;
        let node = self.layout.node(handle)?;
        let bytes = read_node(node)?;
        let view = node.parse(bytes.as_ref())?;
        let (leaf_slice, leaf_count, next_frame) = if let Some(first_child) = view.child(0)? {
            let children = collect_children(
                &view,
                node,
                first_child,
                self.layout.is_indexed(),
                self.limit,
                &mut next_work,
            )?;
            let records = if self.retain_records {
                view.records_bytes().to_vec()
            } else {
                Vec::new()
            };
            (
                None,
                0,
                Some(InternalFrame {
                    records,
                    children,
                    index: 0,
                    at_record: false,
                }),
            )
        } else {
            let records = self.retain_records.then(|| view.records_bytes());
            (records, view.record_count(), None)
        };
        self.advance_parent_after_node(source);
        self.visited.insert(address);
        self.work = next_work;
        match next_frame {
            Some(frame) => self.internal_stack.push(frame),
            None => {
                if let Some(records) = leaf_slice {
                    self.leaf_records.clear();
                    self.leaf_records.extend_from_slice(records);
                    self.leaf_index = 0;
                    self.leaf_count = leaf_count;
                }
            }
        }
        Ok(true)
    }

    fn advance_parent_after_node(&mut self, source: PendingSource) {
        match source {
            PendingSource::Root => {
                self.pending_root = None;
            }
            PendingSource::Child => {
                let pop = match self.internal_stack.last_mut() {
                    Some(frame) if self.retain_records => {
                        if frame.index + 1 < frame.children.len() {
                            frame.at_record = true;
                            false
                        } else {
                            true
                        }
                    }
                    Some(frame) => {
                        frame.index += 1;
                        frame.index >= frame.children.len()
                    }
                    None => false,
                };
                if pop {
                    self.internal_stack.pop();
                }
            }
        }
    }

    fn next_pending_node(&self) -> Option<(PendingSource, BTreeV2NodeHandle)> {
        if let Some(frame) = self.internal_stack.last() {
            debug_assert!(!frame.at_record);
            return frame
                .children
                .get(frame.index)
                .copied()
                .map(|handle| (PendingSource::Child, handle));
        }
        self.pending_root
            .map(|handle| (PendingSource::Root, handle))
    }

    fn current_record(&self) -> Option<&[u8]> {
        let record_size = self.layout.record_size();
        if self.leaf_index < self.leaf_count {
            let start = self.leaf_index * record_size;
            return self.leaf_records.get(start..start + record_size);
        }
        let frame = self.internal_stack.last()?;
        if frame.at_record {
            let start = frame.index * record_size;
            return frame.records.get(start..start + record_size);
        }
        None
    }
}

#[derive(Debug)]
struct InternalFrame {
    records: Vec<u8>,
    children: Vec<BTreeV2NodeHandle>,
    index: usize,
    at_record: bool,
}

#[derive(Clone, Copy)]
enum PendingSource {
    Child,
    Root,
}

fn collect_children(
    view: &BTreeV2NodeView<'_, '_>,
    node: BTreeV2Node<'_>,
    first_child: BTreeV2Node<'_>,
    is_indexed: bool,
    limit: u64,
    work: &mut u64,
) -> Result<Vec<BTreeV2NodeHandle>, FormatError> {
    *work = checked_work(*work, limit)?;
    let record_count = view.record_count();
    let mut children = Vec::with_capacity(record_count + 1);
    let mut subtree_total = if is_indexed {
        first_child.total_records()
    } else {
        0
    };
    children.push(first_child.handle());
    for index in 1..=record_count {
        let child = view
            .child(index)?
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        *work = checked_work(*work, limit)?;
        if is_indexed {
            subtree_total = subtree_total
                .checked_add(child.total_records())
                .ok_or(FormatError::InvalidBTreeV2Signature)?;
        }
        children.push(child.handle());
    }
    if is_indexed {
        let expected_total = subtree_total
            .checked_add(record_count.to_u64())
            .ok_or(FormatError::InvalidBTreeV2Signature)?;
        if expected_total != node.total_records() {
            return Err(FormatError::InvalidBTreeV2Signature);
        }
    }
    Ok(children)
}

fn checked_work(work: u64, limit: u64) -> Result<u64, FormatError> {
    let required = work.saturating_add(1);
    if work == u64::MAX || required > limit {
        return Err(FormatError::ResourceLimit { limit, required });
    }
    Ok(required)
}

const DEFAULT_WORK_LIMIT: u64 = 16_777_216;
