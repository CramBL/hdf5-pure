//! Attachment-order tracking for links staged in a group.

use alloc::vec::Vec;

use crate::creation_order::CreationOrder;
use crate::error::FormatError;

/// The attachment order of child links staged in a group.
///
/// While links are attached in canonical order (datasets, committed datatypes, then subgroups),
/// `explicit` is [`None`] with no heap allocation. Once a caller attaches a dataset after a
/// committed datatype or subgroup, or a committed datatype after a subgroup, [`ChildLinkOrder`]
/// allocates `explicit` and records every link in attachment order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ChildLinkOrder {
    explicit: Option<Vec<ChildLink>>,
}

impl ChildLinkOrder {
    /// Records a dataset attached to the group.
    ///
    /// The caller passes the staged child counts before pushing the dataset, so `counts.datasets`
    /// is the new dataset's group-local index.
    pub(crate) fn record_dataset(&mut self, counts: ChildLinkCounts) {
        let ChildLinkCounts {
            datasets,
            committed,
            groups,
        } = counts;
        match &mut self.explicit {
            Some(entries) => entries.push(ChildLink::Dataset(datasets)),
            None if committed == 0 && groups == 0 => {}
            None => {
                self.explicit = Some(Self::materialize(counts, ChildLink::Dataset(datasets)));
            }
        }
    }

    /// Records a committed datatype attached to the group.
    ///
    /// The caller passes the staged child counts before pushing the committed datatype, so
    /// `counts.committed` is the new datatype's group-local index.
    pub(crate) fn record_committed(&mut self, counts: ChildLinkCounts) {
        let ChildLinkCounts {
            datasets: _,
            committed,
            groups,
        } = counts;
        match &mut self.explicit {
            Some(entries) => entries.push(ChildLink::Committed(committed)),
            None if groups == 0 => {}
            None => {
                self.explicit = Some(Self::materialize(counts, ChildLink::Committed(committed)));
            }
        }
    }

    /// Records a subgroup attached to the group at `group_index`.
    ///
    /// Appends [`ChildLink::Group`] when an explicit list is present, and leaves canonical order
    /// unallocated otherwise.
    pub(crate) fn record_group(&mut self, group_index: usize) {
        if let Some(entries) = &mut self.explicit {
            entries.push(ChildLink::Group(group_index));
        }
    }

    /// Translates group-local [`ChildLink`] indices into flattened file-wide indices.
    ///
    /// Drops any explicit list when `creation_order` is [`CreationOrder::Untracked`], and leaves
    /// canonical order unallocated when [`Self::explicit`] returns [`None`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `creation_order` is [`CreationOrder::Tracked`] or
    /// [`CreationOrder::Indexed`] and the explicit list has a different length from the staged
    /// children or an out-of-bounds child index.
    pub(crate) fn resolve(
        self,
        creation_order: CreationOrder,
        dataset_indices: &[usize],
        committed_indices: &[usize],
        group_indices: &[usize],
    ) -> Result<Self, FormatError> {
        if creation_order == CreationOrder::Untracked {
            return Ok(Self::default());
        }
        let Some(mut local_order) = self.explicit else {
            return Ok(Self::default());
        };
        let expected = dataset_indices.len() + committed_indices.len() + group_indices.len();
        if local_order.len() != expected {
            return Err(FormatError::Internal(
                "group link call order differs from its staged children".into(),
            ));
        }
        for entry in &mut local_order {
            *entry = match *entry {
                ChildLink::Dataset(local) => {
                    dataset_indices.get(local).copied().map(ChildLink::Dataset)
                }
                ChildLink::Committed(local) => committed_indices
                    .get(local)
                    .copied()
                    .map(ChildLink::Committed),
                ChildLink::Group(local) => group_indices.get(local).copied().map(ChildLink::Group),
            }
            .ok_or_else(|| {
                FormatError::Internal("group link call order refers to an absent child".into())
            })?;
        }
        Ok(Self {
            explicit: Some(local_order),
        })
    }

    /// Returns the explicit attachment list, or [`None`] when the group's links are in canonical
    /// order.
    pub(crate) fn explicit(&self) -> Option<&[ChildLink]> {
        self.explicit.as_deref()
    }

    /// Allocates an explicit list with the canonical prefix for the staged [`ChildLinkCounts`]
    /// followed by `next`.
    fn materialize(
        ChildLinkCounts {
            datasets,
            committed,
            groups,
        }: ChildLinkCounts,
        next: ChildLink,
    ) -> Vec<ChildLink> {
        let mut entries = Vec::with_capacity(datasets + committed + groups + 1);
        entries.extend((0..datasets).map(ChildLink::Dataset));
        entries.extend((0..committed).map(ChildLink::Committed));
        entries.extend((0..groups).map(ChildLink::Group));
        entries.push(next);
        entries
    }
}

/// Staged child counts in a group before attaching the next child link.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ChildLinkCounts {
    pub(crate) datasets: usize,
    pub(crate) committed: usize,
    pub(crate) groups: usize,
}

/// Identifies one staged child link in its attachment order within a group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ChildLink {
    Committed(usize),
    Dataset(usize),
    Group(usize),
}
