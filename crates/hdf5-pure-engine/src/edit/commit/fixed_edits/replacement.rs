use alloc::collections::BTreeMap;

use super::creations::PlannedGroupSpec;
use crate::edit::object_header::ObjectHeaderChunks;
use crate::edit::object_header::fixed_v2_counts::V2ReferenceCountError;
use crate::edit::staging::{
    StagedCommittedDatatype, StagedDataset, StagedEdits, StagedSymbolicLink,
};
use crate::error::Error;
use crate::object_path::ObjectPathBuf;

pub(super) fn validate_replacement_conflicts(
    staged: &StagedEdits,
    new_groups: &BTreeMap<ObjectPathBuf, PlannedGroupSpec>,
    add_targets: &[ObjectPathBuf],
) -> Result<(), Error> {
    let delete_targets = staged.deletes();
    for (i, deleted) in delete_targets.iter().enumerate() {
        if deleted.split_leaf().is_none() {
            return Err(Error::EditUnsupported("cannot delete the root group"));
        }
        for (j, other) in delete_targets.iter().enumerate() {
            if i != j && other.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "overlapping deletions in one commit\n\
                     HINT: delete the common parent only",
                ));
            }
        }
    }

    for deleted in delete_targets {
        let recreated = add_targets.iter().any(|target| target == deleted);
        if recreated {
            for group in staged.groups() {
                for len in 1..group.path.len() {
                    let ancestor = group.path.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for StagedDataset { parent, .. } in staged.datasets() {
                for len in 1..=parent.len() {
                    let ancestor = parent.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for StagedSymbolicLink { parent, .. } in staged.symbolic_links() {
                for len in 1..=parent.len() {
                    let ancestor = parent.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for StagedCommittedDatatype { parent, .. } in staged.committed_datatypes() {
                for len in 1..=parent.len() {
                    let ancestor = parent.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for (path, _) in staged.group_attrs() {
                for len in 1..=path.len() {
                    let ancestor = path.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for dst in staged
                .copies()
                .iter()
                .map(|entry| &entry.dst)
                .chain(staged.cross_copies().iter().map(|entry| &entry.dst))
            {
                for len in 1..dst.len() {
                    let ancestor = dst.prefix(len);
                    if ancestor.starts_with(deleted) && !new_groups.contains_key(&ancestor) {
                        return Err(Error::EditUnsupported(
                            "a staged edit names a group at or under a replaced path that this \
                             commit does not itself create\n\
                             HINT: create it in the same commit, or use separate commits",
                        ));
                    }
                }
            }
            for entry in staged.copies() {
                if entry.src.starts_with(deleted) {
                    return Err(Error::EditUnsupported(
                        "a copy in this commit reads from a path the same commit replaces\n\
                         HINT: use separate commits",
                    ));
                }
            }
        }
        for added in add_targets {
            if recreated && added.starts_with(deleted) {
                continue;
            }
            if added.starts_with(deleted) || deleted.starts_with(added) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps an addition in the same commit\n\
                     HINT: replace the path instead, or use separate commits",
                ));
            }
        }
        for (path, _) in staged.group_attrs() {
            if recreated && path.starts_with(deleted) {
                continue;
            }
            if path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a group-attribute edit in the same commit\n\
                     HINT: use separate commits",
                ));
            }
        }
        for entry in staged.writes() {
            if entry.path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit\n\
                     HINT: use separate commits",
                ));
            }
        }
        for entry in staged.appends() {
            if !entry.op.raw().is_empty() && entry.path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit\n\
                     HINT: use separate commits",
                ));
            }
        }
        for (path, _) in staged.dataset_attrs() {
            if path.starts_with(deleted) {
                return Err(Error::EditUnsupported(
                    "a deletion overlaps a staged edit to a dataset in the same \
                     commit\n\
                     HINT: use separate commits",
                ));
            }
        }
    }

    Ok(())
}

pub(super) fn require_single_link_for_relocation(chunks: &ObjectHeaderChunks) -> Result<(), Error> {
    let stored = chunks.reference_count()?;
    if stored == 0 {
        return Err(V2ReferenceCountError::ZeroStoredCount.into());
    }
    if stored > 1 {
        return Err(Error::EditUnsupported(
            "cannot relocate an undersized object header with multiple hard links",
        ));
    }
    Ok(())
}
