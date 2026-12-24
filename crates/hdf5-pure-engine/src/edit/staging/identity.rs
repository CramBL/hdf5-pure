use alloc::collections::BTreeSet;

/// Issues each [`CreationId`] and tracks the state of its creation.
#[derive(Default)]
pub(in crate::edit) struct CreationRegistry {
    next: u64,
    /// The number of the first identity issued for the current staged set.
    first_staged: u64,
    discarded: BTreeSet<CreationId>,
}

impl CreationRegistry {
    /// Returns an identity for a new staged creation.
    pub(in crate::edit) fn issue(&mut self) -> CreationId {
        let creation = CreationId(self.next);
        self.next += 1;
        creation
    }

    /// Records as discarded the creations that a deletion removes from the staged set.
    pub(in crate::edit) fn discard(&mut self, creations: impl IntoIterator<Item = CreationId>) {
        self.discarded.extend(creations);
    }

    /// Records every creation in the staged set as discarded.
    pub(in crate::edit) fn discard_staged(&mut self) {
        self.discarded
            .extend((self.first_staged..self.next).map(CreationId));
        self.first_staged = self.next;
    }

    /// Marks as committed each creation in the staged set that is not discarded.
    pub(in crate::edit) fn mark_staged_committed(&mut self) {
        self.first_staged = self.next;
    }

    /// Returns whether `creation` is staged, committed, or discarded.
    pub(in crate::edit) fn state(&self, creation: CreationId) -> CreationState {
        if self.discarded.contains(&creation) {
            CreationState::Discarded
        } else if creation.0 >= self.first_staged {
            CreationState::Staged
        } else {
            CreationState::Committed
        }
    }
}

/// The state of a creation that a session staged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CreationState {
    /// A commit published the creation, or was interrupted while publishing it.
    Committed,
    Discarded,
    Staged,
}

/// The identity of a staged creation, stored by the handles onto it.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct CreationId(u64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_stores_only_discarded_creations() {
        let mut registry = CreationRegistry::default();
        let committed = registry.issue();
        registry.mark_staged_committed();
        assert!(registry.discarded.is_empty());

        let deleted = registry.issue();
        registry.discard([deleted]);
        let staged = registry.issue();
        assert_eq!(registry.state(staged), CreationState::Staged);
        registry.discard_staged();
        registry.discard_staged();

        assert_eq!(registry.discarded, BTreeSet::from([deleted, staged]));
        assert_eq!(registry.state(committed), CreationState::Committed);
        assert_eq!(registry.state(deleted), CreationState::Discarded);
        assert_eq!(registry.state(staged), CreationState::Discarded);
    }
}
