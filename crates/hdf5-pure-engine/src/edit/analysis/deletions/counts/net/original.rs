//! Owned count, storage, and eligible-owner facts from one net count plan.

use super::{CountStorage, NetCountPlan};
use crate::edit::WriteEngine;
use crate::edit::analysis::CountPreflight;
use crate::edit::analysis::CountPreflightError;
use crate::edit::analysis::ProtectedCounts;
use crate::edit::analysis::ReconstructionSource;
use crate::edit::analysis::deletions::counts::ownership::CountHandoffError;
use crate::edit::analysis::deletions::counts::ownership::inventory::CountInventory;
use crate::edit::commit::CountProjectionError;
use crate::edit::commit::CountProjectionProof;

impl NetCountPlan<'_, '_> {
    pub(in crate::edit) fn original_owners(
        &self,
        engine: &WriteEngine,
    ) -> Result<OriginalOwnerFacts, CountHandoffError> {
        let counts = self.owned_counts(engine)?;
        Ok(OriginalOwnerFacts {
            counts,
            storage: self.collect_storage(),
        })
    }
}

pub(in crate::edit) struct OriginalOwnerFacts {
    counts: CountInventory,
    storage: CountStorage,
}

impl OriginalOwnerFacts {
    pub(in crate::edit) fn into_storage(self) -> CountStorage {
        self.storage
    }

    pub(in crate::edit) fn preflight<'origin>(
        self,
        engine: &WriteEngine,
        reconstructed: impl IntoIterator<Item = &'origin ReconstructionSource>,
    ) -> Result<OriginalOwnerPreflight, CountPreflightError> {
        let Self { counts, storage } = self;
        Ok(OriginalOwnerPreflight {
            counts: counts.preflight(engine, reconstructed)?,
            storage,
        })
    }

    pub(in crate::edit) fn storage(&self) -> &CountStorage {
        &self.storage
    }
}

pub(in crate::edit) struct OriginalOwnerPreflight {
    counts: CountPreflight,
    storage: CountStorage,
}

impl OriginalOwnerPreflight {
    pub(in crate::edit) fn counts(&self) -> &CountPreflight {
        &self.counts
    }

    pub(in crate::edit) fn into_parts(
        self,
        proof: CountProjectionProof,
    ) -> Result<(OriginalOwnerFacts, ProtectedCounts), CountProjectionError> {
        let Self { counts, storage } = self;
        let (counts, protected) = counts.into_parts(proof)?;
        Ok((OriginalOwnerFacts { counts, storage }, protected))
    }
}
