//! Owned positive count remainders and original allocation checks against allocator claims.

use alloc::collections::BTreeSet;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_format::__private::ObjectReferenceCountField;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::Extent;

use crate::edit::WriteEngine;
use crate::edit::allocation::AllocationSession;
use crate::edit::analysis::ReconstructionSource;
use crate::edit::analysis::counts::HeaderCountAllocation;
use crate::edit::analysis::deletions::TopologyIdentity;
use crate::error::Error;
use crate::error::FormatError;

pub(super) mod inventory;
mod publication;

/// Owned original fields and positive declared remainders from one source phase.
///
/// The caller may drop the borrowed plan and phase while retaining this batch. The original
/// observed count and any independent header allocation fact are preserved for each entry.
/// Source freshness, storage ownership, and permission to write require separate evidence.
pub(in crate::edit) struct SurvivingCounts {
    source: Option<CountSource>,
    updates: Vec<SurvivingCount>,
}

/// An original explicit field paired with its physical object and positive planned remainder.
///
/// Optional allocation geometry describes only the complete chunk containing that field.
pub(in crate::edit) struct SurvivingCount {
    object: ObjectId,
    field: ObjectReferenceCountField,
    count: NonZeroU32,
    allocation: Option<HeaderCountAllocation>,
}

/// Positive count changes with disjoint complete original allocations in physical address order.
///
/// The producer checks the recorded session, root, reconstruction phase, and allocator claims.
/// These checks describe that allocator state. Source freshness, retirement exclusions, and
/// permission to write require separate evidence. An empty batch has no source association.
pub(in crate::edit) struct ProtectedCounts {
    source: Option<CountSource>,
    updates: Vec<ProtectedCount>,
}

impl ProtectedCounts {
    /// Creates an empty batch without a source association or heap allocation.
    fn empty() -> Self {
        Self {
            source: None,
            updates: Vec::new(),
        }
    }

    /// Omits reconstructed objects and checks complete allocations for the remaining fields.
    ///
    /// Sorts by physical allocation address and retains no source association for an empty result.
    ///
    /// # Errors
    ///
    /// Returns [`CountProtectionError::Allocation`] for missing complete geometry or
    /// [`CountProtectionError::Overlap`] for intersecting original allocations.
    fn new(
        source: CountSource,
        updates: Vec<SurvivingCount>,
        replaced: &BTreeSet<ObjectId>,
    ) -> Result<Self, CountProtectionError> {
        let mut updates = updates
            .into_iter()
            .filter(|update| !replaced.contains(&update.object))
            .map(|update| {
                let SurvivingCount {
                    object,
                    field,
                    count,
                    allocation,
                } = update;
                let allocation = allocation.ok_or(CountProtectionError::Allocation)?;
                Ok(ProtectedCount {
                    object,
                    field,
                    count,
                    allocation,
                })
            })
            .collect::<Result<Vec<_>, CountProtectionError>>()?;
        updates.sort_unstable_by_key(|update| {
            (
                update.allocation.range().start(),
                update.object.header_address(),
            )
        });
        for pair in updates.windows(2) {
            if pair[0]
                .allocation
                .range()
                .overlaps(pair[1].allocation.range())
            {
                return Err(CountProtectionError::Overlap);
            }
        }
        if updates.is_empty() {
            return Ok(ProtectedCounts {
                source: None,
                updates,
            });
        }
        Ok(Self {
            source: Some(source),
            updates,
        })
    }

    /// Borrows positive count changes in complete-allocation address order.
    pub(in crate::edit) fn updates(&self) -> &[ProtectedCount] {
        &self.updates
    }

    /// Checks exact reusable, retained PAGE, and aggregate-spare ranges in the engine.
    ///
    /// Resolves stored allocator coordinates through the engine's address map.
    ///
    /// # Errors
    ///
    /// Returns [`CountProtectionError::Reusable`], [`CountProtectionError::Retained`], or
    /// [`CountProtectionError::Aggregate`] for an intersecting claim, or
    /// [`CountProtectionError::Source`] for address-conversion errors.
    fn exclude_space(&self, engine: &WriteEngine) -> Result<(), CountProtectionError> {
        if self.updates.is_empty() {
            return Ok(());
        }
        let resolve = |extent: Extent| {
            FileRange::new(
                engine.address_map().to_physical(extent.start())?,
                extent.len().get(),
            )
        };
        self.exclude_reusable(engine.space.reusable_sections().map(resolve))?;
        self.exclude_retained(
            engine
                .space
                .retained_extents()
                .map(|entry| resolve(entry.extent())),
        )?;
        for extent in engine
            .aggregation
            .into_iter()
            .flat_map(|space| space.unused())
        {
            let spare = resolve(extent).map_err(CountProtectionError::Source)?;
            if self.overlapping(spare).is_some() {
                return Err(CountProtectionError::Aggregate);
            }
        }
        Ok(())
    }

    /// Checks unordered retained claims against sorted original allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CountProtectionError::Retained`] for an intersecting claim or
    /// [`CountProtectionError::Source`] for a supplied range error.
    fn exclude_retained(
        &self,
        retained: impl Iterator<Item = Result<FileRange, FormatError>>,
    ) -> Result<(), CountProtectionError> {
        if self.updates.is_empty() {
            return Ok(());
        }
        for entry in retained {
            let retained = entry.map_err(CountProtectionError::Source)?;
            if self.overlapping(retained).is_some() {
                return Err(CountProtectionError::Retained);
            }
        }
        Ok(())
    }

    /// Finds the first complete count allocation intersecting the physical range.
    fn overlapping(&self, range: FileRange) -> Option<&ProtectedCount> {
        let index = self
            .updates
            .partition_point(|update| update.allocation.range().end() <= range.start());
        self.updates
            .get(index)
            .filter(|update| update.allocation.range().overlaps(range))
    }

    /// Checks address-ordered reusable ranges in one forward pass.
    ///
    /// # Errors
    ///
    /// Returns [`CountProtectionError::Reusable`] for an intersecting range or
    /// [`CountProtectionError::Source`] for a supplied range error.
    fn exclude_reusable(
        &self,
        mut free: impl Iterator<Item = Result<FileRange, FormatError>>,
    ) -> Result<(), CountProtectionError> {
        if self.updates.is_empty() {
            return Ok(());
        }
        let mut current = free
            .next()
            .transpose()
            .map_err(CountProtectionError::Source)?;
        for update in &self.updates {
            let allocation = update.allocation.range();
            while let Some(range) = current {
                if range.end() <= allocation.start() {
                    current = free
                        .next()
                        .transpose()
                        .map_err(CountProtectionError::Source)?;
                    continue;
                }
                if range.overlaps(allocation) {
                    return Err(CountProtectionError::Reusable);
                }
                break;
            }
        }
        Ok(())
    }
}

/// An original explicit count field, its positive planned remainder, and complete allocation.
pub(in crate::edit) struct ProtectedCount {
    object: ObjectId,
    field: ObjectReferenceCountField,
    count: NonZeroU32,
    allocation: HeaderCountAllocation,
}

impl ProtectedCount {
    /// Returns the physical identity of the original source object.
    pub(in crate::edit) fn object(&self) -> ObjectId {
        self.object
    }

    /// Returns the original observed count with its physical field and chunk associations.
    pub(in crate::edit) fn field(&self) -> ObjectReferenceCountField {
        self.field
    }

    /// Returns the positive planned declared net count.
    pub(in crate::edit) fn count(&self) -> NonZeroU32 {
        self.count
    }

    /// Returns the complete original header allocation containing the count field.
    pub(in crate::edit) fn allocation(&self) -> HeaderCountAllocation {
        self.allocation
    }
}

/// An incompatible engine while copying count evidence.
#[derive(Debug, Eq, PartialEq)]
pub(in crate::edit) enum CountHandoffError {
    /// A supplied engine different from the plan's borrowed engine.
    Engine,
}

/// The allocation session, phase identity, and physical root of a nonempty batch.
struct CountSource {
    session: AllocationSession,
    identity: Arc<TopologyIdentity>,
    root: ObjectId,
}

impl CountSource {
    /// Indexes reconstruction identities from the count batch's source phase.
    ///
    /// # Errors
    ///
    /// Returns [`CountProtectionError::Session`] or [`CountProtectionError::Root`] for a different
    /// session or root, or [`CountProtectionError::Publication`] if publication is unavailable.
    /// Returns [`CountProtectionError::Phase`] for a different reconstruction phase,
    /// [`CountProtectionError::Repeated`] for a duplicate object, or
    /// [`CountProtectionError::Source`] for root-address errors.
    fn reconstructions<'origin>(
        &self,
        engine: &WriteEngine,
        reconstructed: impl IntoIterator<Item = &'origin ReconstructionSource>,
    ) -> Result<BTreeSet<ObjectId>, CountProtectionError> {
        let Self {
            session,
            identity,
            root,
        } = self;
        if !session.same(&engine.context.allocations.session()) {
            return Err(CountProtectionError::Session);
        }
        let actual = ObjectId::resolve(
            engine.address_map(),
            engine.superblock().root_group_address(),
        )
        .map_err(CountProtectionError::Source)?;
        if actual != *root {
            return Err(CountProtectionError::Root);
        }
        engine
            .context
            .allocations
            .available()
            .map_err(CountProtectionError::Publication)?;
        let mut replaced = BTreeSet::new();
        for origin in reconstructed {
            let object = origin.object();
            if !Arc::ptr_eq(identity, &origin.identity) {
                return Err(CountProtectionError::Phase);
            }
            if !replaced.insert(object) {
                return Err(CountProtectionError::Repeated);
            }
        }
        Ok(replaced)
    }
}

/// An inapplicable source association, incomplete allocation, or conflicting allocator claim.
#[derive(Debug)]
pub(in crate::edit) enum CountProtectionError {
    /// Aggregate spare intersecting a complete original allocation.
    Aggregate,
    /// Missing complete allocation geometry for an original count field.
    Allocation,
    /// Intersecting complete allocations associated with distinct source objects.
    Overlap,
    /// A reconstruction identity from a different source phase.
    Phase,
    /// Unavailable allocation publication.
    Publication(Error),
    /// A repeated reconstruction identity.
    Repeated,
    /// An exact retained PAGE claim intersecting a complete original allocation.
    Retained,
    /// A reusable range intersecting a complete original allocation.
    Reusable,
    /// A physical superblock root different from the original topology root.
    Root,
    /// An engine from a different allocation session.
    Session,
    /// An error resolving a root or allocator range into physical coordinates.
    Source(FormatError),
}
