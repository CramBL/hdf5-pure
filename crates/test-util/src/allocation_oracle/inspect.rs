//! Ownership and coverage checks for allocation publication tests.

use core::error::Error as StdError;
use core::fmt;

use super::observation::{Allocation, AllocationState, Coverage};

/// A diagnostic label for an inspected publication point.
///
/// The caller establishes synchronization and allocation ownership independently.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublicationState {
    /// The observation precedes ownership publication.
    BeforeOwnership,
    /// The observation follows ownership publication.
    OwnershipPublished,
    /// The observation follows reference publication.
    ReferencesPublished,
    /// The publication outcome is unconfirmed.
    Uncertain,
}

/// Identifies the case and interruption point in a failed inspection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Context<'a> {
    /// A caller-supplied case name.
    pub case: &'a str,
    /// The caller's interruption-point index.
    pub interruption: usize,
    /// A diagnostic publication label.
    pub publication: PublicationState,
}

/// Checks unused-hole conservation and exclusion of owned storage from free coverage.
///
/// `hole` is the original controlled free coverage H, `persisted_free` is F, and `reachable`
/// is complete reachable allocation coverage L. Complete linked and orphaned allocations form A.
/// The caller establishes that the file-space policy retains every unused byte of `hole`.
/// Requires H − A ⊆ F and L ∩ F = ∅. Provisional, uncertain, and retired allocations do not count
/// toward A. Also checks active allocation overlap, state-specific references, and complete
/// coverage of linked allocations.
///
/// The caller supplies independently observed facts, including complete reachable coverage and
/// actual stored payload lengths or parsed complete metadata allocations. The caller reads the
/// source, checks its length, and observes synchronization independently. Retired storage has been
/// released by a published generation. The caller classifies session-only retirement
/// awaiting publication as owned storage.
///
/// # Examples
///
/// ```
/// use test_util::allocation_oracle::{
///     self, Allocation, AllocationState, Context, Coverage, Interval, PublicationState,
/// };
///
/// let complete = Interval::new(120, 48)?;
/// let parsed = Interval::new(120, 16)?;
/// let index = Allocation::index(complete, parsed, AllocationState::Linked)?;
/// let hole = Coverage::new([Interval::new(100, 100)?]);
/// let free = Coverage::new([Interval::new(100, 20)?, Interval::new(168, 32)?]);
/// allocation_oracle::inspect(
///     Context {
///         case: "complete index",
///         interruption: 3,
///         publication: PublicationState::ReferencesPublished,
///     },
///     &hole,
///     &free,
///     &Coverage::new([complete]),
///     &[index],
/// )?;
/// assert_eq!(hole.difference(&free).intervals(), &[complete]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`Failure`] with the first observed [`Violation`] and the supplied context.
pub fn inspect<'a>(
    context: Context<'a>,
    hole: &Coverage,
    persisted_free: &Coverage,
    reachable: &Coverage,
    allocations: &[Allocation],
) -> Result<(), Failure<'a>> {
    if hole.is_empty() {
        return Err(Failure {
            context,
            violation: Violation::EmptyControlledHole,
        });
    }
    for (index, allocation) in allocations.iter().enumerate() {
        let complete = Coverage::new([allocation.complete()]);
        if allocation.state() != AllocationState::Retired {
            for other in &allocations[..index] {
                if other.state() != AllocationState::Retired {
                    let conflicting = complete.intersection(&Coverage::new([other.complete()]));
                    if !conflicting.is_empty() {
                        return Err(Failure {
                            context,
                            violation: Violation::OverlappingAllocations {
                                allocations: Box::new([*other, *allocation]),
                                conflicting,
                            },
                        });
                    }
                }
            }
        }
        let linked = complete.intersection(reachable);
        let violation = match allocation.state() {
            AllocationState::Provisional | AllocationState::Uncertain if !linked.is_empty() => {
                Some(Violation::ReferenceBeforeOwnership {
                    allocation: *allocation,
                    conflicting: linked,
                })
            }
            AllocationState::Orphaned if !linked.is_empty() => Some(Violation::ReferencedOrphan {
                allocation: *allocation,
                conflicting: linked,
            }),
            AllocationState::Orphaned => {
                let conflicting = complete.intersection(persisted_free);
                (!conflicting.is_empty()).then_some(Violation::OwnedSpaceAdvertisedFree {
                    allocation: *allocation,
                    conflicting,
                })
            }
            AllocationState::Linked => {
                let missing = complete.difference(reachable);
                (!missing.is_empty()).then_some(Violation::IncompleteReachableAllocation {
                    allocation: *allocation,
                    missing,
                })
            }
            AllocationState::Provisional
            | AllocationState::Retired
            | AllocationState::Uncertain => None,
        };
        if let Some(violation) = violation {
            return Err(Failure { context, violation });
        }
    }
    let conflicting = reachable.intersection(persisted_free);
    if !conflicting.is_empty() {
        return Err(Failure {
            context,
            violation: Violation::LiveSpaceAdvertisedFree { conflicting },
        });
    }
    let withdrawn = Coverage::new(
        allocations
            .iter()
            .filter(|allocation| {
                matches!(
                    allocation.state(),
                    AllocationState::Linked | AllocationState::Orphaned
                )
            })
            .map(|allocation| allocation.complete()),
    );
    let missing = hole.difference(&withdrawn).difference(persisted_free);
    if !missing.is_empty() {
        return Err(Failure {
            context,
            violation: Violation::UnusedSpaceMissing { missing },
        });
    }
    Ok(())
}

/// A failed coverage inspection and its case context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Failure<'a> {
    /// The case, interruption point, and diagnostic publication label.
    pub context: Context<'a>,
    /// The first detected violation and its relevant ranges.
    pub violation: Violation,
}

impl fmt::Display for Failure<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "case {:?}, interruption {}, publication {:?}: {:?}",
            self.context.case, self.context.interruption, self.context.publication, self.violation
        )
    }
}

impl StdError for Failure<'_> {}

/// A violated ownership or coverage condition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Violation {
    /// The controlled hole contains zero bytes.
    EmptyControlledHole,
    /// Reachable coverage omits part of a linked allocation.
    IncompleteReachableAllocation {
        /// The linked allocation requiring complete coverage.
        allocation: Allocation,
        /// Allocated bytes missing from reachable coverage.
        missing: Coverage,
    },
    /// Persisted free coverage overlaps reachable storage.
    LiveSpaceAdvertisedFree {
        /// Bytes present in both coverages.
        conflicting: Coverage,
    },
    /// Two active allocation facts overlap.
    OverlappingAllocations {
        /// The overlapping observations, in input order.
        allocations: Box<[Allocation; 2]>,
        /// Bytes shared by the two complete allocations.
        conflicting: Coverage,
    },
    /// Persisted free coverage overlaps an orphaned owned allocation.
    OwnedSpaceAdvertisedFree {
        /// The orphaned allocation.
        allocation: Allocation,
        /// Owned bytes advertised free.
        conflicting: Coverage,
    },
    /// Reachable storage overlaps a provisional or uncertain allocation.
    ReferenceBeforeOwnership {
        /// The allocation without confirmed ownership.
        allocation: Allocation,
        /// Allocated bytes present in reachable coverage.
        conflicting: Coverage,
    },
    /// Reachable storage overlaps an allocation described as orphaned.
    ReferencedOrphan {
        /// The allocation described as unreferenced.
        allocation: Allocation,
        /// Allocated bytes present in reachable coverage.
        conflicting: Coverage,
    },
    /// Persisted free coverage omits unused controlled-hole bytes.
    UnusedSpaceMissing {
        /// Hole bytes excluded from both A and F.
        missing: Coverage,
    },
}
