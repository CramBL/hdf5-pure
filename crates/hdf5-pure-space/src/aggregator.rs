//! Session allocation policy for separate metadata and raw aggregates.

use core::fmt;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::RelativeAddress;

use super::allocation::AllocationClass;
use super::extent::Extent;
use super::reservation::ReservationRequest;
use super::sector::SectorPhase;

/// Tracks unused space in separate metadata and raw aggregates.
///
/// For small requests, the reservation size is [`AGGREGATE_BLOCK_SIZE`] bytes. For large
/// requests, allocation extends a trailing aggregate or uses the end of allocation (EOA).
/// `H5MF__aggr_alloc` in `H5MFaggr.c`, HDF5 2.2.0, uses these allocation rules.
///
/// The caller supplies the current EOA as a [`RelativeAddress`] and resolves relative positions
/// before performing storage operations. Copying this value saves the aggregate state
/// for rollback. Storage changes require separate rollback by the caller.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ClassicAggregators {
    metadata: Option<Aggregate>,
    raw: Option<Aggregate>,
}

impl ClassicAggregators {
    /// Creates empty metadata and raw aggregates.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves space from the selected aggregate or at EOA.
    ///
    /// The caller passes an `eoa` at or beyond the end of every reserved aggregate.
    /// Any unused interior extent returned by [`AggregationAllocation::released`] has the
    /// requested `class` and is no longer reserved by this allocator.
    ///
    /// # Errors
    ///
    /// Returns [`AggregationError::EndOfAllocationTooSmall`] if `eoa` precedes a reserved
    /// aggregate's end, or [`AggregationError::OffsetOverflow`] if a derived extent exceeds
    /// [`u64::MAX`]. The aggregate state is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{AllocationClass, ClassicAggregators, Extent};
    ///
    /// let mut aggregates = ClassicAggregators::new();
    /// let snapshot = aggregates;
    /// let allocation = aggregates.allocate(
    ///     RelativeAddress::new(8_192), NonZeroByteLength::new(64).unwrap(), AllocationClass::Raw,
    /// )?;
    /// assert_eq!(
    ///     allocation.extent(),
    ///     Extent::new(RelativeAddress::new(8_192), ByteLength::new(64)).unwrap(),
    /// );
    /// assert_eq!(allocation.end_of_allocation(), RelativeAddress::new(10_240));
    /// aggregates = snapshot;
    /// assert_eq!(aggregates.unused(AllocationClass::Raw), None);
    /// # Ok::<(), hdf5_pure_space::__private::AggregationError>(())
    /// ```
    pub fn allocate(
        &mut self,
        eoa: RelativeAddress,
        size: NonZeroByteLength,
        class: AllocationClass,
    ) -> Result<AggregationAllocation, AggregationError> {
        self.allocate_request(eoa, ReservationRequest::new(size, class))
    }

    /// Reserves space for `request` from the selected aggregate or at EOA.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`allocate`](Self::allocate).
    pub fn allocate_request(
        &mut self,
        eoa: RelativeAddress,
        request: ReservationRequest,
    ) -> Result<AggregationAllocation, AggregationError> {
        let minimum = self.minimum_eoa();
        if eoa < minimum {
            return Err(AggregationError::EndOfAllocationTooSmall { eoa, minimum });
        }
        let mut next = *self;
        let allocation = next.reserve(eoa, request)?;
        *self = next;
        Ok(allocation)
    }

    /// Releases an unused aggregate tail that ends at EOA.
    ///
    /// Returns the EOA after the release. The caller performs any truncation.
    /// Interior unused extents stay reserved.
    ///
    /// # Errors
    ///
    /// Returns [`AggregationError::EndOfAllocationTooSmall`] if `eoa` precedes a reserved
    /// aggregate's end. The aggregate state is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::NonZeroByteLength;
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{AllocationClass, ClassicAggregators};
    ///
    /// let mut aggregates = ClassicAggregators::new();
    /// let allocation = aggregates.allocate(
    ///     RelativeAddress::new(8_192), NonZeroByteLength::new(64).unwrap(), AllocationClass::Raw,
    /// )?;
    /// let eoa = aggregates.release_tail(allocation.end_of_allocation())?;
    /// assert_eq!(eoa, RelativeAddress::new(8_256));
    /// assert_eq!(aggregates.unused(AllocationClass::Raw), None);
    /// # Ok::<(), hdf5_pure_space::__private::AggregationError>(())
    /// ```
    pub fn release_tail(
        &mut self,
        eoa: RelativeAddress,
    ) -> Result<RelativeAddress, AggregationError> {
        let minimum = self.minimum_eoa();
        if eoa < minimum {
            return Err(AggregationError::EndOfAllocationTooSmall { eoa, minimum });
        }
        let mut eoa = eoa;
        let Self { metadata, raw } = self;
        for window in [metadata, raw] {
            if let Some(unused) = window.and_then(Aggregate::unused)
                && unused.end() == eoa
            {
                eoa = unused.start();
                *window = None;
            }
        }
        Ok(eoa)
    }

    /// Releases unused extents and clears both aggregates.
    ///
    /// Unused tails at EOA reduce the returned EOA. Interior unused extents are returned
    /// separately by allocation class. The caller performs any truncation or free-space
    /// admission.
    ///
    /// # Errors
    ///
    /// Returns [`AggregationError::EndOfAllocationTooSmall`] if `eoa` precedes a reserved
    /// aggregate's end. The aggregate state is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{AllocationClass, ClassicAggregators, Extent};
    ///
    /// let mut aggregates = ClassicAggregators::new();
    /// let metadata = aggregates.allocate(
    ///     RelativeAddress::new(8_192),
    ///     NonZeroByteLength::new(64).unwrap(),
    ///     AllocationClass::Metadata,
    /// )?;
    /// let raw = aggregates.allocate(
    ///     metadata.end_of_allocation(), NonZeroByteLength::new(64).unwrap(), AllocationClass::Raw,
    /// )?;
    /// let released = aggregates.reset(raw.end_of_allocation())?;
    /// assert_eq!(released.end_of_allocation(), RelativeAddress::new(10_304));
    /// assert_eq!(
    ///     released.released(AllocationClass::Metadata),
    ///     Extent::new(RelativeAddress::new(8_256), ByteLength::new(1_984)),
    /// );
    /// assert_eq!(released.released(AllocationClass::Raw), None);
    /// assert_eq!(aggregates, ClassicAggregators::new());
    /// # Ok::<(), hdf5_pure_space::__private::AggregationError>(())
    /// ```
    pub fn reset(&mut self, eoa: RelativeAddress) -> Result<AggregationRelease, AggregationError> {
        let mut next = *self;
        let eoa = next.release_tail(eoa)?;
        let released = AggregationRelease {
            metadata: next.unused(AllocationClass::Metadata),
            raw: next.unused(AllocationClass::Raw),
            eoa,
        };
        *self = Self::new();
        Ok(released)
    }

    /// Clears aggregate windows extending past `cut` and retains interior windows.
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private method behind #[doc(hidden)] __private"
    )]
    pub fn truncate_tail(
        &mut self,
        eoa: RelativeAddress,
        cut: RelativeAddress,
    ) -> Result<(), AggregationError> {
        let minimum = self.minimum_eoa();
        if eoa < minimum {
            return Err(AggregationError::EndOfAllocationTooSmall { eoa, minimum });
        }
        let Self { metadata, raw } = self;
        for window in [*metadata, *raw].into_iter().flatten() {
            if let Some(unused) = window.unused()
                && unused.start() < cut
                && unused.end() > cut
            {
                return Err(AggregationError::EndOfAllocationTooSmall {
                    eoa: cut,
                    minimum: unused.end(),
                });
            }
        }
        for window in [metadata, raw] {
            if window.is_some_and(|window| window.range.end() > cut) {
                *window = None;
            }
        }
        Ok(())
    }

    /// Forgets consumed aggregate windows that extend beyond `eoa`.
    ///
    /// Retains every window with unused space. The caller establishes that allocations beyond
    /// `eoa` have been released before passing a shorter end of allocation.
    ///
    /// # Errors
    ///
    /// Returns [`AggregationError::EndOfAllocationTooSmall`] if unused aggregate space extends
    /// beyond `eoa`. The aggregate state is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::__private::{ByteLength, NonZeroByteLength};
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_space::__private::{
    ///     AggregationError, AllocationClass, ClassicAggregators, Extent,
    /// };
    ///
    /// let mut aggregates = ClassicAggregators::new();
    /// let reservation = aggregates.allocate(
    ///     RelativeAddress::new(8_192),
    ///     NonZeroByteLength::new(64).unwrap(),
    ///     AllocationClass::Metadata,
    /// )?;
    /// let before = aggregates;
    /// assert_eq!(
    ///     aggregates.reconcile_eoa(RelativeAddress::new(8_256)),
    ///     Err(AggregationError::EndOfAllocationTooSmall {
    ///         eoa: RelativeAddress::new(8_256),
    ///         minimum: RelativeAddress::new(10_240),
    ///     }),
    /// );
    /// assert_eq!(aggregates, before);
    /// aggregates.allocate(
    ///     reservation.end_of_allocation(),
    ///     NonZeroByteLength::new(1_984).unwrap(),
    ///     AllocationClass::Metadata,
    /// )?;
    /// aggregates.reconcile_eoa(RelativeAddress::new(8_256))?;
    /// let raw = aggregates.allocate(
    ///     RelativeAddress::new(8_256), NonZeroByteLength::new(64).unwrap(), AllocationClass::Raw,
    /// )?;
    /// assert_eq!(
    ///     raw.extent(),
    ///     Extent::new(RelativeAddress::new(8_256), ByteLength::new(64)).unwrap(),
    /// );
    /// # Ok::<(), AggregationError>(())
    /// ```
    pub fn reconcile_eoa(&mut self, eoa: RelativeAddress) -> Result<(), AggregationError> {
        let Self { metadata, raw } = self;
        let minimum = [*metadata, *raw]
            .into_iter()
            .flatten()
            .filter(|window| window.unused().is_some())
            .map(|window| window.range.end())
            .max()
            .unwrap_or(RelativeAddress::ZERO);
        if eoa < minimum {
            return Err(AggregationError::EndOfAllocationTooSmall { eoa, minimum });
        }
        for window in [metadata, raw] {
            if window.is_some_and(|window| window.range.end() > eoa) {
                *window = None;
            }
        }
        Ok(())
    }

    /// Returns the selected aggregate's unused extent, if any.
    pub fn unused(&self, class: AllocationClass) -> Option<Extent> {
        let Self { metadata, raw } = self;
        match class {
            AllocationClass::Metadata => metadata,
            AllocationClass::Raw => raw,
        }
        .and_then(Aggregate::unused)
    }

    // H5MF__aggr_alloc in H5MFaggr.c, HDF5 2.2.0, extends a trailing aggregate
    // by one block for a small request and by the request size for a large request.
    fn reserve(
        &mut self,
        mut eoa: RelativeAddress,
        request: ReservationRequest,
    ) -> Result<AggregationAllocation, AggregationError> {
        let Self { metadata, raw } = self;
        let (own, other) = match request.class() {
            AllocationClass::Metadata => (metadata, raw),
            AllocationClass::Raw => (raw, metadata),
        };
        let size = request.size().get();
        let sector_phase = request.sector_phase();
        if let Some(window) = own {
            if window.fits_aligned(size, sector_phase) {
                let (extent, alignment_gap) = window.take_aligned(size, sector_phase)?;
                return Ok(AggregationAllocation {
                    extent,
                    eoa,
                    released: None,
                    alignment_gap,
                });
            }
            if window.range.end() == eoa {
                let growth = if size >= AGGREGATE_BLOCK_SIZE {
                    size
                } else {
                    AGGREGATE_BLOCK_SIZE
                };
                let extension = Extent::new(eoa, ByteLength::new(growth)).ok_or(
                    AggregationError::OffsetOverflow {
                        offset: eoa.get(),
                        length: growth,
                    },
                )?;
                window.range = window.range.enclosing(extension);
                let (extent, alignment_gap) = window.take_aligned(size, sector_phase)?;
                return Ok(AggregationAllocation {
                    extent,
                    eoa: extension.end(),
                    released: None,
                    alignment_gap,
                });
            }
        }
        // H5MF__aggr_alloc in H5MFaggr.c, HDF5 2.2.0, releases the other
        // aggregate's EOF tail after it has supplied at least one full block.
        if let Some(window) = other
            && window.range.end() == eoa
            && window
                .cursor
                .checked_distance_from(window.range.start())
                .is_some_and(|length| length >= AGGREGATE_BLOCK_SIZE)
            && let Some(unused) = window.unused()
        {
            eoa = unused.start();
            *other = None;
        }
        if size >= AGGREGATE_BLOCK_SIZE {
            let extent = Extent::new(eoa, ByteLength::new(size)).ok_or(
                AggregationError::OffsetOverflow {
                    offset: eoa.get(),
                    length: size,
                },
            )?;
            return Ok(AggregationAllocation {
                extent,
                eoa: extent.end(),
                released: None,
                alignment_gap: None,
            });
        }
        let range = Extent::new(eoa, ByteLength::new(AGGREGATE_BLOCK_SIZE)).ok_or(
            AggregationError::OffsetOverflow {
                offset: eoa.get(),
                length: AGGREGATE_BLOCK_SIZE,
            },
        )?;
        let released = own.and_then(Aggregate::unused);
        let mut window = Aggregate { range, cursor: eoa };
        let (extent, alignment_gap) = window.take_aligned(size, sector_phase)?;
        *own = Some(window);
        Ok(AggregationAllocation {
            extent,
            eoa: range.end(),
            released,
            alignment_gap,
        })
    }

    fn minimum_eoa(&self) -> RelativeAddress {
        let Self { metadata, raw } = self;
        metadata
            .iter()
            .chain(raw)
            .map(|window| window.range.end())
            .max()
            .unwrap_or(RelativeAddress::ZERO)
    }
}

/// Describes a reserved allocation and any unused extents released during placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AggregationAllocation {
    extent: Extent,
    eoa: RelativeAddress,
    released: Option<Extent>,
    alignment_gap: Option<Extent>,
}

impl AggregationAllocation {
    /// Returns the extent reserved for the request.
    pub fn extent(&self) -> Extent {
        self.extent
    }

    /// Returns the EOA required after the allocation.
    pub fn end_of_allocation(&self) -> RelativeAddress {
        self.eoa
    }

    /// Returns unused space from a replaced aggregate.
    ///
    /// This extent excludes the allocation and the unused space reserved by either aggregate.
    pub fn released(&self) -> Option<Extent> {
        self.released
    }

    /// Returns the alignment gap skipped before the allocation, if any.
    pub fn alignment_gap(&self) -> Option<Extent> {
        self.alignment_gap
    }

    /// Returns unused space from a replaced aggregate followed by any alignment gap.
    pub fn released_extents(&self) -> impl Iterator<Item = Extent> {
        self.released.into_iter().chain(self.alignment_gap)
    }
}

/// Describes the unused extents released when clearing the aggregates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AggregationRelease {
    metadata: Option<Extent>,
    raw: Option<Extent>,
    eoa: RelativeAddress,
}

impl AggregationRelease {
    /// Returns the selected class's released interior extent, if any.
    ///
    /// Space removed from EOA is excluded.
    pub fn released(&self, class: AllocationClass) -> Option<Extent> {
        match class {
            AllocationClass::Metadata => self.metadata,
            AllocationClass::Raw => self.raw,
        }
    }

    /// Returns the EOA after releasing unused aggregate tails.
    pub fn end_of_allocation(&self) -> RelativeAddress {
        self.eoa
    }
}

/// Reports an invalid EOA or an overflowing aggregate extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregationError {
    /// The supplied EOA excludes aggregate storage required by the operation.
    EndOfAllocationTooSmall {
        /// The EOA supplied by the caller.
        eoa: RelativeAddress,
        /// The minimum permitted EOA for the operation.
        minimum: RelativeAddress,
    },
    /// The extent's end exceeds [`u64::MAX`].
    OffsetOverflow { offset: u64, length: u64 },
}

impl core::error::Error for AggregationError {}

impl fmt::Display for AggregationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EndOfAllocationTooSmall { eoa, minimum } => write!(
                f,
                "end of allocation {} is below aggregate end {}",
                eoa.get(),
                minimum.get()
            ),
            Self::OffsetOverflow { offset, length } => write!(
                f,
                "aggregate range at {offset} with length {length} exceeds u64"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Aggregate {
    range: Extent,
    cursor: RelativeAddress,
}

impl Aggregate {
    fn fits_aligned(self, size: u64, sector_phase: Option<SectorPhase>) -> bool {
        let Ok(start) = align_start(self.cursor, size, sector_phase) else {
            return false;
        };
        start
            .checked_add(size)
            .is_ok_and(|end| end <= self.range.end())
    }

    fn take_aligned(
        &mut self,
        size: u64,
        sector_phase: Option<SectorPhase>,
    ) -> Result<(Extent, Option<Extent>), AggregationError> {
        let Self { range, cursor } = self;
        let start = align_start(*cursor, size, sector_phase)?;
        let extent =
            Extent::new(start, ByteLength::new(size)).ok_or(AggregationError::OffsetOverflow {
                offset: start.get(),
                length: size,
            })?;
        debug_assert!(
            extent.end() <= range.end(),
            "allocation exceeds its aggregate"
        );
        let gap = Extent::between(*cursor, start);
        *cursor = extent.end();
        Ok((extent, gap))
    }

    fn unused(self) -> Option<Extent> {
        let Self { range, cursor } = self;
        Extent::between(cursor, range.end())
    }
}

fn align_start(
    cursor: RelativeAddress,
    size: u64,
    sector_phase: Option<SectorPhase>,
) -> Result<RelativeAddress, AggregationError> {
    let Some(phase) = sector_phase else {
        return Ok(cursor);
    };
    let remaining = phase.remaining_at(cursor);
    if size <= remaining {
        Ok(cursor)
    } else {
        cursor
            .checked_add(remaining)
            .map_err(|_overflow| AggregationError::OffsetOverflow {
                offset: cursor.get(),
                length: remaining,
            })
    }
}

/// Sets the default aggregate reservation to 2,048 bytes.
///
/// `H5F_META_BLOCK_SIZE_DEF` and `H5F_SDATA_BLOCK_SIZE_DEF` in `H5Fprivate.h`, HDF5 2.2.0,
/// define this default for metadata and raw data.
pub const AGGREGATE_BLOCK_SIZE: u64 = 2048;

#[cfg(test)]
mod tests {

    use alloc::vec::Vec;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::__private::NonZeroByteLength;
    use hdf5_pure_core::{BaseAddress, RelativeAddress};
    use rstest::rstest;

    use super::AGGREGATE_BLOCK_SIZE;
    use super::AggregationError;
    use super::AllocationClass;
    use super::ClassicAggregators;
    use super::Extent;
    use super::ReservationRequest;

    #[rstest]
    #[case::spent(2048, 8_256, true)]
    #[case::retained(64, 10_240, true)]
    #[case::spare_beyond_eoa(64, 8_256, false)]
    fn reconciliation_preserves_spare(#[case] size: u64, #[case] eoa: u64, #[case] accepted: bool) {
        let mut aggregates = ClassicAggregators::new();
        aggregates
            .allocate(
                RelativeAddress::new(8_192),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        if size == 2048 {
            aggregates
                .allocate(
                    RelativeAddress::new(10_240),
                    NonZeroByteLength::new(1984).unwrap(),
                    AllocationClass::Metadata,
                )
                .unwrap();
        }
        let before = aggregates;
        if accepted {
            aggregates.reconcile_eoa(RelativeAddress::new(eoa)).unwrap();
            assert_eq!(
                aggregates.unused(AllocationClass::Metadata),
                before.unused(AllocationClass::Metadata)
            );
            aggregates
                .allocate(
                    RelativeAddress::new(eoa),
                    NonZeroByteLength::new(1).unwrap(),
                    AllocationClass::Raw,
                )
                .unwrap();
        } else {
            assert_eq!(
                aggregates
                    .reconcile_eoa(RelativeAddress::new(eoa))
                    .unwrap_err(),
                AggregationError::EndOfAllocationTooSmall {
                    eoa: RelativeAddress::new(eoa),
                    minimum: RelativeAddress::new(10_240)
                }
            );
            assert_eq!(aggregates, before);
        }
    }

    #[rstest]
    #[case::one_byte(1, 2048)]
    #[case::below_block_size(2047, 2048)]
    #[case::block_size(2048, 2048)]
    #[case::above_block_size(2049, 2049)]
    fn initial_reservation_uses_request_size_with_block_minimum(
        #[case] size: u64,
        #[case] reserved: u64,
        #[values(100, 4_294_967_296)] start: u64,
        #[values(AllocationClass::Metadata, AllocationClass::Raw)] class: AllocationClass,
    ) {
        let mut aggregates = ClassicAggregators::new();
        let allocation = aggregates
            .allocate(
                RelativeAddress::new(start),
                NonZeroByteLength::new(size).unwrap(),
                class,
            )
            .unwrap();
        assert_eq!(
            allocation.extent(),
            Extent::new(RelativeAddress::new(start), ByteLength::new(size)).unwrap()
        );
        assert_eq!(
            allocation.end_of_allocation(),
            RelativeAddress::new(start + reserved)
        );
        assert_eq!(allocation.released(), None);
        assert_eq!(
            aggregates.unused(class),
            Extent::new(
                RelativeAddress::new(start + size),
                ByteLength::new(reserved - size)
            )
        );
    }

    #[test]
    fn exhausted_window_refills_at_eoa() {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let second = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(1984).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(
            second.extent(),
            Extent::new(RelativeAddress::new(164), ByteLength::new(1984)).unwrap()
        );
        assert_eq!(aggregates.unused(AllocationClass::Raw), None);
        let third = aggregates
            .allocate(
                second.end_of_allocation(),
                NonZeroByteLength::new(1).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(
            third.extent(),
            Extent::new(RelativeAddress::new(2148), ByteLength::new(1)).unwrap()
        );
        assert_eq!(third.end_of_allocation(), RelativeAddress::new(4196));
        assert_eq!(
            aggregates.unused(AllocationClass::Raw),
            Extent::new(RelativeAddress::new(2149), ByteLength::new(2047))
        );
    }

    #[test]
    fn windows_suballocate_independently() {
        let mut aggregates = ClassicAggregators::new();
        let metadata = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let raw = aggregates
            .allocate(
                metadata.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let second = aggregates
            .allocate(
                raw.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        assert_eq!(
            raw.extent(),
            Extent::new(RelativeAddress::new(2148), ByteLength::new(64)).unwrap()
        );
        assert_eq!(
            second.extent(),
            Extent::new(RelativeAddress::new(164), ByteLength::new(64)).unwrap()
        );
        assert_eq!(second.end_of_allocation(), RelativeAddress::new(4196));
        assert_eq!(
            aggregates.unused(AllocationClass::Metadata),
            Extent::new(RelativeAddress::new(228), ByteLength::new(1920))
        );
        assert_eq!(
            aggregates.unused(AllocationClass::Raw),
            Extent::new(RelativeAddress::new(2212), ByteLength::new(1984))
        );
    }

    #[rstest]
    #[case::trailing(2148, 164, 6148)]
    #[case::interior(3000, 3000, 7000)]
    fn large_request_preserves_spare(#[case] eoa: u64, #[case] start: u64, #[case] end: u64) {
        let mut aggregates = ClassicAggregators::new();
        aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let allocation = aggregates
            .allocate(
                RelativeAddress::new(eoa),
                NonZeroByteLength::new(4000).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(
            allocation.extent(),
            Extent::new(RelativeAddress::new(start), ByteLength::new(4000)).unwrap()
        );
        assert_eq!(allocation.end_of_allocation(), RelativeAddress::new(end));
        assert_eq!(allocation.released(), None);
        assert_eq!(
            aggregates.unused(AllocationClass::Raw),
            Extent::new(
                if eoa == 2148 {
                    RelativeAddress::new(4164)
                } else {
                    RelativeAddress::new(164)
                },
                ByteLength::new(1984)
            )
        );
    }

    #[rstest]
    #[case::below_one_block(
        2047,
        2148,
        4196,
        Extent::new(RelativeAddress::new(2147), ByteLength::new(1))
    )]
    #[case::exactly_one_block(2048, 2148, 4196, None)]
    #[case::above_one_block(2049, 2149, 4197, None)]
    fn other_aggregate_tail_reuse_requires_one_consumed_block(
        #[case] used: u64,
        #[case] start: u64,
        #[case] end: u64,
        #[case] remaining: Option<Extent>,
    ) {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(2047).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let eoa = if used == 2047 {
            first.end_of_allocation()
        } else {
            aggregates
                .allocate(
                    first.end_of_allocation(),
                    NonZeroByteLength::new(used - 2047).unwrap(),
                    AllocationClass::Metadata,
                )
                .unwrap()
                .end_of_allocation()
        };
        let raw = aggregates
            .allocate(
                eoa,
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        assert_eq!(
            raw.extent(),
            Extent::new(RelativeAddress::new(start), ByteLength::new(64)).unwrap()
        );
        assert_eq!(raw.end_of_allocation(), RelativeAddress::new(end));
        assert_eq!(aggregates.unused(AllocationClass::Metadata), remaining);
    }

    #[test]
    fn refill_returns_only_abandoned_spare() {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(2000).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let raw = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let second = aggregates
            .allocate(
                raw.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        assert_eq!(
            second.extent(),
            Extent::new(RelativeAddress::new(4196), ByteLength::new(64)).unwrap()
        );
        assert_eq!(
            second.released(),
            Extent::new(RelativeAddress::new(2100), ByteLength::new(48))
        );
        assert_eq!(second.end_of_allocation(), RelativeAddress::new(6244));
    }

    #[rstest]
    #[case::trailing(4196, 2212, None)]
    #[case::interior(
        5000,
        5000,
        Extent::new(RelativeAddress::new(2212), ByteLength::new(1984))
    )]
    fn reset_releases_interior_spare_and_trims_only_eof(
        #[case] eoa: u64,
        #[case] end: u64,
        #[case] raw: Option<Extent>,
    ) {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let release = aggregates.reset(RelativeAddress::new(eoa)).unwrap();
        assert_eq!(release.end_of_allocation(), RelativeAddress::new(end));
        assert_eq!(
            release.released(AllocationClass::Metadata),
            Extent::new(RelativeAddress::new(164), ByteLength::new(1984))
        );
        assert_eq!(release.released(AllocationClass::Raw), raw);
        assert_eq!(aggregates, ClassicAggregators::new());
    }

    #[rstest]
    #[case::metadata(AllocationClass::Metadata)]
    #[case::raw(AllocationClass::Raw)]
    fn tail_release_preserves_consumed_prefix(#[case] class: AllocationClass) {
        let mut aggregates = ClassicAggregators::new();
        aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                class,
            )
            .unwrap();
        assert_eq!(
            aggregates.release_tail(RelativeAddress::new(2148)).unwrap(),
            RelativeAddress::new(164)
        );
        assert_eq!(aggregates, ClassicAggregators::new());
        assert_eq!(
            aggregates.release_tail(RelativeAddress::new(164)).unwrap(),
            RelativeAddress::new(164)
        );
    }

    #[rstest]
    #[case::small(1, 2048)]
    #[case::large(4000, 4000)]
    fn overflow_preserves_state(#[case] size: u64, #[case] growth: u64) {
        let mut aggregates = ClassicAggregators::new();
        let error = aggregates
            .allocate(
                RelativeAddress::new(u64::MAX - 100),
                NonZeroByteLength::new(size).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap_err();
        assert_eq!(
            error,
            AggregationError::OffsetOverflow {
                offset: u64::MAX - 100,
                length: growth
            }
        );
        assert_eq!(aggregates, ClassicAggregators::new());
        let first = aggregates
            .allocate(
                RelativeAddress::new(u64::MAX - 2048),
                NonZeroByteLength::new(2047).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let snapshot = aggregates;
        let error = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(size.max(2)).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap_err();
        assert_eq!(
            error,
            AggregationError::OffsetOverflow {
                offset: u64::MAX,
                length: growth
            }
        );
        assert_eq!(aggregates, snapshot);
    }

    #[test]
    fn failed_plan_restores_other_window_tail() {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(u64::MAX - 4096),
                NonZeroByteLength::new(2047).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let second = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(2).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let snapshot = aggregates;
        let error = aggregates
            .allocate(
                second.end_of_allocation(),
                NonZeroByteLength::new(4000).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap_err();
        assert_eq!(
            error,
            AggregationError::OffsetOverflow {
                offset: u64::MAX - 2047,
                length: 4000
            }
        );
        assert_eq!(aggregates, snapshot);
    }

    #[test]
    fn invalid_eoa_preserves_state() {
        let mut aggregates = ClassicAggregators::new();
        aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let snapshot = aggregates;
        let error = AggregationError::EndOfAllocationTooSmall {
            eoa: RelativeAddress::new(2147),
            minimum: RelativeAddress::new(2148),
        };
        assert_eq!(
            aggregates
                .allocate(
                    RelativeAddress::new(2147),
                    NonZeroByteLength::new(1).unwrap(),
                    AllocationClass::Raw
                )
                .unwrap_err(),
            error
        );
        assert_eq!(aggregates, snapshot);
        assert_eq!(
            aggregates
                .release_tail(RelativeAddress::new(2147))
                .unwrap_err(),
            error
        );
        assert_eq!(aggregates, snapshot);
        assert_eq!(
            aggregates.reset(RelativeAddress::new(2147)).unwrap_err(),
            error
        );
        assert_eq!(aggregates, snapshot);
    }

    #[test]
    fn snapshot_restores_allocation_sequence() {
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let snapshot = aggregates;
        let allocation = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(4000).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let after = aggregates;
        aggregates = snapshot;
        assert_eq!(
            aggregates
                .allocate(
                    first.end_of_allocation(),
                    NonZeroByteLength::new(4000).unwrap(),
                    AllocationClass::Raw
                )
                .unwrap(),
            allocation
        );
        assert_eq!(aggregates, after);
    }

    #[test]
    fn mixed_allocations_and_spares_are_disjoint() {
        let mut aggregates = ClassicAggregators::new();
        let mut eoa = RelativeAddress::new(4_294_967_296);
        let mut live = Vec::<Extent>::new();
        for index in 0..1000 {
            let class = if index % 3 == 0 {
                AllocationClass::Metadata
            } else {
                AllocationClass::Raw
            };
            let size = [1, 64, 2000, 2047, 2048, 4000][index % 6];
            let allocation = aggregates
                .allocate(eoa, NonZeroByteLength::new(size).unwrap(), class)
                .unwrap();
            assert!(allocation.end_of_allocation() >= eoa);
            assert!(
                live.iter()
                    .all(|extent| extent.intersection(allocation.extent()).is_none())
            );
            if let Some(released) = allocation.released() {
                assert!(
                    live.iter()
                        .all(|extent| extent.intersection(released).is_none())
                );
                assert_eq!(released.intersection(allocation.extent()), None);
                assert_eq!(
                    aggregates
                        .unused(AllocationClass::Metadata)
                        .and_then(|extent| extent.intersection(released)),
                    None
                );
                assert_eq!(
                    aggregates
                        .unused(AllocationClass::Raw)
                        .and_then(|extent| extent.intersection(released)),
                    None
                );
            }
            live.push(allocation.extent());
            let metadata = aggregates.unused(AllocationClass::Metadata);
            let raw = aggregates.unused(AllocationClass::Raw);
            assert_eq!(
                metadata.and_then(|extent| raw.and_then(|raw| extent.intersection(raw))),
                None
            );
            assert!(live.iter().all(|extent| {
                metadata
                    .into_iter()
                    .chain(raw)
                    .all(|spare| extent.intersection(spare).is_none())
            }));
            assert!(
                metadata
                    .into_iter()
                    .chain(raw)
                    .all(|extent| extent.len() < ByteLength::new(AGGREGATE_BLOCK_SIZE))
            );
            eoa = allocation.end_of_allocation();
        }
    }

    #[rstest]
    #[case::zero_base(0)]
    #[case::unaligned_100(100)]
    #[case::userblock_plus_37(512 + 37)]
    fn single_sector_aggregate_allocations_stay_within_one_sector_and_conserve_every_byte(
        #[case] base: u64,
        #[values(AllocationClass::Metadata, AllocationClass::Raw)] class: AllocationClass,
    ) {
        let base_addr = BaseAddress::new(base);
        let initial_eoa = RelativeAddress::new(48);
        let mut aggregates = ClassicAggregators::new();
        let mut eoa = initial_eoa;
        let mut accounted: Vec<Extent> = Vec::new();
        let sizes = [100, 400, 512, 300, 512, 513, 64, 512, 200, 450];
        for size in sizes {
            let request = ReservationRequest::new(NonZeroByteLength::new(size).unwrap(), class)
                .within_physical_sector(base_addr);
            let allocation = aggregates.allocate_request(eoa, request).unwrap();
            if size <= 512 {
                let physical = FileRange::from_relative(
                    base_addr,
                    allocation.extent().start(),
                    allocation.extent().len().get(),
                )
                .unwrap();
                assert!(physical.within_single_physical_sector());
            }
            for released in allocation.released_extents() {
                assert!(
                    accounted
                        .iter()
                        .all(|existing| existing.intersection(released).is_none())
                );
                assert_eq!(released.intersection(allocation.extent()), None);
                accounted.push(released);
            }
            assert!(
                accounted
                    .iter()
                    .all(|existing| existing.intersection(allocation.extent()).is_none())
            );
            accounted.push(allocation.extent());
            eoa = allocation.end_of_allocation();
        }
        let reset = aggregates.reset(eoa).unwrap();
        for c in [AllocationClass::Metadata, AllocationClass::Raw] {
            if let Some(released) = reset.released(c) {
                accounted.push(released);
            }
        }
        let final_eoa = reset.end_of_allocation();
        let total_accounted: u64 = accounted.iter().map(|extent| extent.len().get()).sum();
        assert_eq!(total_accounted, final_eoa.get() - initial_eoa.get());
    }

    #[test]
    fn single_sector_refill_reports_both_abandoned_spare_and_new_alignment_gap() {
        let base = BaseAddress::new(100);
        let mut aggregates = ClassicAggregators::new();
        let first = aggregates
            .allocate(
                RelativeAddress::new(100),
                NonZeroByteLength::new(2000).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let raw = aggregates
            .allocate(
                first.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let eoa = raw.end_of_allocation();
        assert_eq!(eoa, RelativeAddress::new(4196));
        let request = ReservationRequest::new(
            NonZeroByteLength::new(400).unwrap(),
            AllocationClass::Metadata,
        )
        .within_physical_sector(base);
        let second = aggregates.allocate_request(eoa, request).unwrap();
        assert_eq!(
            second.released(),
            Extent::new(RelativeAddress::new(2100), ByteLength::new(48))
        );
        assert_eq!(
            second.alignment_gap(),
            Extent::new(RelativeAddress::new(4196), ByteLength::new(312))
        );
        assert_eq!(
            second.extent(),
            Extent::new(RelativeAddress::new(4508), ByteLength::new(400)).unwrap()
        );
        assert_eq!(
            second.released_extents().collect::<Vec<_>>(),
            [second.released().unwrap(), second.alignment_gap().unwrap()]
        );
        let physical = FileRange::from_relative(base, second.extent().start(), 400).unwrap();
        assert!(physical.within_single_physical_sector());
    }

    #[test]
    fn truncate_tail_clears_truncated_windows_and_retains_interior_windows() {
        let mut aggregates = ClassicAggregators::new();
        let meta = aggregates
            .allocate(
                RelativeAddress::new(1_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let raw = aggregates
            .allocate(
                meta.end_of_allocation(),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let eoa = raw.end_of_allocation();
        let meta_unused = aggregates.unused(AllocationClass::Metadata).unwrap();
        let raw_unused = aggregates.unused(AllocationClass::Raw).unwrap();

        let before = aggregates;
        assert_eq!(
            aggregates.truncate_tail(RelativeAddress::new(eoa.get() - 1), raw_unused.start()),
            Err(AggregationError::EndOfAllocationTooSmall {
                eoa: RelativeAddress::new(eoa.get() - 1),
                minimum: eoa,
            })
        );
        assert_eq!(aggregates, before);

        let mid_raw = RelativeAddress::new(raw_unused.start().get() + 1);
        assert_eq!(
            aggregates.truncate_tail(eoa, mid_raw),
            Err(AggregationError::EndOfAllocationTooSmall {
                eoa: mid_raw,
                minimum: raw_unused.end(),
            })
        );
        assert_eq!(aggregates, before);

        aggregates.truncate_tail(eoa, raw_unused.start()).unwrap();
        assert_eq!(
            aggregates.unused(AllocationClass::Metadata),
            Some(meta_unused)
        );
        assert_eq!(aggregates.unused(AllocationClass::Raw), None);

        let next_meta = aggregates
            .allocate(
                raw_unused.start(),
                NonZeroByteLength::new(32).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        assert_eq!(next_meta.extent().start(), meta_unused.start());
    }

    #[test]
    fn truncate_tail_retains_an_interior_window_ending_at_the_cut() {
        let mut aggregates = ClassicAggregators::new();
        let meta = aggregates
            .allocate(
                RelativeAddress::new(1_000),
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            )
            .unwrap();
        let cut = meta.end_of_allocation();
        let meta_unused = aggregates.unused(AllocationClass::Metadata).unwrap();
        assert_eq!(meta_unused.end(), cut);
        let raw = aggregates
            .allocate(
                cut,
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Raw,
            )
            .unwrap();
        let eoa = raw.end_of_allocation();

        aggregates.truncate_tail(eoa, cut).unwrap();
        assert_eq!(
            aggregates.unused(AllocationClass::Metadata),
            Some(meta_unused)
        );
        assert_eq!(aggregates.unused(AllocationClass::Raw), None);
    }
}
