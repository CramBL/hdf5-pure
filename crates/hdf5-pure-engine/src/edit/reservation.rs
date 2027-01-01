//! Checked allocation plans and ordered content writes for an editing session.

use alloc::format;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::{FileSpacePageSize, PhysicalAddress};
use hdf5_pure_format::__private::HeaderTailSectorPlan;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::{
    AllocationClass, EofPlacement, PageTransition, PageType, ReservationBatch, ReservationRequest,
    ReusableReservation,
};

use super::aggregation::AggregateSpace;
use super::block::{BlockRequest, EncodingDependency, PlannedBlock};
use super::commit::PublicationState;
use super::{Placement, WriteEngine};
use crate::error::{Error, FormatError};

/// Allocations reserved before emission, with a private end-of-allocation cursor.
///
/// The engine remains borrowed while the plan is used. Complete ranges, PAGE transitions, and
/// aggregate capacity are checked against the session's address width and retained for writes
/// in request order through [`Self::write_next`].
/// Dropping the plan keeps reused allocations unavailable. Publication and rollback remain the
/// caller's responsibility.
pub(super) struct ReservationPlan<'a> {
    engine: &'a mut WriteEngine,
    reservations: Reservations,
    next: usize,
    failed: bool,
    end: PhysicalAddress,
}

impl<'a> ReservationPlan<'a> {
    /// Plans requests under the selected staged or immediate allocation policy.
    ///
    /// # Errors
    ///
    /// Returns the publication or placement error. Reserved ranges remain unavailable.
    fn new(
        engine: &'a mut WriteEngine,
        requests: impl ExactSizeIterator<Item = BlockRequest>,
        mode: ReservationMode,
    ) -> Result<Self, Error> {
        let mut plan = Self::empty(engine);
        plan.reservations.reserve(requests.len());
        plan.build(requests, mode)?;
        Ok(plan)
    }

    /// Plans a preferred reusable allocation or fallback requests before a common suffix.
    ///
    /// # Errors
    ///
    /// Returns the failure described by [`WriteEngine::plan_blocks_with_fallback`].
    fn with_preferred(
        engine: &'a mut WriteEngine,
        preferred: BlockRequest,
        suffix: &[BlockRequest],
        fallback: impl FnOnce() -> Result<Vec<BlockRequest>, FormatError>,
    ) -> Result<(ReservationChoice, Self), Error> {
        let mut plan = Self::empty(engine);
        plan.engine.context.allocations.available()?;
        if plan.engine.publication == PublicationState::Uncertain {
            return Err(Error::AllocationPublicationUncertain);
        }
        if plan.engine.fresh_page_boundary.is_none() {
            let addresses = plan.engine.context.address_map();
            let mut batch = plan.engine.space.reservation_batch(1);
            let reservation = batch.reserve(preferred.reservation());
            batch.finish();
            if let Some(reservation) = reservation {
                plan.reservations.push(Self::reused(
                    addresses,
                    plan.engine.context.widths().offsets,
                    reservation,
                    preferred,
                )?);
                plan.reservations.reserve(suffix.len());
                if !suffix.is_empty() {
                    plan.build(suffix.iter().copied(), ReservationMode::Staged)?;
                }
                return Ok((ReservationChoice::Preferred, plan));
            }
        }
        let mut requests = fallback()?;
        requests.extend_from_slice(suffix);
        plan.reservations.reserve(requests.len());
        plan.build(requests.into_iter(), ReservationMode::Staged)?;
        Ok((ReservationChoice::Fallback, plan))
    }

    /// Starts an empty inline plan at the image's current physical end.
    fn empty(engine: &'a mut WriteEngine) -> Self {
        Self {
            end: PhysicalAddress::new(engine.image.len()),
            engine,
            reservations: Reservations::Scalar(None),
            next: 0,
            failed: false,
        }
    }

    /// Writes the next allocation at its planned physical range.
    ///
    /// The byte length must match the planned encoding length. Allocation capacity beyond that
    /// encoding remains owned. A length mismatch permits retrying the same allocation. A failed
    /// padding or content write prevents further writes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain,
    /// [`FormatError::SerializationError`] if the lengths differ, or [`FormatError::Internal`] if
    /// no allocation remains or a prior write failed. Returns address-conversion, padding, and I/O
    /// errors encountered during placement.
    pub(super) fn write_next(&mut self, bytes: &[u8]) -> Result<PhysicalAddress, Error> {
        self.next_reservation()?.block.region(bytes)?;
        self.write_next_with(|writer| writer.write(bytes))
    }

    /// Writes the next encoding from slices supplied by a producer.
    ///
    /// The producer must write exactly the planned encoding length through
    /// [`ReservedEncoding::write`]. The caller retains complete allocation capacity on success
    /// and failure. After a producer, padding, or content error, further writes through the plan
    /// return an error. Catching a writer error in the producer also prevents completion.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain,
    /// [`FormatError::SerializationError`] if the emitted length differs from the planned length,
    /// or [`FormatError::Internal`] if no allocation remains or a prior write failed. Returns
    /// errors from the producer, padding, or content writes.
    pub(super) fn write_next_with(
        &mut self,
        emit: impl FnOnce(&mut ReservedEncoding<'_>) -> Result<(), Error>,
    ) -> Result<PhysicalAddress, Error> {
        self.next_reservation()?;
        let Self {
            engine,
            reservations,
            next,
            failed,
            end: _,
        } = self;
        let reservation = &reservations.as_slice()[*next];
        let PlannedReservation {
            placement: _,
            block,
            eof,
        } = reservation;
        let result = Self::prepare_transition(engine, eof.as_ref()).and_then(|()| {
            let mut writer = ReservedEncoding {
                cursor: block.encoding().start().get(),
                engine,
                reservation,
                failed: false,
            };
            emit(&mut writer)?;
            writer.finish()
        });
        match result {
            Ok(address) => {
                *next += 1;
                Ok(address)
            }
            Err(error) => {
                *failed = true;
                Err(error)
            }
        }
    }

    /// Completes a plan after every allocation has been written.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a write failed or an allocation remains unwritten.
    /// Returns [`FormatError::TruncatedFile`] if the image excludes planned capacity.
    pub(super) fn finish(self) -> Result<(), Error> {
        let Self {
            engine,
            reservations,
            next,
            failed,
            end,
        } = self;
        if failed || next != reservations.as_slice().len() {
            return Err(
                FormatError::Internal("reservation plan has unwritten allocations".into()).into(),
            );
        }
        if end.get() > engine.image.len() {
            return Err(FormatError::TruncatedFile {
                expected_eof: end.get(),
                actual_len: engine.image.len(),
            }
            .into());
        }
        Ok(())
    }

    /// Returns the successfully planned allocations in request order.
    pub(super) fn reservations(&self) -> &[PlannedReservation] {
        self.reservations.as_slice()
    }

    /// Returns the reservations after the successfully emitted prefix, in request order.
    pub(super) fn pending(&self) -> &[PlannedReservation] {
        &self.reservations.as_slice()[self.next..]
    }

    /// Returns the address map of the borrowed editing session.
    pub(super) fn address_map(&self) -> AddressMap {
        self.engine.context.address_map()
    }

    /// Borrows the next reservation after checking publication and write state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if allocation publication is uncertain,
    /// or [`FormatError::Internal`] if no allocation remains or a prior write failed.
    fn next_reservation(&self) -> Result<&PlannedReservation, Error> {
        self.engine.context.allocations.available()?;
        if self.failed {
            return Err(FormatError::Internal(
                "reservation plan has an earlier failed write".into(),
            )
            .into());
        }
        self.reservations.as_slice().get(self.next).ok_or_else(|| {
            FormatError::Internal("reservation plan has no pending allocation".into()).into()
        })
    }

    fn into_scalar(self) -> Result<Placement, Error> {
        let Self {
            engine,
            reservations,
            ..
        } = self;
        let reservation = reservations
            .as_slice()
            .first()
            .ok_or_else(|| FormatError::Internal("scalar reservation is absent".into()))?;
        let placement = reservation.placement;
        Self::prepare_transition(engine, reservation.eof.as_ref())?;
        Ok(placement)
    }

    fn prepare_transition(
        engine: &mut WriteEngine,
        eof: Option<&EofPlacement>,
    ) -> Result<(), Error> {
        let Some(eof) = eof else {
            return Ok(());
        };
        if let Some(PageTransition::Pad { extent, .. }) = eof.transition() {
            engine.pad_page_extent(extent)?;
        }
        if let Some(gap) = eof.alignment_gap() {
            engine.pad_eof_gap(gap)?;
        }
        engine.space.record_eof_placement(*eof)?;
        if eof.alignment_gap().is_some() && engine.space.is_enabled() && !engine.space.is_paged() {
            engine.fsm_dirty = true;
        }
        Ok(())
    }

    fn build(
        &mut self,
        mut requests: impl ExactSizeIterator<Item = BlockRequest>,
        mode: ReservationMode,
    ) -> Result<(), Error> {
        let Self {
            engine,
            reservations,
            next: _,
            failed: _,
            end,
        } = self;
        engine.context.allocations.available()?;
        if engine.publication == PublicationState::Uncertain {
            return Err(Error::AllocationPublicationUncertain);
        }
        let addresses = engine.context.address_map();
        let mut cursor = addresses.to_stored(*end)?;
        let reuse = engine.fresh_page_boundary.is_none()
            && match mode {
                ReservationMode::Immediate => engine.immediate_reuse_allowed(),
                ReservationMode::Staged => true,
                ReservationMode::StagedNoReuse => false,
            };
        let aggregate = match mode {
            ReservationMode::Immediate => engine.persist.is_none(),
            ReservationMode::Staged | ReservationMode::StagedNoReuse => true,
        };
        let mut aggregation = engine.aggregation.filter(|_| aggregate);
        if let Some(aggregation) = aggregation {
            cursor = cursor.max(aggregation.eoa());
            *end = addresses.to_physical(cursor)?;
        }
        let mut page = AppendCursor {
            offsets: engine.context.widths().offsets,
            addresses,
            cursor,
            page_size: engine.space.page_size(),
            tail_type: engine.space.paged_tail_type().flatten(),
            fresh_boundary: engine.fresh_page_boundary,
        };
        let mut batch = if reuse && aggregation.is_some() {
            engine.space.reservation_batch_with_returns(requests.len())
        } else {
            engine
                .space
                .reservation_batch(if reuse { requests.len() } else { 0 })
        };
        let result = requests.try_for_each(|request| {
            let planned =
                Self::reserve_one(&mut batch, &mut aggregation, &mut page, request, reuse)?;
            *end = addresses.to_physical(page.cursor)?;
            reservations.push(planned);
            Ok(())
        });
        batch.finish();
        if aggregate {
            engine.aggregation = aggregation;
        }
        result
    }

    fn reserve_one(
        batch: &mut ReservationBatch<'_>,
        aggregation: &mut Option<AggregateSpace>,
        page: &mut AppendCursor,
        block_request: BlockRequest,
        reuse: bool,
    ) -> Result<PlannedReservation, Error> {
        let request = block_request.reservation();
        if reuse && let Some(reservation) = batch.reserve(request) {
            return Self::reused(page.addresses, page.offsets, reservation, block_request);
        }
        if let Some(aggregation) = aggregation {
            let placement = aggregation.reserve_with(
                page.offsets,
                page.addresses,
                request,
                |eoa, extent| batch.release_aggregate(eoa, extent),
            )?;
            let range = FileRange::new(PhysicalAddress::new(placement.address()), placement.len())?;
            page.cursor = aggregation.eoa();
            return Ok(PlannedReservation {
                placement,
                block: PlannedBlock::placed(
                    page.addresses,
                    request.place_after(page.addresses.to_stored(range.start())?, None)?,
                    block_request,
                )?,
                eof: None,
            });
        }
        let (range, eof) = page.reserve(request)?;
        Ok(PlannedReservation {
            placement: Placement::Appended {
                addr: range.start().get(),
                len: range.length(),
            },
            block: PlannedBlock::placed(page.addresses, eof.placement(), block_request)?,
            eof: Some(eof),
        })
    }

    /// Associates a reusable allocation with a checked physical block.
    ///
    /// Checks the complete allocation, including its exclusive end, in stored and physical
    /// coordinates at `offsets`. The allocator keeps the range unavailable on failure.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] with placement errors from [`PlannedBlock::placed`] or address
    /// errors from [`super::context::require_range`].
    #[expect(
        clippy::needless_pass_by_value,
        reason = "`reused` consumes the reservation, so its range is planned once"
    )]
    fn reused(
        addresses: AddressMap,
        offsets: OffsetWidth,
        reservation: ReusableReservation,
        request: BlockRequest,
    ) -> Result<PlannedReservation, Error> {
        let block = PlannedBlock::placed(addresses, reservation.placement(), request)?;
        super::context::require_range(offsets, addresses, block.allocation())?;
        Ok(PlannedReservation {
            placement: Placement::Reused {
                addr: block.allocation().start().get(),
                len: block.allocation().length(),
            },
            block,
            eof: None,
        })
    }
}

/// A complete physical allocation, its request, and any end-of-file placement details.
pub(super) struct PlannedReservation {
    placement: Placement,
    block: PlannedBlock,
    eof: Option<EofPlacement>,
}

impl PlannedReservation {
    pub(super) fn range(&self) -> FileRange {
        self.block.allocation()
    }

    #[cfg(test)]
    pub(super) fn request(&self) -> ReservationRequest {
        self.block.request().reservation()
    }

    /// Returns the allocation request, encoded length, and address dependency.
    pub(super) fn block_request(&self) -> BlockRequest {
        self.block.request()
    }
    pub(super) fn encoding_dependency(&self) -> EncodingDependency {
        self.block.request().dependency()
    }
}

/// A borrowed writer limited to one reservation's encoding range.
///
/// The producer writes consecutive slices through [`Self::write`]. After a failed write, further
/// writes and completion return an error, including when the producer catches the write error.
pub(super) struct ReservedEncoding<'a> {
    engine: &'a mut WriteEngine,
    reservation: &'a PlannedReservation,
    cursor: u64,
    failed: bool,
}

impl ReservedEncoding<'_> {
    /// Writes an entire slice at the current encoding position.
    ///
    /// After an error, further writes and completion return an error. A partial I/O write can
    /// change source bytes before failing.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SerializationError`] if the slice exceeds the remaining encoding
    /// length, or [`FormatError::Internal`] if a prior write failed. Returns errors encountered
    /// during the content write.
    pub(super) fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let Self {
            engine,
            reservation,
            cursor,
            failed,
        } = self;
        if *failed {
            return Err(FormatError::Internal(
                "reserved encoding has an earlier failed write".into(),
            )
            .into());
        }
        let PlannedReservation {
            placement,
            block,
            eof: _,
        } = *reservation;
        let encoding = block.encoding();
        let length = bytes.len() as u64;
        if length > encoding.end().get() - *cursor {
            *failed = true;
            return Err(FormatError::SerializationError(format!(
                "a placement reserved {} bytes but built {}",
                encoding.length(),
                u128::from(*cursor - encoding.start().get()) + u128::from(length),
            ))
            .into());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let end = *cursor + length;
        let placement = match *placement {
            Placement::Aggregated { .. } => Placement::Aggregated {
                addr: *cursor,
                len: length,
                end,
            },
            Placement::Appended { .. } => Placement::Appended {
                addr: *cursor,
                len: length,
            },
            Placement::Reused { .. } => Placement::Reused {
                addr: *cursor,
                len: length,
            },
        };
        match engine.place(placement, bytes) {
            Ok(_) => {
                *cursor = end;
                Ok(())
            }
            Err(error) => {
                *failed = true;
                Err(error)
            }
        }
    }

    fn finish(self) -> Result<PhysicalAddress, Error> {
        let Self {
            engine,
            reservation,
            cursor,
            failed,
        } = self;
        if failed {
            return Err(FormatError::Internal(
                "reserved encoding has an earlier failed write".into(),
            )
            .into());
        }
        let PlannedReservation {
            placement,
            block,
            eof: _,
        } = reservation;
        let encoding = block.encoding();
        if cursor != encoding.end().get() {
            return Err(FormatError::SerializationError(format!(
                "a placement reserved {} bytes but built {}",
                encoding.length(),
                cursor - encoding.start().get(),
            ))
            .into());
        }
        if let Placement::Aggregated { end, .. } = *placement {
            AggregateSpace::place(engine.image.as_mut(), cursor, &[], end)?;
        }
        if engine.image.len() < block.allocation().end().get() {
            engine.pad_zeros_to(block.allocation().end().get())?;
        }
        Ok(encoding.start())
    }
}

enum Reservations {
    Batch(Vec<PlannedReservation>),
    Scalar(Option<PlannedReservation>),
}

impl Reservations {
    /// Reserves additional slots, keeping at most one reservation inline.
    fn reserve(&mut self, additional: usize) {
        match self {
            Self::Batch(reservations) => reservations.reserve(additional),
            Self::Scalar(slot) if usize::from(slot.is_some()) + additional > 1 => {
                let mut reservations = Vec::with_capacity(usize::from(slot.is_some()) + additional);
                reservations.extend(slot.take());
                *self = Self::Batch(reservations);
            }
            Self::Scalar(_) => {}
        }
    }

    fn push(&mut self, reservation: PlannedReservation) {
        match self {
            Self::Batch(reservations) => reservations.push(reservation),
            Self::Scalar(slot) => {
                assert!(slot.is_none(), "a scalar plan has one request");
                *slot = Some(reservation);
            }
        }
    }

    fn as_slice(&self) -> &[PlannedReservation] {
        match self {
            Self::Batch(reservations) => reservations,
            Self::Scalar(reservation) => reservation.as_slice(),
        }
    }
}

/// A provisional stored EOA with PAGE alignment and tail-type state.
struct AppendCursor {
    offsets: OffsetWidth,
    addresses: AddressMap,
    cursor: RelativeAddress,
    page_size: Option<FileSpacePageSize>,
    tail_type: Option<PageType>,
    fresh_boundary: Option<RelativeAddress>,
}

impl AppendCursor {
    /// Advances EOA past a complete allocation and any alignment gap.
    ///
    /// Applies [`ReservationRequest::place_at_eof`] before resolving the physical range. Checks the
    /// full reserved capacity, including any bytes beyond the encoded content, against the address
    /// width. Preserves the cursor and tail page type on error.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if stored or physical range arithmetic overflows, or
    /// [`FormatError::Internal`] if placement precedes the fresh-page boundary. Returns the width
    /// errors from [`super::context::require_range`] if either range endpoint cannot be
    /// represented.
    fn reserve(
        &mut self,
        request: ReservationRequest,
    ) -> Result<(FileRange, EofPlacement), FormatError> {
        let Self {
            offsets,
            addresses,
            cursor,
            page_size,
            tail_type,
            fresh_boundary,
        } = self;
        let eof = request.place_at_eof(*cursor, *page_size, *tail_type)?;
        let start = eof.extent().start();
        if fresh_boundary.is_some_and(|boundary| start < boundary) {
            return Err(FormatError::Internal(
                "PAGE allocation precedes its fresh-page boundary".into(),
            ));
        }
        let end = eof.extent().end();
        let range = FileRange::new(addresses.to_physical(start)?, request.size().get())?;
        super::context::require_range(*offsets, *addresses, range)?;
        *cursor = end;
        if page_size.is_some() {
            *tail_type = Some(request.page_type());
        }
        Ok((range, eof))
    }
}

#[derive(Clone, Copy)]
enum ReservationMode {
    Immediate,
    Staged,
    StagedNoReuse,
}

/// The request prefix selected before a common suffix.
#[derive(Debug, PartialEq)]
pub(super) enum ReservationChoice {
    /// The requests returned by the fallback constructor.
    Fallback,
    /// One allocation reserved from reusable space for the preferred request.
    Preferred,
}

impl WriteEngine {
    /// Reserves staged allocations with checked physical ranges before writing content.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] after uncertain publication or
    /// [`Error::Format`] for invalid aggregate, PAGE, or address geometry. Reused ranges stay
    /// unavailable on failure. The enclosing operation handles rollback.
    pub(super) fn plan_reservations(
        &mut self,
        requests: &[ReservationRequest],
    ) -> Result<ReservationPlan<'_>, Error> {
        ReservationPlan::new(
            self,
            requests
                .iter()
                .copied()
                .map(|request| BlockRequest::complete(request, EncodingDependency::Allocation)),
            ReservationMode::Staged,
        )
    }

    /// Reserves complete block capacity before writing each block's encoded bytes.
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`Self::plan_reservations`].
    pub(super) fn plan_blocks(
        &mut self,
        requests: &[BlockRequest],
    ) -> Result<ReservationPlan<'_>, Error> {
        ReservationPlan::new(self, requests.iter().copied(), ReservationMode::Staged)
    }

    /// Plans a reusable preferred request or fallback requests before a common suffix.
    ///
    /// Checks publication availability, then tries `preferred` in reusable space when the session
    /// permits reuse. Evaluates `fallback` once if the preferred request remains unreserved. The
    /// selected requests precede `suffix`, with complete capacity reserved before content emission.
    ///
    /// Reused ranges stay unavailable on failure. The enclosing commit handles rollback and
    /// publication.
    ///
    /// # Performance
    ///
    /// The preferred lookup uses scalar allocation. Batch lookup state is constructed at most
    /// once for the selected remaining requests. A preferred allocation with an empty suffix stays
    /// inline.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] after uncertain publication or
    /// [`Error::Format`] for invalid fallback requests or placement geometry.
    pub(super) fn plan_blocks_with_fallback(
        &mut self,
        preferred: BlockRequest,
        suffix: &[BlockRequest],
        fallback: impl FnOnce() -> Result<Vec<BlockRequest>, FormatError>,
    ) -> Result<(ReservationChoice, ReservationPlan<'_>), Error> {
        ReservationPlan::with_preferred(self, preferred, suffix, fallback)
    }

    /// Reserves complete blocks under the session's immediate-write reuse policy.
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`Self::plan_reservations`].
    pub(super) fn plan_immediate_blocks(
        &mut self,
        requests: &[BlockRequest],
    ) -> Result<ReservationPlan<'_>, Error> {
        ReservationPlan::new(self, requests.iter().copied(), ReservationMode::Immediate)
    }

    /// Reserves one allocation under the session's immediate-write reuse policy.
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`Self::plan_reservations`].
    pub(super) fn plan_immediate_reservation(
        &mut self,
        request: ReservationRequest,
    ) -> Result<ReservationPlan<'_>, Error> {
        ReservationPlan::new(
            self,
            core::iter::once(BlockRequest::complete(
                request,
                EncodingDependency::Allocation,
            )),
            ReservationMode::Immediate,
        )
    }

    /// Reserves one staged allocation and writes any preceding PAGE padding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] after uncertain publication,
    /// [`Error::Format`] for invalid placement geometry, or the padding write error.
    pub(super) fn reserve_request(
        &mut self,
        request: ReservationRequest,
    ) -> Result<Placement, Error> {
        self.plan_reservations(core::slice::from_ref(&request))?
            .into_scalar()
    }

    pub(super) fn reserve_object_header_with_sector_tail(
        &mut self,
        tail: HeaderTailSectorPlan,
    ) -> Result<(Placement, usize), Error> {
        if let Some(found) = self.try_reserve_object_header_with_sector_tail(
            tail,
            true,
            MAX_SECTOR_TAIL_REUSE_PROBES,
        )? {
            return Ok(found);
        }
        self.try_reserve_object_header_with_sector_tail(tail, false, MAX_SECTOR_TAIL_APPEND_PROBES)?
            .ok_or_else(|| {
                FormatError::Internal(
                    "failed to reserve an object header with a single-sector dataspace tail".into(),
                )
                .into()
            })
    }

    fn try_reserve_object_header_with_sector_tail(
        &mut self,
        tail: HeaderTailSectorPlan,
        allow_reuse: bool,
        max_probes: usize,
    ) -> Result<Option<(Placement, usize)>, Error> {
        let base = self.context.superblock().base_address();
        let length_width = self.context.widths().lengths;
        let max_total_len = tail.max_total_len(length_width);
        let mut nil_padding = 0usize;
        for probe in 0..max_probes {
            let total_len = tail.total_len(nil_padding)?;
            let total_len_u64 = total_len.to_u64();
            if let Some(max_len) = max_total_len
                && total_len_u64 > max_len
            {
                if allow_reuse {
                    return Ok(None);
                }
                return Err(FormatError::LengthTooLarge {
                    length: total_len_u64,
                    length_size: length_width.get(),
                }
                .into());
            }
            let size = NonZeroByteLength::new(total_len_u64).ok_or_else(|| {
                FormatError::Internal("an object header with a dataspace tail is empty".into())
            })?;
            let request = ReservationRequest::new(size, AllocationClass::Metadata)
                .within_physical_sector(base);
            let Some(candidate) = self.peek_staged_reservation_start(request, allow_reuse)? else {
                return Ok(None);
            };
            if tail.is_tail_within_single_sector(candidate, nil_padding)? {
                let mode = if allow_reuse {
                    ReservationMode::Staged
                } else {
                    ReservationMode::StagedNoReuse
                };
                let placement = ReservationPlan::new(
                    self,
                    core::iter::once(BlockRequest::complete(
                        request,
                        EncodingDependency::Allocation,
                    )),
                    mode,
                )?
                .into_scalar()?;
                debug_assert_eq!(placement.address(), candidate.get());
                return Ok(Some((placement, nil_padding)));
            }
            if probe + 1 < max_probes {
                nil_padding = tail.required_nil_padding_at_least(candidate, nil_padding)?;
            }
        }
        Ok(None)
    }

    fn peek_staged_reservation_start(
        &self,
        request: ReservationRequest,
        allow_reuse: bool,
    ) -> Result<Option<PhysicalAddress>, Error> {
        self.context.allocations.available()?;
        if self.publication == PublicationState::Uncertain {
            return Err(Error::AllocationPublicationUncertain);
        }
        let addresses = self.context.address_map();
        let offsets = self.context.widths().offsets;
        if allow_reuse {
            if self.fresh_page_boundary.is_some() {
                return Ok(None);
            }
            let Some(extent) = self.space.peek_request(request) else {
                return Ok(None);
            };
            let physical = addresses.to_physical(extent.start())?;
            let range = FileRange::new(physical, extent.len().get())?;
            super::context::require_range(offsets, addresses, range)?;
            return Ok(Some(physical));
        }
        if let Some(mut aggregation) = self.aggregation {
            let placement =
                aggregation.reserve_with(offsets, addresses, request, |_, _| Ok(false))?;
            return Ok(Some(PhysicalAddress::new(placement.address())));
        }
        let cursor = addresses.to_stored(PhysicalAddress::new(self.image.len()))?;
        let mut page = AppendCursor {
            offsets,
            addresses,
            cursor,
            page_size: self.space.page_size(),
            tail_type: self.space.paged_tail_type().flatten(),
            fresh_boundary: self.fresh_page_boundary,
        };
        let (range, _) = page.reserve(request)?;
        Ok(Some(range.start()))
    }
}

pub(super) const MAX_SECTOR_TAIL_REUSE_PROBES: usize = 4;
const MAX_SECTOR_TAIL_APPEND_PROBES: usize = 3;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
