use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;
#[cfg(test)]
use core::num::NonZeroU32;
use core::ops::Range;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderV1ContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderV1ContinuationMessage;
use hdf5_pure_format::__private::ObjectHeaderV1ContinuedChunkZero;
use hdf5_pure_format::__private::ObjectHeaderV1ReferenceCountPatch;
use hdf5_pure_format::__private::ObjectHeaderV1RootBlock;
use hdf5_pure_format::__private::ObjectHeaderV1RootChunk;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::ReservationRequest;

use super::fixed_v2::{
    self, ChunkZeroRetention, ScannedMessages, classify_reclaimed_root_tail, length_width_max,
};
use super::fixed_v2_counts::{V2ReferenceCountError, V2ReferenceCountTransition};
use super::v1::{self, OhV1Chunk, V1_MESSAGE_ALIGNMENT};
use super::{OhChunkKind, OhRegion, record_error};
use crate::edit::WriteEngine;
use crate::edit::commit::fixed_header::{
    FixedHeaderPhaseOne, FixedHeaderSwitches, LiveWrite, SwitchStage,
};
use crate::error::{Error, FormatError};

#[derive(Debug)]
pub(in crate::edit) enum V1ObjectRevisionPlan {
    Ready(PreparedV1ObjectRevision),
    UndersizedFirstBlock {
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        span: FileRange,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        minimum_chunk_zero_len: u64,
    },
}

impl V1ObjectRevisionPlan {
    pub(in crate::edit) fn plan(
        mut existing_chunks: Vec<OhV1Chunk>,
        widths: FormatWidths,
        spec: V1ObjectRevisionSpec,
        retention: ChunkZeroRetention,
    ) -> Result<Self, V2ReferenceCountError> {
        let V1ObjectRevisionSpec {
            increment,
            stage_3b,
            stage_3c,
            decrement,
        } = spec;

        let root = existing_chunks.first().ok_or_else(|| {
            Error::from(FormatError::Internal(
                "object header has no root chunk".into(),
            ))
        })?;
        let root_span = root.span;
        let stored = root
            .prefix()
            .ok_or_else(|| {
                Error::from(FormatError::Internal(
                    "version 1 object header root chunk has no prefix".into(),
                ))
            })?
            .reference_count();

        let counts = if increment > 0 || decrement > 0 {
            Some(V2ReferenceCountTransition::compute(
                stored, increment, decrement,
            )?)
        } else {
            None
        };
        let stage_rc = counts.map_or(stored, |transition| transition.peak().get());

        let stage_3a_write = if increment > 0 {
            let patch = ObjectHeaderV1ReferenceCountPatch::for_chunk(root_span, stage_rc)
                .map_err(Error::from)?;
            let write = LiveWrite::new(patch.range().start(), patch.bytes().to_vec())
                .map_err(Error::from)?;
            existing_chunks[0] = existing_chunks[0]
                .with_reference_count(stage_rc)
                .map_err(Error::from)?;
            Some(write)
        } else {
            None
        };

        let mut requested_stages = Vec::new();
        if let Some(region_3b) = stage_3b {
            requested_stages.push((SwitchStage::ObjectAndLink, region_3b));
        }
        if let Some(region_3c) = stage_3c {
            requested_stages.push((SwitchStage::Unlink, region_3c));
        }

        let total = requested_stages.len();
        let mut planned_stages = Vec::with_capacity(total);
        let mut virtual_chunks = V1VirtualChunks::Exact(existing_chunks);

        for (index, (stage, region)) in requested_stages.into_iter().enumerate() {
            let has_more = index + 1 < total;
            match virtual_chunks {
                V1VirtualChunks::Exact(chunks) => {
                    match V1HeaderUpdatePlan::plan(&chunks, &region, stage_rc, retention)? {
                        V1HeaderUpdatePlan::UndersizedFirstBlock {
                            span,
                            minimum_chunk_zero_len,
                        } => {
                            return Ok(Self::UndersizedFirstBlock {
                                span,
                                minimum_chunk_zero_len,
                            });
                        }
                        V1HeaderUpdatePlan::Ready(prepared) => {
                            virtual_chunks = if has_more {
                                match prepared.advance_in_place_chunks(chunks)? {
                                    Ok(next_chunks) => V1VirtualChunks::Exact(next_chunks),
                                    Err(post_split) => {
                                        V1VirtualChunks::AfterContinuationSwitch(post_split)
                                    }
                                }
                            } else {
                                V1VirtualChunks::Exact(Vec::new())
                            };
                            planned_stages.push(PlannedV1Stage::Ready { stage, prepared });
                        }
                    }
                }
                V1VirtualChunks::AfterContinuationSwitch(post_split) => {
                    post_split.validate_stage(&region, widths, retention)?;
                    planned_stages
                        .push(PlannedV1Stage::DeferredAfterContinuationSwitch { stage, region });
                    virtual_chunks = V1VirtualChunks::AfterContinuationSwitch(post_split);
                }
            }
        }

        let stage_3d_write = if decrement > 0 {
            let final_count = counts
                .ok_or_else(|| {
                    Error::from(FormatError::Internal(
                        "missing count transition for Stage 3d decrement".into(),
                    ))
                })?
                .final_count()
                .get();
            let patch = ObjectHeaderV1ReferenceCountPatch::for_chunk(root_span, final_count)
                .map_err(Error::from)?;
            Some(
                LiveWrite::new(patch.range().start(), patch.bytes().to_vec())
                    .map_err(Error::from)?,
            )
        } else {
            None
        };

        Ok(Self::Ready(PreparedV1ObjectRevision {
            counts,
            stage_rc,
            retention,
            stage_3a_write,
            stages: planned_stages,
            stage_3d_write,
        }))
    }
}

#[derive(Debug)]
pub(in crate::edit) struct PreparedV1ObjectRevision {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "inspected by unit tests in this crate")
    )]
    counts: Option<V2ReferenceCountTransition>,
    stage_rc: u32,
    retention: ChunkZeroRetention,
    stage_3a_write: Option<LiveWrite>,
    stages: Vec<PlannedV1Stage>,
    stage_3d_write: Option<LiveWrite>,
}

impl PreparedV1ObjectRevision {
    pub(in crate::edit) fn write_phase_one(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
        switches: &mut FixedHeaderSwitches,
    ) -> Result<(), Error> {
        let Self {
            counts: _,
            stage_rc,
            retention,
            stage_3a_write,
            stages,
            stage_3d_write,
        } = self;
        switches.push_stage_writes(SwitchStage::ReferenceCountIncrement, stage_3a_write, None);

        let mut live_chunks: Option<Vec<OhV1Chunk>> = None;
        let mut iter = stages.into_iter().peekable();
        while let Some(planned) = iter.next() {
            let next_is_deferred = matches!(
                iter.peek(),
                Some(PlannedV1Stage::DeferredAfterContinuationSwitch { .. })
            );
            match planned {
                PlannedV1Stage::Ready { stage, prepared } => {
                    if next_is_deferred {
                        let (output, next_chunks) =
                            prepared.write_phase_one_with_chunks(phase_one, Vec::new())?;
                        output.extend_switches(stage, switches);
                        live_chunks = Some(next_chunks);
                    } else {
                        prepared
                            .write_phase_one(phase_one)?
                            .extend_switches(stage, switches);
                    }
                }
                PlannedV1Stage::DeferredAfterContinuationSwitch { stage, region } => {
                    let chunks = live_chunks.take().ok_or_else(|| {
                        FormatError::Internal(
                            "a deferred v1 header revision is missing its preceding chunks".into(),
                        )
                    })?;
                    let prepared =
                        match V1HeaderUpdatePlan::plan(&chunks, &region, stage_rc, retention)? {
                            V1HeaderUpdatePlan::Ready(prepared) => prepared,
                            V1HeaderUpdatePlan::UndersizedFirstBlock { .. } => {
                                return Err(FormatError::Internal(
                                    "a post-split v1 header revision unexpectedly became \
                                     undersized"
                                        .into(),
                                )
                                .into());
                            }
                        };
                    if next_is_deferred {
                        let (output, next_chunks) =
                            prepared.write_phase_one_with_chunks(phase_one, chunks)?;
                        output.extend_switches(stage, switches);
                        live_chunks = Some(next_chunks);
                    } else {
                        prepared
                            .write_phase_one(phase_one)?
                            .extend_switches(stage, switches);
                    }
                }
            }
        }

        switches.push_stage_writes(SwitchStage::ReferenceCountDecrement, stage_3d_write, None);
        Ok(())
    }

    pub(in crate::edit) fn superseded_header_spans(&self) -> impl Iterator<Item = FileRange> + '_ {
        self.stages
            .iter()
            .filter_map(|stage| match stage {
                PlannedV1Stage::Ready {
                    prepared: PreparedV1HeaderUpdate::ContinuationSwitch(plan),
                    ..
                } => Some(
                    plan.superseded_continuations()
                        .iter()
                        .copied()
                        .chain(plan.reclaimed_tail()),
                ),
                PlannedV1Stage::DeferredAfterContinuationSwitch { .. }
                | PlannedV1Stage::Ready { .. } => None,
            })
            .flatten()
    }

    #[cfg(test)]
    pub(in crate::edit) const fn counts(&self) -> Option<V2ReferenceCountTransition> {
        self.counts
    }

    #[cfg(test)]
    pub(in crate::edit) fn all_stages_in_place(&self) -> bool {
        self.stages.iter().all(|stage| {
            matches!(
                stage,
                PlannedV1Stage::Ready {
                    prepared: PreparedV1HeaderUpdate::InPlace(_),
                    ..
                }
            )
        })
    }
}

#[derive(Default)]
pub(in crate::edit) struct V1ObjectRevisionSpec {
    increment: u32,
    stage_3b: Option<OhRegion>,
    stage_3c: Option<OhRegion>,
    decrement: u32,
}

impl V1ObjectRevisionSpec {
    #[cfg(test)]
    pub(in crate::edit) fn decrement_only(delta: NonZeroU32) -> Self {
        Self::default().with_decrement(delta.get())
    }

    pub(in crate::edit) fn with_increment(mut self, delta: u32) -> Self {
        self.increment = delta;
        self
    }

    pub(in crate::edit) fn with_stage_3b(mut self, region: OhRegion) -> Self {
        self.stage_3b = Some(region);
        self
    }

    pub(in crate::edit) fn with_stage_3c(mut self, region: OhRegion) -> Self {
        self.stage_3c = Some(region);
        self
    }

    pub(in crate::edit) fn with_decrement(mut self, delta: u32) -> Self {
        self.decrement = delta;
        self
    }
}

#[derive(Debug)]
pub(in crate::edit) enum V1HeaderUpdatePlan {
    Ready(PreparedV1HeaderUpdate),
    UndersizedFirstBlock {
        span: FileRange,
        minimum_chunk_zero_len: u64,
    },
}

impl V1HeaderUpdatePlan {
    pub(in crate::edit) fn plan(
        existing_chunks: &[OhV1Chunk],
        updated_messages: &OhRegion,
        reference_count: u32,
        retention: ChunkZeroRetention,
    ) -> Result<Self, Error> {
        let root = require_valid_existing_v1_chunks(existing_chunks, updated_messages)?;
        let widths = updated_messages.widths();
        let scanned = fixed_v2::scan_updated_messages(updated_messages, retention)?;

        if existing_chunks.len() == 1
            && root.span.within_single_physical_sector()
            && !v1_chunk_has_continuation(root)?
        {
            match ObjectHeaderV1RootBlock::new(
                reference_count,
                root.span.length(),
                &scanned.non_nil,
            ) {
                Ok(block) => {
                    let len = block.encoded_len();
                    let mut encoded = [0u8; PHYSICAL_SECTOR_BYTES];
                    let switch =
                        block.encode_switch_into(root.root_chunk()?, &mut encoded[..len])?;
                    let live_write = if switch.is_empty() {
                        None
                    } else {
                        let range = ObjectHeaderV1RootBlock::switch_physical_range(
                            root.span.start(),
                            switch.clone(),
                        )?;
                        Some(LiveWrite::new(range.start(), encoded[switch].to_vec())?)
                    };
                    return Ok(Self::Ready(PreparedV1HeaderUpdate::InPlace(live_write)));
                }
                Err(FormatError::InvalidObjectHeaderChunkLength { index: 0, .. }) => {}
                Err(error) => return Err(error.into()),
            }
        }

        let retained_len = scanned.retained_range.as_ref().map(Range::len);
        let chunk_zero_sizing = choose_v1_chunk_zero_layout(root.span, widths, retained_len)?;

        if let Some(prepared) = try_v1_continuation_chunk_in_place(
            existing_chunks,
            reference_count,
            widths,
            &scanned,
            retention,
            &chunk_zero_sizing,
        )? {
            return Ok(Self::Ready(prepared));
        }

        let layout = match chunk_zero_sizing {
            V1ChunkZeroSizing::Undersized {
                minimum_chunk_zero_len,
            } => {
                return Ok(Self::UndersizedFirstBlock {
                    span: root.span,
                    minimum_chunk_zero_len,
                });
            }
            V1ChunkZeroSizing::Sized(layout) => layout,
        };

        let (retained_bytes, continuation_bytes) = if layout.keep_retained {
            scanned.split_retained()
        } else {
            (Vec::new(), scanned.non_nil.into_owned())
        };
        let continuation_chunk_ranges =
            partition_v1_continuation_chunks(widths, &continuation_bytes)?;
        let superseded_continuations = existing_chunks[1..]
            .iter()
            .map(|chunk| chunk.span)
            .collect();

        Ok(Self::Ready(PreparedV1HeaderUpdate::ContinuationSwitch(
            V1ContinuationSwitchPlan {
                root_span: root.span,
                chunk_zero_span: layout.chunk_zero_span,
                previous_root_bytes: root.raw_bytes().to_vec(),
                reference_count,
                widths,
                retained_bytes,
                continuation_bytes,
                continuation_chunk_ranges,
                reclaimed_tail: layout.reclaimed_tail,
                superseded_continuations,
            },
        )))
    }
}

#[derive(Debug)]
pub(in crate::edit) enum PreparedV1HeaderUpdate {
    ContinuationSwitch(V1ContinuationSwitchPlan),
    InPlace(Option<LiveWrite>),
}

impl PreparedV1HeaderUpdate {
    pub(in crate::edit) fn write_phase_one(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
    ) -> Result<V1HeaderUpdateOutput, Error> {
        match self {
            Self::InPlace(live_write) => Ok(V1HeaderUpdateOutput {
                live_write,
                freed: Vec::new(),
            }),
            Self::ContinuationSwitch(plan) => {
                plan.write_continuation_chunks_and_encode_switch(phase_one.engine_mut())
            }
        }
    }

    pub(in crate::edit) fn write_phase_one_with_chunks(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
        existing_chunks: Vec<OhV1Chunk>,
    ) -> Result<(V1HeaderUpdateOutput, Vec<OhV1Chunk>), Error> {
        match self {
            Self::InPlace(live_write) => {
                let next_chunks = match &live_write {
                    Some(write) => apply_v1_in_place_to_chunks(existing_chunks, write)?,
                    None => existing_chunks,
                };
                Ok((
                    V1HeaderUpdateOutput {
                        live_write,
                        freed: Vec::new(),
                    },
                    next_chunks,
                ))
            }
            Self::ContinuationSwitch(plan) => {
                plan.write_continuation_chunks_and_encode_switch_with_chunks(phase_one.engine_mut())
            }
        }
    }

    fn advance_in_place_chunks(
        &self,
        existing_chunks: Vec<OhV1Chunk>,
    ) -> Result<Result<Vec<OhV1Chunk>, V1PostSplitChunkZeroState>, Error> {
        match self {
            Self::InPlace(Some(write)) => {
                Ok(Ok(apply_v1_in_place_to_chunks(existing_chunks, write)?))
            }
            Self::InPlace(None) => Ok(Ok(existing_chunks)),
            Self::ContinuationSwitch(plan) => Ok(Err(V1PostSplitChunkZeroState {
                chunk_zero_span: plan.chunk_zero_span,
            })),
        }
    }
}

#[derive(Debug)]
pub(in crate::edit) struct V1ContinuationSwitchPlan {
    root_span: FileRange,
    chunk_zero_span: FileRange,
    previous_root_bytes: Vec<u8>,
    reference_count: u32,
    widths: FormatWidths,
    retained_bytes: Vec<u8>,
    continuation_bytes: Vec<u8>,
    continuation_chunk_ranges: Vec<Range<usize>>,
    reclaimed_tail: Option<FileRange>,
    superseded_continuations: Vec<FileRange>,
}

impl V1ContinuationSwitchPlan {
    pub(in crate::edit) fn reclaimed_tail(&self) -> Option<FileRange> {
        self.reclaimed_tail
    }

    pub(in crate::edit) fn superseded_continuations(&self) -> &[FileRange] {
        &self.superseded_continuations
    }

    fn write_continuation_chunks_and_encode_switch(
        self,
        engine: &mut WriteEngine,
    ) -> Result<V1HeaderUpdateOutput, Error> {
        self.write_continuation_chunks_and_encode_switch_inner(engine, false)
            .map(|(output, _)| output)
    }

    fn write_continuation_chunks_and_encode_switch_with_chunks(
        self,
        engine: &mut WriteEngine,
    ) -> Result<(V1HeaderUpdateOutput, Vec<OhV1Chunk>), Error> {
        let (output, next_chunks) =
            self.write_continuation_chunks_and_encode_switch_inner(engine, true)?;
        let chunks = next_chunks.ok_or_else(|| {
            FormatError::Internal("v1 continuation switch did not return post-switch chunks".into())
        })?;
        Ok((output, chunks))
    }

    fn write_continuation_chunks_and_encode_switch_inner(
        self,
        engine: &mut WriteEngine,
        retain_chunks: bool,
    ) -> Result<(V1HeaderUpdateOutput, Option<Vec<OhV1Chunk>>), Error> {
        let base_address = engine.context.superblock().base_address();
        let addresses = engine.context.address_map();
        let cont_record_len = ObjectHeaderV1ContinuationMessage::record_len(self.widths).to_u64();

        let mut next_continuation: Option<ObjectHeaderContinuation> = None;
        let mut total_continuation_messages = 0u16;
        let mut placed_continuation_chunks =
            retain_chunks.then(|| Vec::with_capacity(self.continuation_chunk_ranges.len()));

        for range in self.continuation_chunk_ranges.iter().rev() {
            let slice = &self.continuation_bytes[range.clone()];
            let chunk = match next_continuation {
                None => ObjectHeaderV1ContinuationChunk::new(self.widths, slice)?,
                Some(next) => {
                    let chunk_len = slice
                        .len()
                        .to_u64()
                        .checked_add(cont_record_len)
                        .ok_or_else(|| FormatError::OffsetOverflow {
                            offset: slice.len().to_u64(),
                            length: cont_record_len,
                        })?;
                    ObjectHeaderV1ContinuationChunk::with_continuation(
                        self.widths,
                        chunk_len,
                        slice,
                        next,
                    )?
                }
            };
            total_continuation_messages = total_continuation_messages
                .checked_add(chunk.message_count().get())
                .ok_or(FormatError::ValueTooLargeForRepresentation {
                    value: u64::from(total_continuation_messages)
                        + u64::from(chunk.message_count().get()),
                    target: "the version 1 object header message count",
                })?;
            let encoded = chunk.to_bytes()?;
            let encoded_len = encoded.len().to_u64();
            let size = NonZeroByteLength::new(encoded_len).ok_or_else(|| {
                FormatError::Internal(
                    "a version 1 object header continuation chunk is empty".into(),
                )
            })?;
            let request = ReservationRequest::new(size, AllocationClass::Metadata)
                .within_physical_sector(base_address);
            let placement = engine.reserve_request(request)?;
            let physical = PhysicalAddress::new(engine.place(placement, &encoded)?);
            let stored = addresses.to_stored(physical)?;
            next_continuation = Some(ObjectHeaderContinuation::new(
                stored,
                encoded_len,
                self.widths,
            )?);
            if let Some(continuation_chunks) = &mut placed_continuation_chunks {
                let span = FileRange::new(physical, encoded_len)?;
                continuation_chunks.push(OhV1Chunk::from_continuation_bytes(span, encoded)?);
            }
        }

        let first_continuation = next_continuation.ok_or_else(|| {
            FormatError::Internal(
                "a v1 continuation switch requires at least one continuation chunk".into(),
            )
        })?;
        let continuation_count = NonZeroU16::new(total_continuation_messages).ok_or_else(|| {
            FormatError::Internal("a v1 continuation switch has zero continuation messages".into())
        })?;
        let chunk_zero = ObjectHeaderV1ContinuedChunkZero::new(
            self.reference_count,
            self.widths,
            self.chunk_zero_span.length(),
            &self.retained_bytes,
            first_continuation,
            continuation_count,
        )?;

        let previous_root = ObjectHeaderV1RootChunk::decode_frame(&self.previous_root_bytes, ())?;
        let mut encoded_chunk_zero = vec![0u8; chunk_zero.encoded_len()];
        let switch = chunk_zero.encode_switch_into(previous_root, &mut encoded_chunk_zero)?;
        let live_write = if switch.is_empty() {
            None
        } else {
            let switch_range = ObjectHeaderV1ContinuedChunkZero::switch_physical_range(
                self.root_span.start(),
                switch.clone(),
            )?;
            Some(LiveWrite::new(
                switch_range.start(),
                encoded_chunk_zero[switch].to_vec(),
            )?)
        };

        let next_chunks = match placed_continuation_chunks {
            Some(mut continuation_chunks) => {
                continuation_chunks.reverse();
                let root_chunk =
                    OhV1Chunk::from_root_bytes(self.chunk_zero_span, encoded_chunk_zero)?;
                let mut chunks = Vec::with_capacity(1 + continuation_chunks.len());
                chunks.push(root_chunk);
                chunks.extend(continuation_chunks);
                Some(chunks)
            }
            None => None,
        };

        let mut freed = Vec::with_capacity(
            self.superseded_continuations.len() + usize::from(self.reclaimed_tail.is_some()),
        );
        for span in self.superseded_continuations {
            let stored = addresses.to_stored(span.start())?;
            let class = engine
                .space
                .object_header_free_class(stored, ByteLength::new(span.length()));
            freed.push((span, class));
        }
        if let Some(tail) = self.reclaimed_tail {
            let class = classify_reclaimed_root_tail(
                &engine.space,
                addresses.to_stored(self.root_span.start())?,
                self.root_span.length(),
                addresses.to_stored(tail.start())?,
                tail.length(),
            )?;
            freed.push((tail, class));
        }

        Ok((V1HeaderUpdateOutput { live_write, freed }, next_chunks))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::edit) struct V1HeaderUpdateOutput {
    pub(in crate::edit) live_write: Option<LiveWrite>,
    pub(in crate::edit) freed: Vec<(FileRange, FreeClass)>,
}

impl V1HeaderUpdateOutput {
    pub(in crate::edit) fn extend_switches(
        self,
        stage: SwitchStage,
        switches: &mut FixedHeaderSwitches,
    ) {
        switches.push_stage_writes(stage, self.live_write, None);
        switches.freed.extend(self.freed);
    }
}

#[derive(Clone, Copy, Debug)]
struct V1PostSplitChunkZeroState {
    chunk_zero_span: FileRange,
}

impl V1PostSplitChunkZeroState {
    fn validate_stage(
        self,
        updated_messages: &OhRegion,
        widths: FormatWidths,
        retention: ChunkZeroRetention,
    ) -> Result<(), Error> {
        if !updated_messages.is_v1() {
            return Err(FormatError::Internal(
                "updated messages do not match version 1 object header format".into(),
            )
            .into());
        }
        let scanned = fixed_v2::scan_updated_messages(updated_messages, retention)?;
        let retained_len = scanned.retained_range.as_ref().map(Range::len);
        let layout = match choose_v1_chunk_zero_layout(self.chunk_zero_span, widths, retained_len)?
        {
            V1ChunkZeroSizing::Sized(layout) => layout,
            V1ChunkZeroSizing::Undersized { .. } => {
                return Err(FormatError::Internal(
                    "an already-sized v1 chunk 0 unexpectedly became undersized".into(),
                )
                .into());
            }
        };
        let (_, continuation_bytes) = if layout.keep_retained {
            scanned.split_retained()
        } else {
            (Vec::new(), scanned.non_nil.into_owned())
        };
        partition_v1_continuation_chunks(widths, &continuation_bytes)?;
        Ok(())
    }
}

enum V1VirtualChunks {
    AfterContinuationSwitch(V1PostSplitChunkZeroState),
    Exact(Vec<OhV1Chunk>),
}

#[derive(Debug)]
enum PlannedV1Stage {
    DeferredAfterContinuationSwitch {
        stage: SwitchStage,
        region: OhRegion,
    },
    Ready {
        stage: SwitchStage,
        prepared: PreparedV1HeaderUpdate,
    },
}

enum V1ChunkZeroSizing {
    Sized(V1ChunkZeroLayout),
    Undersized { minimum_chunk_zero_len: u64 },
}

struct V1ChunkZeroLayout {
    chunk_zero_span: FileRange,
    keep_retained: bool,
    reclaimed_tail: Option<FileRange>,
}

fn require_valid_existing_v1_chunks<'a>(
    existing_chunks: &'a [OhV1Chunk],
    updated_messages: &OhRegion,
) -> Result<&'a OhV1Chunk, Error> {
    let Some((root, continuations)) = existing_chunks.split_first() else {
        return Err(FormatError::Internal("object header has no root chunk".into()).into());
    };
    if root.kind() != OhChunkKind::Root || root.span.length() == 0 {
        return Err(
            FormatError::Internal("first object header chunk must be a root chunk".into()).into(),
        );
    }
    if !updated_messages.is_v1() {
        return Err(FormatError::Internal(
            "updated messages do not match version 1 object header format".into(),
        )
        .into());
    }
    for chunk in continuations {
        if chunk.kind() != OhChunkKind::Continuation || chunk.span.length() == 0 {
            return Err(FormatError::Internal(
                "version 1 continuation chunk metadata is invalid".into(),
            )
            .into());
        }
    }
    require_disjoint_v1_chunks(existing_chunks)?;
    Ok(root)
}

fn require_disjoint_v1_chunks(chunks: &[OhV1Chunk]) -> Result<(), Error> {
    match chunks {
        [] | [_] => Ok(()),
        [first, second] => {
            if first.span.overlaps(second.span) {
                return Err(Error::EditUnsupported("object header chunks overlap"));
            }
            Ok(())
        }
        many => {
            let mut spans: Vec<FileRange> = many.iter().map(|chunk| chunk.span).collect();
            spans.sort_unstable_by_key(|span| span.start());
            if spans.windows(2).any(|pair| pair[0].overlaps(pair[1])) {
                return Err(Error::EditUnsupported("object header chunks overlap"));
            }
            Ok(())
        }
    }
}

fn try_v1_continuation_chunk_in_place(
    existing_chunks: &[OhV1Chunk],
    reference_count: u32,
    widths: FormatWidths,
    scanned: &ScannedMessages<'_>,
    retention: ChunkZeroRetention,
    chunk_zero_sizing: &V1ChunkZeroSizing,
) -> Result<Option<PreparedV1HeaderUpdate>, Error> {
    let [root, continuation_chunk] = existing_chunks else {
        return Ok(None);
    };
    let root_prefix = root.prefix().ok_or_else(|| {
        FormatError::Internal("version 1 object header root chunk has no prefix".into())
    })?;
    if root_prefix.reference_count() != reference_count {
        return Ok(None);
    }
    if !continuation_chunk.span.within_single_physical_sector()
        || v1_chunk_has_continuation(continuation_chunk)?
    {
        return Ok(None);
    }

    let (existing_root_records, existing_root_has_target) =
        extract_v1_root_non_continuation_records(root, retention)?;
    let chunk_zero_wants_retained = matches!(
        chunk_zero_sizing,
        V1ChunkZeroSizing::Sized(V1ChunkZeroLayout {
            keep_retained: true,
            ..
        })
    );

    let remaining_messages: Cow<'_, [u8]> = if chunk_zero_wants_retained {
        let Some(retained_slice) = scanned.retained_slice() else {
            return Ok(None);
        };
        if existing_root_records.as_slice() == retained_slice {
            Cow::Owned(scanned.messages_without_retained())
        } else if existing_root_has_target
            && let Some(suffix) = scanned
                .non_nil
                .strip_prefix(existing_root_records.as_slice())
        {
            Cow::Borrowed(suffix)
        } else {
            return Ok(None);
        }
    } else if existing_root_records.is_empty() {
        Cow::Borrowed(&scanned.non_nil)
    } else if let Some(suffix) = scanned
        .non_nil
        .strip_prefix(existing_root_records.as_slice())
    {
        Cow::Borrowed(suffix)
    } else {
        return Ok(None);
    };

    let new_continuation = match ObjectHeaderV1ContinuationChunk::with_length(
        widths,
        continuation_chunk.span.length(),
        &remaining_messages,
    ) {
        Ok(chunk) => chunk,
        Err(FormatError::InvalidObjectHeaderChunkLength { index: 1, .. }) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if new_continuation.message_count().get() != continuation_chunk.record_count() {
        return Ok(None);
    }

    let len = new_continuation.encoded_len();
    let mut encoded = [0u8; PHYSICAL_SECTOR_BYTES];
    new_continuation
        .encode_into(&mut encoded[..len])
        .map_err(FormatError::from)?;
    let live_write = if &encoded[..len] == continuation_chunk.raw_bytes() {
        None
    } else {
        Some(LiveWrite::new(
            continuation_chunk.span.start(),
            encoded[..len].to_vec(),
        )?)
    };
    Ok(Some(PreparedV1HeaderUpdate::InPlace(live_write)))
}

fn v1_chunk_has_continuation(chunk: &OhV1Chunk) -> Result<bool, Error> {
    for record in chunk.frame()?.records() {
        let record = record.map_err(record_error)?;
        if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
            return Ok(true);
        }
    }
    Ok(false)
}

fn extract_v1_root_non_continuation_records(
    root: &OhV1Chunk,
    retention: ChunkZeroRetention,
) -> Result<(Vec<u8>, bool), Error> {
    let target = match retention {
        ChunkZeroRetention::FirstMessage(msg_type) => Some(msg_type),
        ChunkZeroRetention::None => None,
    };
    let region = root.frame()?.records_region();
    let mut records = Vec::new();
    let mut has_target = false;
    let mut position = 0;
    while let Some(record) = v1::next_v1_record(region, position)? {
        let range = record.range();
        position = range.end;
        match record.msg_type() {
            MessageType::NIL | MessageType::OBJECT_HEADER_CONTINUATION => {}
            msg_type => {
                if target == Some(msg_type) {
                    has_target = true;
                }
                records.extend_from_slice(&region[range]);
            }
        }
    }
    Ok((records, has_target))
}

fn choose_v1_chunk_zero_layout(
    root_span: FileRange,
    widths: FormatWidths,
    candidate_retained_len: Option<usize>,
) -> Result<V1ChunkZeroSizing, FormatError> {
    let old_len = root_span.length();
    let min_empty_len = ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0)?.to_u64();
    if old_len < min_empty_len {
        return Ok(V1ChunkZeroSizing::Undersized {
            minimum_chunk_zero_len: min_empty_len,
        });
    }

    let min_retained_len = candidate_retained_len
        .map(|len| ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, len))
        .transpose()?
        .map(Narrow::to_u64);
    let sector_remaining = PHYSICAL_SECTOR_SIZE - (root_span.start().get() % PHYSICAL_SECTOR_SIZE);

    if old_len <= sector_remaining {
        let keep_retained = min_retained_len.is_some_and(|min_ret| min_ret <= old_len);
        return Ok(V1ChunkZeroSizing::Sized(V1ChunkZeroLayout {
            chunk_zero_span: root_span,
            keep_retained,
            reclaimed_tail: None,
        }));
    }

    if min_empty_len <= sector_remaining {
        let (keep_retained, chunk_zero_len) = match min_retained_len {
            Some(min_ret) if min_ret <= sector_remaining => (true, min_ret),
            _ => (false, min_empty_len),
        };
        return Ok(V1ChunkZeroSizing::Sized(shrunk_v1_chunk_zero_layout(
            root_span,
            chunk_zero_len,
            keep_retained,
        )?));
    }

    if old_len <= PHYSICAL_SECTOR_SIZE {
        let keep_retained = min_retained_len.is_some_and(|min_ret| min_ret <= old_len);
        return Ok(V1ChunkZeroSizing::Sized(V1ChunkZeroLayout {
            chunk_zero_span: root_span,
            keep_retained,
            reclaimed_tail: None,
        }));
    }

    let (keep_retained, chunk_zero_len) = match min_retained_len {
        Some(min_ret) if min_ret <= PHYSICAL_SECTOR_SIZE => (true, min_ret),
        _ => (false, min_empty_len),
    };
    Ok(V1ChunkZeroSizing::Sized(shrunk_v1_chunk_zero_layout(
        root_span,
        chunk_zero_len,
        keep_retained,
    )?))
}

fn shrunk_v1_chunk_zero_layout(
    root_span: FileRange,
    chunk_zero_len: u64,
    keep_retained: bool,
) -> Result<V1ChunkZeroLayout, FormatError> {
    let chunk_zero_span = FileRange::new(root_span.start(), chunk_zero_len)?;
    let tail_len = root_span.length() - chunk_zero_len;
    let reclaimed_tail = (tail_len > 0)
        .then(|| FileRange::new(chunk_zero_span.end(), tail_len))
        .transpose()?;
    Ok(V1ChunkZeroLayout {
        chunk_zero_span,
        keep_retained,
        reclaimed_tail,
    })
}

fn partition_v1_continuation_chunks(
    widths: FormatWidths,
    continuation_bytes: &[u8],
) -> Result<Vec<Range<usize>>, Error> {
    let max_chunk_len = length_width_max(widths.lengths) & !(V1_MESSAGE_ALIGNMENT.to_u64() - 1);
    let single_len = if continuation_bytes.is_empty() {
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN.to_u64()
    } else {
        continuation_bytes.len().to_u64()
    };
    if single_len <= max_chunk_len {
        return Ok(core::iter::once(0..continuation_bytes.len()).collect());
    }

    let cont_record_len = ObjectHeaderV1ContinuationMessage::record_len(widths).to_u64();
    let max_continued_payload =
        max_chunk_len
            .checked_sub(cont_record_len)
            .ok_or(FormatError::LengthTooLarge {
                length: cont_record_len,
                length_size: widths.lengths.get(),
            })?;

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < continuation_bytes.len() {
        let remaining = (continuation_bytes.len() - start).to_u64();
        if remaining <= max_chunk_len {
            chunks.push(start..continuation_bytes.len());
            break;
        }
        let mut end = start;
        while let Some(record) = v1::next_v1_record(continuation_bytes, end)? {
            let next_end = record.range().end;
            if (next_end - start).to_u64() > max_continued_payload {
                break;
            }
            end = next_end;
        }
        if end == start {
            let record_len = v1::next_v1_record(continuation_bytes, start)?
                .map_or(0, |record| record.range().len().to_u64());
            return Err(FormatError::LengthTooLarge {
                length: cont_record_len + record_len,
                length_size: widths.lengths.get(),
            }
            .into());
        }
        chunks.push(start..end);
        if 1 + chunks.len() >= super::MAX_OH_CHUNKS {
            return Err(Error::EditUnsupported(
                "object header has too many continuation chunks",
            ));
        }
        start = end;
    }
    Ok(chunks)
}

fn apply_v1_in_place_to_chunks(
    mut chunks: Vec<OhV1Chunk>,
    write: &LiveWrite,
) -> Result<Vec<OhV1Chunk>, Error> {
    let write_range = write.range();
    match chunks.as_mut_slice() {
        [root] => {
            if write_range.start() < root.span.start() || write_range.end() > root.span.end() {
                return Err(FormatError::Internal(
                    "in-place v1 root write extends outside chunk 0 span".into(),
                )
                .into());
            }
            *root = root.with_patched_range(write_range.start(), write.bytes())?;
            Ok(chunks)
        }
        [_root, continuation_chunk] => {
            if write_range.start() < continuation_chunk.span.start()
                || write_range.end() > continuation_chunk.span.end()
            {
                return Err(FormatError::Internal(
                    "in-place v1 continuation write extends outside chunk 1 span".into(),
                )
                .into());
            }
            *continuation_chunk =
                continuation_chunk.with_patched_range(write_range.start(), write.bytes())?;
            Ok(chunks)
        }
        _ => Err(FormatError::Internal(
            "in-place v1 header update requires one or two object header chunks".into(),
        )
        .into()),
    }
}

const PHYSICAL_SECTOR_BYTES: usize = 512;
const _: () = assert!(PHYSICAL_SECTOR_BYTES as u64 == PHYSICAL_SECTOR_SIZE);

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
