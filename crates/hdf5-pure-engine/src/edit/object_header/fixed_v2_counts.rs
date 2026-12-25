use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_format::__private::FormatWidths;

use super::fixed_v2::{
    ChunkZeroRetention, PostSplitChunkZeroState, PreparedV2HeaderUpdate, V2HeaderUpdatePlan,
};
use super::reference_count::{self, HeaderCountError};
use super::{OhChunk, OhRegion, TimestampUpdate};
use crate::edit::commit::fixed_header::{FixedHeaderPhaseOne, FixedHeaderSwitches, SwitchStage};
use crate::error::{Error, FormatError};

#[derive(Debug)]
pub(in crate::edit) enum V2ObjectRevisionPlan {
    Ready(PreparedV2ObjectRevision),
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

impl V2ObjectRevisionPlan {
    pub(in crate::edit) fn plan(
        existing_chunks: Vec<OhChunk>,
        widths: FormatWidths,
        spec: V2ObjectRevisionSpec,
        retention: ChunkZeroRetention,
        timestamp_update: TimestampUpdate,
    ) -> Result<Self, V2ReferenceCountError> {
        let V2ObjectRevisionSpec {
            increment,
            mut stage_3b,
            mut stage_3c,
            decrement,
        } = spec;

        let mut requested_stages = Vec::new();
        let counts = if increment > 0 || decrement > 0 {
            let needs_original_region = increment > 0 || (stage_3b.is_none() && stage_3c.is_none());
            let (stored, original_region) = if needs_original_region {
                let region = OhRegion::from_chunks(&existing_chunks, widths)?;
                let stored = region.reference_count()?;
                (stored, Some(region))
            } else {
                let stored = reference_count::reference_count_in_chunks(&existing_chunks)?;
                (stored, None)
            };
            let counts = V2ReferenceCountTransition::compute(stored, increment, decrement)?;

            if let Some(region_3b) = &mut stage_3b {
                region_3b
                    .reference_count_mut()?
                    .set_omitting_one(counts.peak())?;
            }
            if let Some(region_3c) = &mut stage_3c {
                region_3c
                    .reference_count_mut()?
                    .set_omitting_one(counts.peak())?;
            }

            let needs_original_for_3d = decrement > 0 && stage_3b.is_none() && stage_3c.is_none();
            let original_after_3a = if increment > 0 {
                let original = original_region.ok_or_else(|| {
                    Error::from(FormatError::Internal(
                        "original header region missing for Stage 3a increment".into(),
                    ))
                })?;
                let (mut region_3a, remaining) = if needs_original_for_3d {
                    (original.clone(), Some(original))
                } else {
                    (original, None)
                };
                region_3a
                    .reference_count_mut()?
                    .set_omitting_one(counts.peak())?;
                requested_stages.push((SwitchStage::ReferenceCountIncrement, region_3a));
                remaining
            } else {
                original_region
            };

            let region_3d = if decrement > 0 {
                let mut base = if let Some(region_3c) = &stage_3c {
                    region_3c.clone()
                } else if let Some(region_3b) = &stage_3b {
                    region_3b.clone()
                } else {
                    original_after_3a.ok_or_else(|| {
                        Error::from(FormatError::Internal(
                            "original header region missing for Stage 3d decrement".into(),
                        ))
                    })?
                };
                base.reference_count_mut()?
                    .set_omitting_one(counts.final_count())?;
                Some(base)
            } else {
                None
            };

            if let Some(region_3b) = stage_3b {
                requested_stages.push((SwitchStage::ObjectAndLink, region_3b));
            }
            if let Some(region_3c) = stage_3c {
                requested_stages.push((SwitchStage::Unlink, region_3c));
            }
            if let Some(region_3d) = region_3d {
                requested_stages.push((SwitchStage::ReferenceCountDecrement, region_3d));
            }
            Some(counts)
        } else {
            if let Some(region_3b) = stage_3b {
                requested_stages.push((SwitchStage::ObjectAndLink, region_3b));
            }
            if let Some(region_3c) = stage_3c {
                requested_stages.push((SwitchStage::Unlink, region_3c));
            }
            None
        };

        let total = requested_stages.len();
        let mut planned_stages = Vec::with_capacity(total);
        let mut virtual_chunks = VirtualChunks::Exact(existing_chunks);

        for (index, (stage, region)) in requested_stages.into_iter().enumerate() {
            let has_more = index + 1 < total;
            match virtual_chunks {
                VirtualChunks::Exact(chunks) => {
                    match V2HeaderUpdatePlan::plan(&chunks, &region, retention, timestamp_update)? {
                        V2HeaderUpdatePlan::UndersizedFirstBlock {
                            span,
                            minimum_chunk_zero_len,
                        } => {
                            return Ok(Self::UndersizedFirstBlock {
                                span,
                                minimum_chunk_zero_len,
                            });
                        }
                        V2HeaderUpdatePlan::Ready(prepared) => {
                            virtual_chunks = if has_more {
                                match prepared.advance_in_place_chunks(chunks)? {
                                    Ok(next_chunks) => VirtualChunks::Exact(next_chunks),
                                    Err(post_split) => {
                                        VirtualChunks::AfterContinuationSwitch(post_split)
                                    }
                                }
                            } else {
                                VirtualChunks::Exact(Vec::new())
                            };
                            planned_stages.push(PlannedRevisionStage::Ready { stage, prepared });
                        }
                    }
                }
                VirtualChunks::AfterContinuationSwitch(post_split) => {
                    post_split.validate_stage(&region, retention)?;
                    planned_stages.push(PlannedRevisionStage::DeferredAfterContinuationSwitch {
                        stage,
                        region,
                    });
                    virtual_chunks = VirtualChunks::AfterContinuationSwitch(post_split);
                }
            }
        }

        Ok(Self::Ready(PreparedV2ObjectRevision {
            counts,
            retention,
            timestamp_update,
            stages: planned_stages,
        }))
    }
}

#[derive(Debug)]
pub(in crate::edit) struct PreparedV2ObjectRevision {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "inspected by unit tests in this crate")
    )]
    counts: Option<V2ReferenceCountTransition>,
    retention: ChunkZeroRetention,
    timestamp_update: TimestampUpdate,
    stages: Vec<PlannedRevisionStage>,
}

impl PreparedV2ObjectRevision {
    pub(in crate::edit) fn write_phase_one(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
        switches: &mut FixedHeaderSwitches,
    ) -> Result<(), Error> {
        let Self {
            counts: _,
            retention,
            timestamp_update,
            stages,
        } = self;
        let mut live_chunks: Option<Vec<OhChunk>> = None;
        let mut iter = stages.into_iter().peekable();
        while let Some(planned) = iter.next() {
            let next_is_deferred = matches!(
                iter.peek(),
                Some(PlannedRevisionStage::DeferredAfterContinuationSwitch { .. })
            );
            match planned {
                PlannedRevisionStage::Ready { stage, prepared } => {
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
                PlannedRevisionStage::DeferredAfterContinuationSwitch { stage, region } => {
                    let chunks = live_chunks.take().ok_or_else(|| {
                        FormatError::Internal(
                            "a deferred v2 header revision is missing its preceding chunks".into(),
                        )
                    })?;
                    let prepared = match V2HeaderUpdatePlan::plan(
                        &chunks,
                        &region,
                        retention,
                        timestamp_update,
                    )? {
                        V2HeaderUpdatePlan::Ready(prepared) => prepared,
                        V2HeaderUpdatePlan::UndersizedFirstBlock { .. } => {
                            return Err(FormatError::Internal(
                                "a post-split v2 header revision unexpectedly became undersized"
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
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::edit) const fn counts(&self) -> Option<V2ReferenceCountTransition> {
        self.counts
    }

    pub(in crate::edit) fn superseded_header_spans(&self) -> impl Iterator<Item = FileRange> + '_ {
        self.stages
            .iter()
            .filter_map(|stage| match stage {
                PlannedRevisionStage::Ready {
                    prepared: PreparedV2HeaderUpdate::ContinuationSwitch(plan),
                    ..
                } => Some(
                    plan.superseded_continuations()
                        .iter()
                        .copied()
                        .chain(plan.reclaimed_tail()),
                ),
                PlannedRevisionStage::DeferredAfterContinuationSwitch { .. }
                | PlannedRevisionStage::Ready { .. } => None,
            })
            .flatten()
    }

    #[cfg(test)]
    pub(in crate::edit) fn stage_count(&self) -> usize {
        self.stages.len()
    }

    #[cfg(test)]
    pub(in crate::edit) fn all_stages_in_place(&self) -> bool {
        self.stages.iter().all(|stage| {
            matches!(
                stage,
                PlannedRevisionStage::Ready { prepared, .. } if prepared.is_in_place()
            )
        })
    }
}

#[derive(Default)]
pub(in crate::edit) struct V2ObjectRevisionSpec {
    increment: u32,
    stage_3b: Option<OhRegion>,
    stage_3c: Option<OhRegion>,
    decrement: u32,
}

impl V2ObjectRevisionSpec {
    #[cfg(test)]
    pub(in crate::edit) fn increment_only(delta: NonZeroU32) -> Self {
        Self::default().with_increment(delta.get())
    }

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) struct V2ReferenceCountTransition {
    stored: NonZeroU32,
    peak: NonZeroU32,
    final_count: NonZeroU32,
}

impl V2ReferenceCountTransition {
    pub(in crate::edit) fn compute(
        stored: u32,
        increment: u32,
        decrement: u32,
    ) -> Result<Self, V2ReferenceCountError> {
        let stored_nz = NonZeroU32::new(stored).ok_or(V2ReferenceCountError::ZeroStoredCount)?;
        let peak = stored_nz
            .get()
            .checked_add(increment)
            .and_then(NonZeroU32::new)
            .ok_or(V2ReferenceCountError::Overflow { stored, increment })?;
        let final_count = if decrement == 0 {
            peak
        } else {
            peak.get()
                .checked_sub(decrement)
                .and_then(NonZeroU32::new)
                .ok_or(V2ReferenceCountError::Underflow {
                    peak: peak.get(),
                    decrement,
                })?
        };
        Ok(Self {
            stored: stored_nz,
            peak,
            final_count,
        })
    }

    #[cfg(test)]
    pub(in crate::edit) const fn stored(self) -> NonZeroU32 {
        self.stored
    }

    pub(in crate::edit) const fn peak(self) -> NonZeroU32 {
        self.peak
    }

    pub(in crate::edit) const fn final_count(self) -> NonZeroU32 {
        self.final_count
    }
}

#[derive(Debug)]
pub(in crate::edit) enum V2ReferenceCountError {
    Header(Error),
    HeaderCount(HeaderCountError),
    Overflow {
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        stored: u32,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        increment: u32,
    },
    Underflow {
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        peak: u32,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "inspected by unit tests in this crate")
        )]
        decrement: u32,
    },
    ZeroStoredCount,
}

impl From<Error> for V2ReferenceCountError {
    fn from(error: Error) -> Self {
        Self::Header(error)
    }
}

impl From<HeaderCountError> for V2ReferenceCountError {
    fn from(error: HeaderCountError) -> Self {
        Self::HeaderCount(error)
    }
}

impl From<V2ReferenceCountError> for Error {
    fn from(error: V2ReferenceCountError) -> Self {
        match error {
            V2ReferenceCountError::Header(error) => error,
            V2ReferenceCountError::HeaderCount(HeaderCountError::Ambiguous) => {
                Self::EditUnsupported("object header has repeated reference-count messages")
            }
            V2ReferenceCountError::HeaderCount(HeaderCountError::Unsupported(_)) => {
                Self::EditUnsupported("object header has an unsupported reference-count message")
            }
            V2ReferenceCountError::HeaderCount(HeaderCountError::Framing(error)) => error.into(),
            V2ReferenceCountError::Overflow { .. } => {
                Self::EditUnsupported("the planned reference count does not fit its stored field")
            }
            V2ReferenceCountError::Underflow { .. } => {
                Self::EditUnsupported("the planned reference count drops below one")
            }
            V2ReferenceCountError::ZeroStoredCount => {
                Self::EditUnsupported("object header has a zero stored reference count")
            }
        }
    }
}

enum VirtualChunks {
    AfterContinuationSwitch(PostSplitChunkZeroState),
    Exact(Vec<OhChunk>),
}

#[derive(Debug)]
enum PlannedRevisionStage {
    DeferredAfterContinuationSwitch {
        stage: SwitchStage,
        region: OhRegion,
    },
    Ready {
        stage: SwitchStage,
        prepared: PreparedV2HeaderUpdate,
    },
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
