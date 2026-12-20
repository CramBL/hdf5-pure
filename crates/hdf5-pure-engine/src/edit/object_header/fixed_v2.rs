//! Fixed-header version 2 object-header update planning and anchor-switch encoding.

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LengthWidth;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::ObjectHeaderAnchor;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderContinuationChunk;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::UintWidth;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::FreeClass;
use hdf5_pure_space::__private::ReservationRequest;
use hdf5_pure_space::__private::SessionSpace;

use super::in_place::{self, InPlaceOutcome};
use super::{MIN_CONTINUATION_CHUNK_LEN, OhChunk, OhChunkKind, OhRegion, TimestampUpdate};
use crate::edit::WriteEngine;
use crate::edit::commit::fixed_header::{
    FixedHeaderPhaseOne, FixedHeaderSwitches, LiveWrite, SwitchStage,
};
use crate::error::{Error, FormatError};

/// Policy for retaining a message in chunk 0 across an anchor switch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::edit) enum AnchorRetention {
    FirstMessage(MessageType),
    #[default]
    None,
}

#[derive(Debug)]
pub(in crate::edit) enum V2HeaderUpdatePlan {
    Ready(PreparedV2HeaderUpdate),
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
        minimum_anchor_len: u64,
    },
}

impl V2HeaderUpdatePlan {
    pub(in crate::edit) fn plan(
        existing_chunks: &[OhChunk],
        updated_messages: &OhRegion,
        retention: AnchorRetention,
        timestamp_update: TimestampUpdate,
    ) -> Result<Self, Error> {
        let root = require_valid_existing_chunks(existing_chunks, updated_messages)?;
        let widths = updated_messages.widths();
        let old_prefix = root.props();
        let new_prefix = timestamp_update.update_prefix(old_prefix);
        let scanned = scan_updated_messages(updated_messages, retention)?;

        if existing_chunks.len() == 1
            && root.span.within_single_physical_sector()
            && !chunk_has_continuation(root)?
            && let InPlaceOutcome::Encoded(write) = in_place::encode_uncontinued_block_in_place(
                root.span,
                OhChunkKind::Root,
                new_prefix,
                widths,
                &scanned.non_nil,
            )?
        {
            return Ok(Self::Ready(PreparedV2HeaderUpdate::InPlace(write)));
        }

        let previous_root = root.root_chunk()?;
        let previous_size_width = previous_root.prefix().size_width();
        let retained_len = scanned.retained_range.as_ref().map(Range::len);
        let anchor_sizing = choose_anchor_layout(
            root.span,
            new_prefix,
            widths,
            previous_size_width,
            retained_len,
        )?;

        if let Some(prepared) = try_body_in_place(
            existing_chunks,
            previous_root,
            new_prefix,
            widths,
            &scanned,
            retention,
            &anchor_sizing,
        )? {
            return Ok(Self::Ready(prepared));
        }

        let layout = match anchor_sizing {
            AnchorSizing::Undersized { minimum_anchor_len } => {
                return Ok(Self::UndersizedFirstBlock {
                    span: root.span,
                    minimum_anchor_len,
                });
            }
            AnchorSizing::Sized(layout) => layout,
        };

        let (retained_bytes, body_bytes) = if layout.keep_retained {
            scanned.split_retained()
        } else {
            (Vec::new(), scanned.non_nil.into_owned())
        };
        let body_chunk_ranges = partition_body_chunks(new_prefix.layout, widths, &body_bytes)?;

        let superseded_continuations = existing_chunks[1..]
            .iter()
            .map(|chunk| chunk.span)
            .collect();

        Ok(Self::Ready(PreparedV2HeaderUpdate::AnchorSwitch(
            V2AnchorSwitchPlan {
                root_span: root.span,
                anchor_span: layout.anchor_span,
                previous_root_bytes: root.raw_bytes().to_vec(),
                new_prefix,
                widths,
                anchor_size_width: layout.size_width,
                retained_bytes,
                body_bytes,
                body_chunk_ranges,
                reclaimed_tail: layout.reclaimed_tail,
                superseded_continuations,
            },
        )))
    }
}

#[derive(Debug)]
pub(in crate::edit) enum PreparedV2HeaderUpdate {
    AnchorSwitch(V2AnchorSwitchPlan),
    BodyAndTimestampInPlace {
        body: LiveWrite,
        root_timestamp: LiveWrite,
    },
    InPlace(LiveWrite),
}

impl PreparedV2HeaderUpdate {
    pub(in crate::edit) fn write_phase_one(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
    ) -> Result<V2HeaderUpdateOutput, Error> {
        match self {
            Self::InPlace(write) => Ok(V2HeaderUpdateOutput {
                live_write: Some(write),
                root_timestamp_write: None,
                freed: Vec::new(),
            }),
            Self::BodyAndTimestampInPlace {
                body,
                root_timestamp,
            } => Ok(V2HeaderUpdateOutput {
                live_write: Some(body),
                root_timestamp_write: Some(root_timestamp),
                freed: Vec::new(),
            }),
            Self::AnchorSwitch(plan) => plan.write_body_and_encode_switch(phase_one.engine_mut()),
        }
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn write_phase_one_with_chunks(
        self,
        phase_one: &mut FixedHeaderPhaseOne<'_>,
        existing_chunks: Vec<OhChunk>,
    ) -> Result<(V2HeaderUpdateOutput, Vec<OhChunk>), Error> {
        match self {
            Self::InPlace(write) => {
                let next_chunks = apply_in_place_to_chunks(existing_chunks, &write)?;
                Ok((
                    V2HeaderUpdateOutput {
                        live_write: Some(write),
                        root_timestamp_write: None,
                        freed: Vec::new(),
                    },
                    next_chunks,
                ))
            }
            Self::BodyAndTimestampInPlace {
                body,
                root_timestamp,
            } => {
                let next_chunks =
                    apply_body_and_timestamp_to_chunks(existing_chunks, &body, &root_timestamp)?;
                Ok((
                    V2HeaderUpdateOutput {
                        live_write: Some(body),
                        root_timestamp_write: Some(root_timestamp),
                        freed: Vec::new(),
                    },
                    next_chunks,
                ))
            }
            Self::AnchorSwitch(plan) => {
                plan.write_body_and_encode_switch_with_chunks(phase_one.engine_mut())
            }
        }
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn advance_in_place_chunks(
        &self,
        existing_chunks: Vec<OhChunk>,
    ) -> Result<Result<Vec<OhChunk>, PostAnchorState>, Error> {
        match self {
            Self::InPlace(write) => Ok(Ok(apply_in_place_to_chunks(existing_chunks, write)?)),
            Self::BodyAndTimestampInPlace {
                body,
                root_timestamp,
            } => Ok(Ok(apply_body_and_timestamp_to_chunks(
                existing_chunks,
                body,
                root_timestamp,
            )?)),
            Self::AnchorSwitch(plan) => Ok(Err(plan.post_anchor_state())),
        }
    }

    #[cfg(test)]
    pub(in crate::edit) fn is_in_place(&self) -> bool {
        matches!(
            self,
            Self::InPlace(_) | Self::BodyAndTimestampInPlace { .. }
        )
    }
}

#[derive(Debug)]
pub(in crate::edit) struct V2AnchorSwitchPlan {
    root_span: FileRange,
    anchor_span: FileRange,
    previous_root_bytes: Vec<u8>,
    new_prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    anchor_size_width: Option<UintWidth>,
    retained_bytes: Vec<u8>,
    body_bytes: Vec<u8>,
    body_chunk_ranges: Vec<Range<usize>>,
    reclaimed_tail: Option<FileRange>,
    superseded_continuations: Vec<FileRange>,
}

impl V2AnchorSwitchPlan {
    #[cfg(test)]
    pub(in crate::edit) fn anchor_span(&self) -> FileRange {
        self.anchor_span
    }

    pub(in crate::edit) fn reclaimed_tail(&self) -> Option<FileRange> {
        self.reclaimed_tail
    }

    pub(in crate::edit) fn superseded_continuations(&self) -> &[FileRange] {
        &self.superseded_continuations
    }

    #[cfg(test)]
    pub(in crate::edit) fn retains_anchor_message(&self) -> bool {
        !self.retained_bytes.is_empty()
    }

    #[cfg(test)]
    pub(in crate::edit) fn body_chunk_count(&self) -> usize {
        self.body_chunk_ranges.len()
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn post_anchor_state(&self) -> PostAnchorState {
        PostAnchorState {
            anchor_span: self.anchor_span,
            new_prefix: self.new_prefix,
            widths: self.widths,
        }
    }

    pub(in crate::edit) fn write_body_and_encode_switch(
        self,
        engine: &mut WriteEngine,
    ) -> Result<V2HeaderUpdateOutput, Error> {
        self.write_body_and_encode_switch_inner(engine, false)
            .map(|(output, _)| output)
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn write_body_and_encode_switch_with_chunks(
        self,
        engine: &mut WriteEngine,
    ) -> Result<(V2HeaderUpdateOutput, Vec<OhChunk>), Error> {
        let (output, next_chunks) = self.write_body_and_encode_switch_inner(engine, true)?;
        let chunks = next_chunks.ok_or_else(|| {
            FormatError::Internal("anchor switch did not return post-switch chunks".into())
        })?;
        Ok((output, chunks))
    }

    fn write_body_and_encode_switch_inner(
        self,
        engine: &mut WriteEngine,
        retain_chunks: bool,
    ) -> Result<(V2HeaderUpdateOutput, Option<Vec<OhChunk>>), Error> {
        let base_address = engine.context.superblock().base_address();
        let addresses = engine.context.address_map();
        let cont_record_len =
            ObjectHeaderContinuation::record_len(self.new_prefix.layout, self.widths).to_u64();

        let mut next_continuation: Option<ObjectHeaderContinuation> = None;
        let mut placed_body_chunks =
            retain_chunks.then(|| Vec::with_capacity(self.body_chunk_ranges.len()));
        for range in self.body_chunk_ranges.iter().rev() {
            let slice = &self.body_bytes[range.clone()];
            let encoded = match next_continuation {
                None => {
                    ObjectHeaderContinuationChunk::new(self.new_prefix.layout, self.widths, slice)?
                        .to_bytes()?
                }
                Some(next) => {
                    let chunk_len = MIN_CONTINUATION_CHUNK_LEN
                        .checked_add(slice.len().to_u64())
                        .and_then(|len| len.checked_add(cont_record_len))
                        .ok_or_else(|| FormatError::OffsetOverflow {
                            offset: MIN_CONTINUATION_CHUNK_LEN,
                            length: slice.len().to_u64(),
                        })?;
                    ObjectHeaderContinuationChunk::with_continuation(
                        self.new_prefix.layout,
                        self.widths,
                        chunk_len,
                        slice,
                        next,
                    )?
                    .to_bytes()?
                }
            };
            let encoded_len = encoded.len().to_u64();
            let size = NonZeroByteLength::new(encoded_len).ok_or_else(|| {
                FormatError::Internal("an object header continuation chunk is empty".into())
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
            if let Some(body_chunks) = &mut placed_body_chunks {
                let span = FileRange::new(physical, encoded_len)?;
                body_chunks.push(OhChunk::from_continuation_bytes(
                    span,
                    encoded,
                    self.new_prefix,
                )?);
            }
        }

        let first_continuation = next_continuation.ok_or_else(|| {
            FormatError::Internal("an anchor switch requires at least one body chunk".into())
        })?;
        let anchor = match self.anchor_size_width {
            Some(size_width) => ObjectHeaderAnchor::new(
                self.new_prefix,
                self.widths,
                size_width,
                self.anchor_span.length(),
                &self.retained_bytes,
                first_continuation,
            )?,
            None => ObjectHeaderAnchor::with_smallest_size_width(
                self.new_prefix,
                self.widths,
                self.anchor_span.length(),
                &self.retained_bytes,
                first_continuation,
            )?,
        };

        let (previous_root, _) = ObjectHeaderRootChunk::parse_prefix(&self.previous_root_bytes)?;
        let mut encoded_anchor = vec![0u8; anchor.encoded_len()];
        let switch = anchor.encode_switch_into(previous_root, &mut encoded_anchor)?;
        let live_write = if switch.is_empty() {
            None
        } else {
            let switch_range =
                ObjectHeaderAnchor::switch_physical_range(self.root_span.start(), switch.clone())?;
            Some(LiveWrite::new(
                switch_range.start(),
                encoded_anchor[switch].to_vec(),
            )?)
        };

        let next_chunks = match placed_body_chunks {
            Some(mut body_chunks) => {
                body_chunks.reverse();
                let root_chunk = OhChunk::from_root_bytes(self.anchor_span, encoded_anchor)?;
                let mut chunks = Vec::with_capacity(1 + body_chunks.len());
                chunks.push(root_chunk);
                chunks.extend(body_chunks);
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

        Ok((
            V2HeaderUpdateOutput {
                live_write,
                root_timestamp_write: None,
                freed,
            },
            next_chunks,
        ))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::edit) struct V2HeaderUpdateOutput {
    pub(in crate::edit) live_write: Option<LiveWrite>,
    pub(in crate::edit) root_timestamp_write: Option<LiveWrite>,
    pub(in crate::edit) freed: Vec<(FileRange, FreeClass)>,
}

impl V2HeaderUpdateOutput {
    #[cfg(test)]
    pub(in crate::edit) fn into_switches(self, stage: SwitchStage) -> FixedHeaderSwitches {
        let mut switches = FixedHeaderSwitches::default();
        self.extend_switches(stage, &mut switches);
        switches
    }

    pub(in crate::edit) fn extend_switches(
        self,
        stage: SwitchStage,
        switches: &mut FixedHeaderSwitches,
    ) {
        switches.push_stage_writes(stage, self.live_write, self.root_timestamp_write);
        switches.freed.extend(self.freed);
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by unit tests in this crate")
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) struct PostAnchorState {
    anchor_span: FileRange,
    new_prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
}

impl PostAnchorState {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn validate_stage(
        self,
        updated_messages: &OhRegion,
        retention: AnchorRetention,
    ) -> Result<(), Error> {
        if updated_messages.layout() != self.new_prefix.layout {
            return Err(FormatError::Internal(
                "updated messages do not match the object header record layout".into(),
            )
            .into());
        }
        let scanned = scan_updated_messages(updated_messages, retention)?;
        let retained_len = scanned.retained_range.as_ref().map(Range::len);
        let layout = match choose_anchor_layout(
            self.anchor_span,
            self.new_prefix,
            self.widths,
            UintWidth::One,
            retained_len,
        )? {
            AnchorSizing::Sized(layout) => layout,
            AnchorSizing::Undersized { .. } => {
                return Err(FormatError::Internal(
                    "an already-sized anchor unexpectedly became undersized".into(),
                )
                .into());
            }
        };
        let (_, body_bytes) = if layout.keep_retained {
            scanned.split_retained()
        } else {
            (Vec::new(), scanned.non_nil.into_owned())
        };
        let _ = partition_body_chunks(self.new_prefix.layout, self.widths, &body_bytes)?;
        Ok(())
    }
}

struct ScannedMessages<'a> {
    non_nil: Cow<'a, [u8]>,
    retained_range: Option<Range<usize>>,
}

impl ScannedMessages<'_> {
    fn retained_slice(&self) -> Option<&[u8]> {
        self.retained_range
            .as_ref()
            .map(|range| &self.non_nil[range.clone()])
    }

    fn body_without_retained(&self) -> Vec<u8> {
        let Some(range) = &self.retained_range else {
            return self.non_nil.to_vec();
        };
        let mut out = Vec::with_capacity(self.non_nil.len() - range.len());
        out.extend_from_slice(&self.non_nil[..range.start]);
        out.extend_from_slice(&self.non_nil[range.end..]);
        out
    }

    fn split_retained(self) -> (Vec<u8>, Vec<u8>) {
        let Some(range) = self.retained_range else {
            return (Vec::new(), self.non_nil.into_owned());
        };
        let retained = self.non_nil[range.clone()].to_vec();
        let mut body = Vec::with_capacity(self.non_nil.len() - range.len());
        body.extend_from_slice(&self.non_nil[..range.start]);
        body.extend_from_slice(&self.non_nil[range.end..]);
        (retained, body)
    }
}

enum AnchorSizing {
    Sized(AnchorLayout),
    Undersized { minimum_anchor_len: u64 },
}

struct AnchorLayout {
    anchor_span: FileRange,
    size_width: Option<UintWidth>,
    keep_retained: bool,
    reclaimed_tail: Option<FileRange>,
}

fn require_valid_existing_chunks<'a>(
    existing_chunks: &'a [OhChunk],
    updated_messages: &OhRegion,
) -> Result<&'a OhChunk, Error> {
    let Some((root, continuations)) = existing_chunks.split_first() else {
        return Err(FormatError::Internal("object header has no root chunk".into()).into());
    };
    if root.kind() != OhChunkKind::Root || root.span.length() == 0 {
        return Err(
            FormatError::Internal("first object header chunk must be a root chunk".into()).into(),
        );
    }
    if updated_messages.layout() != root.layout() {
        return Err(FormatError::Internal(
            "updated messages do not match the object header record layout".into(),
        )
        .into());
    }
    for chunk in continuations {
        if chunk.kind() != OhChunkKind::Continuation
            || chunk.span.length() == 0
            || chunk.props() != root.props()
        {
            return Err(FormatError::Internal(
                "object header continuation chunk metadata does not match chunk 0".into(),
            )
            .into());
        }
    }
    require_disjoint_chunks(existing_chunks)?;
    Ok(root)
}

fn require_disjoint_chunks(chunks: &[OhChunk]) -> Result<(), Error> {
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

fn scan_updated_messages<'a>(
    updated_messages: &'a OhRegion,
    retention: AnchorRetention,
) -> Result<ScannedMessages<'a>, Error> {
    let target = match retention {
        AnchorRetention::FirstMessage(msg_type) => Some(msg_type),
        AnchorRetention::None => None,
    };
    let mut filtered: Option<Vec<u8>> = None;
    let mut retained_range: Option<Range<usize>> = None;
    let mut position = 0;
    while let Some(record) = updated_messages.next_record(position)? {
        let range = record.range();
        position = range.end;
        if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
            return Err(FormatError::Internal(
                "an object-header update requires flattened message records".into(),
            )
            .into());
        }
        if record.msg_type() == MessageType::NIL {
            if filtered.is_none() {
                filtered = Some(updated_messages[..range.start].to_vec());
            }
            continue;
        }
        let out_start = filtered.as_ref().map_or(range.start, Vec::len);
        if let Some(out) = &mut filtered {
            out.extend_from_slice(&updated_messages[range.clone()]);
        }
        let out_end = out_start + range.len();
        if retained_range.is_none() && target == Some(record.msg_type()) {
            retained_range = Some(out_start..out_end);
        }
    }
    let non_nil = match filtered {
        Some(owned) => Cow::Owned(owned),
        None => Cow::Borrowed(&updated_messages[..position]),
    };
    Ok(ScannedMessages {
        non_nil,
        retained_range,
    })
}

fn try_body_in_place(
    existing_chunks: &[OhChunk],
    previous_root: ObjectHeaderRootChunk<'_>,
    new_prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    scanned: &ScannedMessages<'_>,
    retention: AnchorRetention,
    anchor_sizing: &AnchorSizing,
) -> Result<Option<PreparedV2HeaderUpdate>, Error> {
    let [root, body] = existing_chunks else {
        return Ok(None);
    };
    let old_prefix = previous_root.prefix().prefix();
    let updated_times = if new_prefix == old_prefix {
        None
    } else if prefix_differs_only_in_times(old_prefix, new_prefix)
        && root.span.within_single_physical_sector()
    {
        new_prefix.times
    } else {
        return Ok(None);
    };
    if !body.span.within_single_physical_sector() || chunk_has_continuation(body)? {
        return Ok(None);
    }

    let (existing_root_records, existing_root_has_target) =
        extract_root_non_continuation_records(root, retention)?;
    let anchor_wants_retained = matches!(
        anchor_sizing,
        AnchorSizing::Sized(AnchorLayout {
            keep_retained: true,
            ..
        })
    );

    let remaining_body: Cow<'_, [u8]> = if anchor_wants_retained {
        let Some(retained_slice) = scanned.retained_slice() else {
            return Ok(None);
        };
        if existing_root_records.as_slice() == retained_slice {
            Cow::Owned(scanned.body_without_retained())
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

    let body_write = match in_place::encode_uncontinued_block_in_place(
        body.span,
        OhChunkKind::Continuation,
        body.props(),
        widths,
        &remaining_body,
    )? {
        InPlaceOutcome::Encoded(write) => write,
        InPlaceOutcome::Declined(_) => return Ok(None),
    };

    let Some(times) = updated_times else {
        return Ok(Some(PreparedV2HeaderUpdate::InPlace(body_write)));
    };
    let root_bytes = previous_root.encode_with_times(times)?;
    if root_bytes.len().to_u64() != root.span.length() {
        return Err(FormatError::Internal(
            "timestamp-only object header encoding changed chunk 0 length".into(),
        )
        .into());
    }
    let root_timestamp = LiveWrite::new(root.span.start(), root_bytes)?;
    Ok(Some(PreparedV2HeaderUpdate::BodyAndTimestampInPlace {
        body: body_write,
        root_timestamp,
    }))
}

fn prefix_differs_only_in_times(
    old_prefix: ObjectHeaderPrefix,
    new_prefix: ObjectHeaderPrefix,
) -> bool {
    old_prefix.times.is_some()
        && new_prefix.times.is_some()
        && new_prefix != old_prefix
        && ObjectHeaderPrefix {
            times: old_prefix.times,
            ..new_prefix
        } == old_prefix
}

fn chunk_has_continuation(chunk: &OhChunk) -> Result<bool, Error> {
    let (_, mut position) = chunk.message_region();
    while let Some(record) = chunk.next_record(position)? {
        position = record.range().end;
        if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
            return Ok(true);
        }
    }
    Ok(false)
}

fn extract_root_non_continuation_records(
    root: &OhChunk,
    retention: AnchorRetention,
) -> Result<(Vec<u8>, bool), Error> {
    let target = match retention {
        AnchorRetention::FirstMessage(msg_type) => Some(msg_type),
        AnchorRetention::None => None,
    };
    let (region, mut position) = root.message_region();
    let mut records = Vec::new();
    let mut has_target = false;
    while let Some(record) = root.next_record(position)? {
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

fn choose_anchor_layout(
    root_span: FileRange,
    new_prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    previous_size_width: UintWidth,
    candidate_retained_len: Option<usize>,
) -> Result<AnchorSizing, FormatError> {
    let old_len = root_span.length();
    let min_empty_len = ObjectHeaderAnchor::minimum_chunk_len(new_prefix, widths, 0)?.to_u64();
    if old_len < min_empty_len {
        return Ok(AnchorSizing::Undersized {
            minimum_anchor_len: min_empty_len,
        });
    }

    let min_retained_len = candidate_retained_len
        .map(|len| ObjectHeaderAnchor::minimum_chunk_len(new_prefix, widths, len))
        .transpose()?
        .map(Narrow::to_u64);
    let sector_remaining = PHYSICAL_SECTOR_SIZE - (root_span.start().get() % PHYSICAL_SECTOR_SIZE);

    if old_len <= sector_remaining {
        return Ok(AnchorSizing::Sized(keep_root_span_layout(
            root_span,
            new_prefix,
            widths,
            previous_size_width,
            candidate_retained_len,
            min_retained_len,
        )?));
    }

    if min_empty_len <= sector_remaining {
        let (keep_retained, anchor_len) = match min_retained_len {
            Some(min_ret) if min_ret <= sector_remaining => (true, min_ret),
            _ => (false, min_empty_len),
        };
        return Ok(AnchorSizing::Sized(shrunk_anchor_layout(
            root_span,
            anchor_len,
            keep_retained,
        )?));
    }

    if old_len <= PHYSICAL_SECTOR_SIZE {
        return Ok(AnchorSizing::Sized(keep_root_span_layout(
            root_span,
            new_prefix,
            widths,
            previous_size_width,
            candidate_retained_len,
            min_retained_len,
        )?));
    }

    let (keep_retained, anchor_len) = match min_retained_len {
        Some(min_ret) if min_ret <= PHYSICAL_SECTOR_SIZE => (true, min_ret),
        _ => (false, min_empty_len),
    };
    Ok(AnchorSizing::Sized(shrunk_anchor_layout(
        root_span,
        anchor_len,
        keep_retained,
    )?))
}

fn keep_root_span_layout(
    root_span: FileRange,
    new_prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    previous_size_width: UintWidth,
    candidate_retained_len: Option<usize>,
    min_retained_len: Option<u64>,
) -> Result<AnchorLayout, FormatError> {
    let old_len = root_span.length();
    let keep_retained = min_retained_len.is_some_and(|min_ret| min_ret <= old_len);
    let retained_len = if keep_retained {
        candidate_retained_len.unwrap_or(0)
    } else {
        0
    };
    let size_width = preserve_size_width(
        new_prefix,
        widths,
        previous_size_width,
        old_len,
        retained_len,
    )?;
    Ok(AnchorLayout {
        anchor_span: root_span,
        size_width,
        keep_retained,
        reclaimed_tail: None,
    })
}

fn shrunk_anchor_layout(
    root_span: FileRange,
    anchor_len: u64,
    keep_retained: bool,
) -> Result<AnchorLayout, FormatError> {
    let anchor_span = FileRange::new(root_span.start(), anchor_len)?;
    let tail_len = root_span.length() - anchor_len;
    let reclaimed_tail = (tail_len > 0)
        .then(|| FileRange::new(anchor_span.end(), tail_len))
        .transpose()?;
    Ok(AnchorLayout {
        anchor_span,
        size_width: None,
        keep_retained,
        reclaimed_tail,
    })
}

fn preserve_size_width(
    prefix: ObjectHeaderPrefix,
    widths: FormatWidths,
    previous_size_width: UintWidth,
    chunk_len: u64,
    retained_len: usize,
) -> Result<Option<UintWidth>, FormatError> {
    let Some(min_len) = ObjectHeaderAnchor::minimum_chunk_len_with_size_width(
        prefix,
        widths,
        previous_size_width,
        retained_len,
    )?
    else {
        return Ok(None);
    };
    if chunk_len < min_len.to_u64() {
        return Ok(None);
    }
    let extra_over_min = chunk_len - min_len.to_u64();
    let occupied = retained_len + ObjectHeaderContinuation::record_len(prefix.layout, widths);
    let Some(chunk0_size) = occupied.to_u64().checked_add(extra_over_min) else {
        return Ok(None);
    };
    let max_for_width = u64::MAX >> (64 - 8 * previous_size_width.get());
    Ok((chunk0_size <= max_for_width).then_some(previous_size_width))
}

fn partition_body_chunks(
    layout: MessageRecordLayout,
    widths: FormatWidths,
    body_bytes: &[u8],
) -> Result<Vec<Range<usize>>, Error> {
    let max_chunk_len = length_width_max(widths.lengths);
    let single_len = MIN_CONTINUATION_CHUNK_LEN
        .checked_add(body_bytes.len().to_u64())
        .ok_or_else(|| FormatError::OffsetOverflow {
            offset: MIN_CONTINUATION_CHUNK_LEN,
            length: body_bytes.len().to_u64(),
        })?;
    if single_len <= max_chunk_len {
        return Ok(core::iter::once(0..body_bytes.len()).collect());
    }

    let cont_record_len = ObjectHeaderContinuation::record_len(layout, widths).to_u64();
    let max_terminal_payload = max_chunk_len - MIN_CONTINUATION_CHUNK_LEN;
    let max_continued_payload = max_chunk_len
        .checked_sub(MIN_CONTINUATION_CHUNK_LEN + cont_record_len)
        .ok_or(FormatError::LengthTooLarge {
            length: MIN_CONTINUATION_CHUNK_LEN + cont_record_len,
            length_size: widths.lengths.get(),
        })?;

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < body_bytes.len() {
        let remaining = (body_bytes.len() - start).to_u64();
        if remaining <= max_terminal_payload {
            chunks.push(start..body_bytes.len());
            break;
        }
        let mut end = start;
        while let Some(record) = layout
            .next_message(body_bytes, end)
            .map_err(super::record_error)?
        {
            let next_end = record.range().end;
            if (next_end - start).to_u64() > max_continued_payload {
                break;
            }
            end = next_end;
        }
        if end == start {
            let record_len = layout
                .next_message(body_bytes, start)
                .map_err(super::record_error)?
                .map_or(0, |record| record.range().len().to_u64());
            return Err(FormatError::LengthTooLarge {
                length: MIN_CONTINUATION_CHUNK_LEN + cont_record_len + record_len,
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

fn classify_reclaimed_root_tail(
    space: &SessionSpace,
    root_stored: RelativeAddress,
    root_len: u64,
    tail_stored: RelativeAddress,
    tail_len: u64,
) -> Result<FreeClass, FormatError> {
    if let Some(page_size) = space.page_size() {
        let tail_last = tail_stored
            .get()
            .checked_add(tail_len.saturating_sub(1))
            .ok_or(FormatError::OffsetOverflow {
                offset: tail_stored.get(),
                length: tail_len,
            })?;
        if tail_stored.get() / page_size.get() != tail_last / page_size.get() {
            return Ok(FreeClass::Dead);
        }
    }
    Ok(space.object_header_free_class(root_stored, ByteLength::new(root_len)))
}

const fn length_width_max(width: LengthWidth) -> u64 {
    match width {
        LengthWidth::Two => u16::MAX as u64,
        LengthWidth::Four => u32::MAX as u64,
        LengthWidth::Eight => u64::MAX,
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "called by unit tests in this crate")
)]
fn apply_in_place_to_chunks(
    mut chunks: Vec<OhChunk>,
    write: &LiveWrite,
) -> Result<Vec<OhChunk>, Error> {
    match chunks.as_mut_slice() {
        [root] => {
            if write.range() != root.span {
                return Err(FormatError::Internal(
                    "in-place root write does not match chunk 0 span".into(),
                )
                .into());
            }
            *root = OhChunk::from_root_bytes(root.span, write.bytes().to_vec())?;
            Ok(chunks)
        }
        [root, body] => {
            if write.range() != body.span {
                return Err(FormatError::Internal(
                    "in-place continuation write does not match chunk 1 span".into(),
                )
                .into());
            }
            let props = root.props();
            *body = OhChunk::from_continuation_bytes(body.span, write.bytes().to_vec(), props)?;
            Ok(chunks)
        }
        _ => Err(FormatError::Internal(
            "in-place header update requires one or two object header chunks".into(),
        )
        .into()),
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "called by unit tests in this crate")
)]
fn apply_body_and_timestamp_to_chunks(
    mut chunks: Vec<OhChunk>,
    body: &LiveWrite,
    root_timestamp: &LiveWrite,
) -> Result<Vec<OhChunk>, Error> {
    let [root, continuation] = chunks.as_mut_slice() else {
        return Err(FormatError::Internal(
            "body-and-timestamp update requires exactly two object header chunks".into(),
        )
        .into());
    };
    if root_timestamp.range() != root.span || body.range() != continuation.span {
        return Err(FormatError::Internal(
            "body-and-timestamp writes do not match existing object header spans".into(),
        )
        .into());
    }
    let updated_root = OhChunk::from_root_bytes(root.span, root_timestamp.bytes().to_vec())?;
    let updated_props = updated_root.props();
    let updated_body =
        OhChunk::from_continuation_bytes(continuation.span, body.bytes().to_vec(), updated_props)?;
    *root = updated_root;
    *continuation = updated_body;
    Ok(chunks)
}

#[cfg(test)]
mod tests;
