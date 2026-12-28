use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
use hdf5_pure_core::PhysicalAddress;

use crate::convert::Narrow as _;
use crate::error::{FormatError, OBJECT_HEADER_MESSAGE_MAX};
use crate::message_type::MessageType;
use crate::object_header::v2::continuation::MIN_CONTINUATION_CHUNK_LEN;
use crate::object_header::v2::{CHECKSUM_LEN, MessageRecordLayout, ObjectHeaderPrefix};
use crate::width::{self, LengthWidth, UintWidth};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeaderTailSectorPlan {
    kind: TailChunkKind,
    unpadded_messages_len: usize,
    tail_len: usize,
}

impl HeaderTailSectorPlan {
    pub fn root(
        prefix: ObjectHeaderPrefix,
        unpadded_messages_len: usize,
        tail_len: usize,
    ) -> Option<Self> {
        Self::new(TailChunkKind::Root(prefix), unpadded_messages_len, tail_len)
    }

    pub fn continuation(
        layout: MessageRecordLayout,
        unpadded_messages_len: usize,
        tail_len: usize,
    ) -> Option<Self> {
        Self::new(
            TailChunkKind::Continuation(layout),
            unpadded_messages_len,
            tail_len,
        )
    }

    pub const fn max_continuation_nil_padding(
        layout: MessageRecordLayout,
        max_probes: usize,
    ) -> usize {
        match max_probes.checked_sub(1) {
            None | Some(0) => 0,
            Some(increments) => increments
                .saturating_mul(SECTOR_LEN - 1)
                .saturating_add(layout.prefix_len()),
        }
    }

    fn new(kind: TailChunkKind, unpadded_messages_len: usize, tail_len: usize) -> Option<Self> {
        let max_tail = unpadded_messages_len.checked_add(CHECKSUM_LEN)?;
        if tail_len == 0 || tail_len > SECTOR_LEN || tail_len > max_tail {
            return None;
        }
        Some(Self {
            kind,
            unpadded_messages_len,
            tail_len,
        })
    }

    pub fn tail_len(&self) -> usize {
        self.tail_len
    }

    pub fn record_prefix_len(&self) -> usize {
        match self.kind {
            TailChunkKind::Root(prefix) => prefix.layout.prefix_len(),
            TailChunkKind::Continuation(layout) => layout.prefix_len(),
        }
    }

    pub const fn max_total_len(&self, length_width: LengthWidth) -> Option<u64> {
        match self.kind {
            TailChunkKind::Root(_) => None,
            TailChunkKind::Continuation(_) => Some(width::length_width_max(length_width)),
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format helper behind #[doc(hidden)] __private"
    )]
    pub fn total_len(&self, nil_padding_len: usize) -> Result<usize, FormatError> {
        self.check_nil_padding_len(nil_padding_len)?;
        let messages_len = self
            .unpadded_messages_len
            .checked_add(nil_padding_len)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: self.unpadded_messages_len.to_u64(),
                length: nil_padding_len.to_u64(),
            })?;
        let fixed = match self.kind {
            TailChunkKind::Root(prefix) => {
                let width = UintWidth::smallest_for_len(messages_len);
                prefix.prefix_len(width) + CHECKSUM_LEN
            }
            TailChunkKind::Continuation(_) => MIN_CONTINUATION_CHUNK_LEN,
        };
        fixed
            .checked_add(messages_len)
            .ok_or_else(|| FormatError::OffsetOverflow {
                offset: fixed.to_u64(),
                length: messages_len.to_u64(),
            })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format helper behind #[doc(hidden)] __private"
    )]
    pub fn is_tail_within_single_sector(
        &self,
        physical_start: PhysicalAddress,
        nil_padding_len: usize,
    ) -> Result<bool, FormatError> {
        let total = self.total_len(nil_padding_len)?;
        let tail_start = physical_start.checked_add((total - self.tail_len).to_u64())?;
        tail_start.checked_add(self.tail_len.to_u64())?;
        let offset = (tail_start.get() % PHYSICAL_SECTOR_SIZE).to_usize()?;
        Ok(offset + self.tail_len <= SECTOR_LEN)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private format helper behind #[doc(hidden)] __private"
    )]
    pub fn required_nil_padding_at_least(
        &self,
        physical_start: PhysicalAddress,
        min_nil_len: usize,
    ) -> Result<usize, FormatError> {
        let prefix_len = self.record_prefix_len();
        let mut nil_len = if min_nil_len == 0 {
            0
        } else {
            min_nil_len.max(prefix_len)
        };
        for _ in 0..4 {
            let total = self.total_len(nil_len)?;
            let tail_start = physical_start.checked_add((total - self.tail_len).to_u64())?;
            tail_start.checked_add(self.tail_len.to_u64())?;
            let offset = (tail_start.get() % PHYSICAL_SECTOR_SIZE).to_usize()?;
            if offset + self.tail_len <= SECTOR_LEN {
                return Ok(nil_len);
            }
            let delta = SECTOR_LEN - offset;
            let next_nil = nil_len
                .checked_add(delta)
                .ok_or_else(|| FormatError::OffsetOverflow {
                    offset: nil_len.to_u64(),
                    length: delta.to_u64(),
                })?
                .max(prefix_len);
            nil_len = next_nil;
        }
        Err(FormatError::Internal(
            "failed to align object header dataspace tail within one physical sector".into(),
        ))
    }

    fn check_nil_padding_len(&self, nil_padding_len: usize) -> Result<(), FormatError> {
        if nil_padding_len == 0 {
            return Ok(());
        }
        let prefix_len = self.record_prefix_len();
        let body_len = nil_padding_len.checked_sub(prefix_len).ok_or_else(|| {
            FormatError::Internal("NIL padding record length is shorter than its prefix".into())
        })?;
        if body_len > OBJECT_HEADER_MESSAGE_MAX {
            return Err(FormatError::ObjectHeaderMessageTooLarge {
                message_type: MessageType::NIL.to_u16(),
                size: body_len,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TailChunkKind {
    Root(ObjectHeaderPrefix),
    Continuation(MessageRecordLayout),
}

const SECTOR_LEN: usize = 512;
const _: () = assert!(SECTOR_LEN as u64 == PHYSICAL_SECTOR_SIZE);

#[cfg(test)]
mod tests {
    use hdf5_pure_core::__private::PHYSICAL_SECTOR_SIZE;
    use hdf5_pure_core::PhysicalAddress;
    use rstest::rstest;
    use test_util::object_header::v2::HeaderFlags;

    use super::HeaderTailSectorPlan;
    use crate::object_header::v2::{MessageRecordLayout, ObjectHeaderPrefix};
    use crate::width::LengthWidth;

    const TRACKED_PREFIX: ObjectHeaderPrefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::from_header_flags(0x0c),
        times: None,
        attribute_phase_change: None,
    };

    #[test]
    fn header_tail_sector_plan_rejects_zero_oversized_or_overlong_tails() {
        let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
        assert_eq!(HeaderTailSectorPlan::root(prefix, 600, 0), None);
        assert_eq!(HeaderTailSectorPlan::root(prefix, 600, 513), None);
        assert_eq!(HeaderTailSectorPlan::root(prefix, 10, 15), None);
        assert_eq!(
            HeaderTailSectorPlan::continuation(
                MessageRecordLayout::CREATION_ORDER_UNTRACKED,
                10,
                15
            ),
            None
        );
    }

    #[rstest]
    #[case::untracked_rank_one(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 600, 20)]
    #[case::tracked_rank_one(TRACKED_PREFIX, 600, 20)]
    #[case::size_width_boundary_65535(
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        65_530,
        20
    )]
    #[case::maximum_512_byte_tail(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS, 600, 512)]
    #[case::tracked_maximum_512_byte_tail(TRACKED_PREFIX, 600, 512)]
    fn required_nil_padding_places_root_tail_within_single_sector_for_every_phase(
        #[case] prefix: ObjectHeaderPrefix,
        #[case] messages_len: usize,
        #[case] tail_len: usize,
    ) {
        let plan = HeaderTailSectorPlan::root(prefix, messages_len, tail_len).unwrap();
        for phase in 0..PHYSICAL_SECTOR_SIZE {
            let start = PhysicalAddress::new(4_096 + phase);
            let nil_len = plan.required_nil_padding_at_least(start, 0).unwrap();
            assert!(
                nil_len == 0 || nil_len >= prefix.layout.prefix_len(),
                "phase={phase} nil_len={nil_len}"
            );
            assert!(
                plan.is_tail_within_single_sector(start, nil_len).unwrap(),
                "phase={phase} nil_len={nil_len}"
            );
            let total = plan.total_len(nil_len).unwrap();
            let tail_start = start.get() + (total - tail_len) as u64;
            let tail_last = start.get() + total as u64 - 1;
            assert_eq!(
                tail_start / PHYSICAL_SECTOR_SIZE,
                tail_last / PHYSICAL_SECTOR_SIZE,
                "phase={phase} nil_len={nil_len}"
            );
        }
    }

    #[rstest]
    #[case::untracked_continuation(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 600, 20)]
    #[case::tracked_continuation(MessageRecordLayout::from_header_flags(0x04), 600, 20)]
    #[case::continuation_max_tail(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 600, 512)]
    fn required_nil_padding_places_continuation_tail_within_single_sector_for_every_phase(
        #[case] layout: MessageRecordLayout,
        #[case] messages_len: usize,
        #[case] tail_len: usize,
    ) {
        let plan = HeaderTailSectorPlan::continuation(layout, messages_len, tail_len).unwrap();
        for phase in 0..PHYSICAL_SECTOR_SIZE {
            let start = PhysicalAddress::new(8_192 + phase);
            let nil_len = plan.required_nil_padding_at_least(start, 0).unwrap();
            assert!(nil_len == 0 || nil_len >= layout.prefix_len());
            assert!(plan.is_tail_within_single_sector(start, nil_len).unwrap());
        }
    }

    #[test]
    fn required_nil_padding_at_least_respects_minimum_and_never_shrinks() {
        let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
        let plan = HeaderTailSectorPlan::root(prefix, 600, 20).unwrap();
        let start = PhysicalAddress::new(512);
        let nil_len = plan.required_nil_padding_at_least(start, 12).unwrap();
        assert!(nil_len >= 12);
        assert!(plan.is_tail_within_single_sector(start, nil_len).unwrap());
    }

    #[test]
    fn max_total_len_bounds_continuation_plans_by_length_width_and_leaves_root_unbounded() {
        let root = HeaderTailSectorPlan::root(
            ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            600,
            20,
        )
        .unwrap();
        let continuation = HeaderTailSectorPlan::continuation(
            MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            600,
            20,
        )
        .unwrap();
        for (width, expected) in [
            (LengthWidth::Two, u64::from(u16::MAX)),
            (LengthWidth::Four, u64::from(u32::MAX)),
            (LengthWidth::Eight, u64::MAX),
        ] {
            assert_eq!(root.max_total_len(width), None);
            assert_eq!(continuation.max_total_len(width), Some(expected));
        }
    }

    #[rstest]
    #[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED, [0, 0, 515, 1_026, 1_537])]
    #[case::tracked(
        MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0),
        [0, 0, 517, 1_028, 1_539]
    )]
    fn max_continuation_nil_padding_matches_worst_case_probe_increments(
        #[case] layout: MessageRecordLayout,
        #[case] expected_by_probes: [usize; 5],
    ) {
        for (probes, &expected) in expected_by_probes.iter().enumerate() {
            assert_eq!(
                HeaderTailSectorPlan::max_continuation_nil_padding(layout, probes),
                expected
            );
        }

        let plan = HeaderTailSectorPlan::continuation(layout, 600, 512).unwrap();
        let mut worst_nil = 0usize;
        for step in 0..3 {
            let mut step_max = worst_nil;
            for phase in 0..PHYSICAL_SECTOR_SIZE {
                let start = PhysicalAddress::new(8_192 + phase);
                let next = plan
                    .required_nil_padding_at_least(start, worst_nil)
                    .unwrap();
                step_max = step_max.max(next);
            }
            worst_nil = step_max;
            assert_eq!(
                worst_nil,
                HeaderTailSectorPlan::max_continuation_nil_padding(layout, step + 2)
            );
        }
    }
}
