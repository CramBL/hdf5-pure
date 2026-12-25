//! Simulates power loss with write reordering and 512-byte torn writes over a [`Recording`].
//!
//! [`PowerLossTrace::parse`] splits recorded writes across [`SECTOR_SIZE`]-byte boundaries into
//! [`AtomicUnit`]s partitioned by synchronization barriers. [`PowerLossTrace::for_each_state`]
//! enumerates or samples reordered and torn file images per [`SyncEpoch`].

use alloc::collections::BTreeSet;
use core::error::Error as CoreError;
use core::fmt;
use core::ops::Range;

use crate::disk_log::DiskOp;
use crate::disk_log::IoEvent;
use crate::disk_log::IoOutcome;
use crate::disk_log::Recording;
use crate::disk_log::Synchronization;

/// Configuration for enumerating or sampling power-loss states within an epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerLossConfig {
    exhaustive_unit_limit: usize,
    sampled_subsets: usize,
    max_pairwise: usize,
    seed: u64,
}

impl PowerLossConfig {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            exhaustive_unit_limit: DEFAULT_EXHAUSTIVE_UNIT_LIMIT,
            sampled_subsets: DEFAULT_SAMPLED_SUBSETS,
            max_pairwise: DEFAULT_MAX_PAIRWISE,
            seed: DEFAULT_SEED,
        }
    }

    #[must_use]
    pub const fn with_exhaustive_unit_limit(mut self, limit: usize) -> Self {
        self.exhaustive_unit_limit = limit;
        self
    }

    #[must_use]
    pub const fn with_sampled_subsets(mut self, count: usize) -> Self {
        self.sampled_subsets = count;
        self
    }

    #[must_use]
    pub const fn with_max_pairwise(mut self, count: usize) -> Self {
        self.max_pairwise = count;
        self
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub const fn exhaustive_unit_limit(&self) -> usize {
        self.exhaustive_unit_limit
    }

    #[must_use]
    pub const fn sampled_subsets(&self) -> usize {
        self.sampled_subsets
    }

    #[must_use]
    pub const fn max_pairwise(&self) -> usize {
        self.max_pairwise
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
}

impl Default for PowerLossConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// A [`Recording`] partitioned into synchronization epochs for power-loss replay.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PowerLossTrace {
    base: Vec<u8>,
    epochs: Vec<SyncEpoch>,
    final_image: Vec<u8>,
}

impl PowerLossTrace {
    /// Partitions `recording` into synchronization epochs starting from `base`.
    ///
    /// # Errors
    ///
    /// Returns a [`PowerLossTraceError`] if the events do not refer to each operation exactly once,
    /// or an operation is an empty write or reaches past [`usize::MAX`] bytes.
    pub fn parse(base: Vec<u8>, recording: &Recording) -> Result<Self, PowerLossTraceError> {
        let mut seen = vec![false; recording.operations.len()];
        let mut durable_image = base.clone();
        let mut epochs = Vec::new();
        let mut pending: Vec<PendingOp<'_>> = Vec::new();
        let mut has_new_ops = false;

        for (event_index, event) in recording.events.iter().enumerate() {
            match event {
                IoEvent::Write {
                    operation: Some(operation_index),
                    ..
                }
                | IoEvent::Resize {
                    operation: Some(operation_index),
                    ..
                } => {
                    let operation = recording.operations.get(*operation_index).ok_or(
                        PowerLossTraceError::InvalidOperationIndex {
                            event: event_index,
                            operation: *operation_index,
                            operation_count: recording.operations.len(),
                        },
                    )?;
                    if seen[*operation_index] {
                        return Err(PowerLossTraceError::DuplicateOperationReference {
                            event: event_index,
                            operation: *operation_index,
                        });
                    }
                    seen[*operation_index] = true;
                    require_operation_in_bounds(operation)?;
                    if matches!(operation, DiskOp::Write { bytes, .. } if bytes.is_empty()) {
                        return Err(PowerLossTraceError::EmptyWrite {
                            event: event_index,
                            operation: *operation_index,
                        });
                    }
                    pending.push(PendingOp {
                        operation_index: *operation_index,
                        operation,
                    });
                    has_new_ops = true;
                }
                IoEvent::Synchronize {
                    kind,
                    outcome: IoOutcome::Succeeded,
                } => match kind {
                    Synchronization::All => {
                        if !pending.is_empty() {
                            let epoch = build_epoch(
                                epochs.len(),
                                Some(Synchronization::All),
                                Some(event_index),
                                durable_image.len(),
                                &pending,
                                0,
                            );
                            epoch.advance_durable_base(&mut durable_image);
                            epochs.push(epoch);
                            pending.clear();
                            has_new_ops = false;
                        }
                    }
                    Synchronization::Data => {
                        if has_new_ops {
                            let prefix_op_end = data_barrier_prefix_op_end(&pending);
                            let epoch = build_epoch(
                                epochs.len(),
                                Some(Synchronization::Data),
                                Some(event_index),
                                durable_image.len(),
                                &pending,
                                prefix_op_end,
                            );
                            epoch.advance_durable_base(&mut durable_image);
                            epochs.push(epoch);
                            pending = pending[prefix_op_end..]
                                .iter()
                                .copied()
                                .filter(|entry| matches!(entry.operation, DiskOp::SetLen(_)))
                                .collect();
                            has_new_ops = false;
                        }
                    }
                },
                IoEvent::Write {
                    operation: None, ..
                }
                | IoEvent::Resize {
                    operation: None, ..
                }
                | IoEvent::Synchronize {
                    outcome: IoOutcome::Failed(_),
                    ..
                } => {}
            }
        }

        if let Some(operation) = seen.iter().position(|&referenced| !referenced) {
            return Err(PowerLossTraceError::UnreferencedOperation { operation });
        }

        if !pending.is_empty() {
            let epoch = build_epoch(epochs.len(), None, None, durable_image.len(), &pending, 0);
            epoch.advance_durable_base(&mut durable_image);
            epochs.push(epoch);
        }

        debug_assert_eq!(
            durable_image,
            replay_event_order(&base, recording),
            "epoch partitioning diverged from sequential replay"
        );

        Ok(Self {
            base,
            epochs,
            final_image: durable_image,
        })
    }

    #[must_use]
    pub fn base(&self) -> &[u8] {
        &self.base
    }

    #[must_use]
    pub fn epochs(&self) -> &[SyncEpoch] {
        &self.epochs
    }

    /// Returns the file bytes produced by replaying every recorded operation in event order.
    #[must_use]
    pub fn final_image(&self) -> &[u8] {
        &self.final_image
    }

    /// Reconstructs the durable file image at the start of `epoch_index`.
    #[must_use]
    pub fn epoch_durable_base(&self, epoch_index: usize) -> Option<Vec<u8>> {
        if epoch_index >= self.epochs.len() {
            return None;
        }
        let mut durable_base = self.base.clone();
        for epoch in &self.epochs[..epoch_index] {
            epoch.advance_durable_base(&mut durable_base);
        }
        Some(durable_base)
    }

    /// Returns the file image after applying `applied_units` within `epoch_index`.
    #[must_use]
    pub fn apply_subset(&self, epoch_index: usize, applied_units: &[usize]) -> Option<Vec<u8>> {
        let mut image = self.epoch_durable_base(epoch_index)?;
        let epoch = &self.epochs[epoch_index];
        for &unit_index in applied_units {
            epoch.units.get(unit_index)?.apply(&mut image);
        }
        Some(image)
    }

    /// Visits each generated power-loss state across all epochs in order.
    pub fn for_each_state(
        &self,
        config: &PowerLossConfig,
        mut visit: impl FnMut(PowerLossState<'_>),
    ) {
        let mut durable_base = self.base.clone();
        let mut image = Vec::with_capacity(self.final_image.len());
        let mut applied_scratch = Vec::new();

        for epoch in &self.epochs {
            debug_assert_eq!(durable_base.len(), epoch.durable_base_len);
            let unit_count = epoch.units.len();
            if epoch.is_exhaustive(config) {
                let subset_count = 1u64 << unit_count;
                for mask in 0..subset_count {
                    applied_scratch.clear();
                    for unit_index in 0..unit_count {
                        if (mask >> unit_index) & 1 == 1 {
                            applied_scratch.push(unit_index);
                        }
                    }
                    epoch.apply_subset_into(&durable_base, &applied_scratch, &mut image);
                    visit(PowerLossState {
                        epoch,
                        durable_base: &durable_base,
                        applied_units: &applied_scratch,
                        bytes: &image,
                    });
                }
            } else {
                let subsets = epoch.bounded_subsets(config);
                for subset in &subsets {
                    epoch.apply_subset_into(&durable_base, subset, &mut image);
                    visit(PowerLossState {
                        epoch,
                        durable_base: &durable_base,
                        applied_units: subset,
                        bytes: &image,
                    });
                }
            }
            epoch.advance_durable_base(&mut durable_base);
        }
    }

    #[must_use]
    pub fn collect_states(&self, config: &PowerLossConfig) -> Vec<OwnedPowerLossState> {
        let mut states = Vec::new();
        self.for_each_state(config, |state| states.push(state.to_owned_state()));
        states
    }

    /// Evaluates `check` on every generated power-loss state and returns the summary.
    #[must_use]
    pub fn check_states(
        &self,
        config: &PowerLossConfig,
        mut check: impl FnMut(&PowerLossState<'_>) -> Result<(), String>,
    ) -> PowerLossReport {
        let mut exhaustive_epochs = 0;
        let mut bounded_epochs = 0;
        for epoch in &self.epochs {
            if epoch.is_exhaustive(config) {
                exhaustive_epochs += 1;
            } else {
                bounded_epochs += 1;
            }
        }
        let mut total_states = 0;
        let mut passed_states = 0;
        let mut failures = Vec::new();
        self.for_each_state(config, |state| {
            total_states += 1;
            match check(&state) {
                Ok(()) => passed_states += 1,
                Err(reason) => failures.push(PowerLossFailure {
                    epoch_index: state.epoch.index,
                    barrier: state.epoch.barrier,
                    file_len: state.bytes.len(),
                    torn_operations: state.torn_operations(),
                    state_description: state.describe(),
                    reason,
                }),
            }
        });
        PowerLossReport {
            total_states,
            passed_states,
            epoch_count: self.epochs.len(),
            exhaustive_epochs,
            bounded_epochs,
            failures,
        }
    }
}

/// Recorded operations grouped up to a synchronization barrier or the trailing operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SyncEpoch {
    index: usize,
    barrier: Option<Synchronization>,
    barrier_event: Option<usize>,
    durable_base_len: usize,
    data_barrier_unit_prefix_end: usize,
    units: Vec<AtomicUnit>,
    operation_ranges: Vec<Range<usize>>,
}

impl SyncEpoch {
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    #[must_use]
    pub fn barrier(&self) -> Option<Synchronization> {
        self.barrier
    }

    /// Returns the index in [`Recording::events`] of the barrier ending this epoch, if any.
    #[must_use]
    pub fn barrier_event(&self) -> Option<usize> {
        self.barrier_event
    }

    #[must_use]
    pub fn durable_base_len(&self) -> usize {
        self.durable_base_len
    }

    #[must_use]
    pub fn units(&self) -> &[AtomicUnit] {
        &self.units
    }

    #[must_use]
    pub fn operation_count(&self) -> usize {
        self.operation_ranges.len()
    }

    /// Returns whether the epoch stays within `config` and the 20-unit exhaustive cap.
    #[must_use]
    pub fn is_exhaustive(&self, config: &PowerLossConfig) -> bool {
        let limit = config.exhaustive_unit_limit.min(MAX_EXHAUSTIVE_BITS);
        self.units.len() <= limit
    }

    /// Returns multi-sector writes with both applied and omitted sectors in `applied_units`.
    #[must_use]
    pub fn torn_operations(&self, applied_units: &[usize]) -> Vec<TornOperation> {
        let mut applied_mask = vec![false; self.units.len()];
        for &unit_index in applied_units {
            if let Some(slot) = applied_mask.get_mut(unit_index) {
                *slot = true;
            }
        }
        let mut torn = Vec::new();
        for range in &self.operation_ranges {
            if range.len() < 2 {
                continue;
            }
            let mut applied_sectors = Vec::new();
            let mut omitted_sectors = Vec::new();
            for unit_index in range.clone() {
                if let AtomicEffect::SectorWrite { sector, .. } = self.units[unit_index].effect {
                    if applied_mask[unit_index] {
                        applied_sectors.push(sector);
                    } else {
                        omitted_sectors.push(sector);
                    }
                }
            }
            if !applied_sectors.is_empty() && !omitted_sectors.is_empty() {
                torn.push(TornOperation {
                    operation_index: self.units[range.start].operation_index,
                    applied_sectors,
                    omitted_sectors,
                });
            }
        }
        torn
    }

    fn advance_durable_base(&self, durable_base: &mut Vec<u8>) {
        match self.barrier {
            Some(Synchronization::All) | None => {
                for unit in &self.units {
                    unit.apply(durable_base);
                }
            }
            Some(Synchronization::Data) => {
                for unit in &self.units[..self.data_barrier_unit_prefix_end] {
                    unit.apply(durable_base);
                }
                for unit in &self.units[self.data_barrier_unit_prefix_end..] {
                    if matches!(unit.effect, AtomicEffect::SectorWrite { .. }) {
                        unit.apply(durable_base);
                    }
                }
            }
        }
    }

    fn apply_subset_into(&self, durable_base: &[u8], applied_units: &[usize], image: &mut Vec<u8>) {
        image.clear();
        image.extend_from_slice(durable_base);
        for &unit_index in applied_units {
            self.units[unit_index].apply(image);
        }
    }

    fn bounded_subsets(&self, config: &PowerLossConfig) -> BTreeSet<Vec<usize>> {
        let unit_count = self.units.len();
        let mut subsets = BTreeSet::new();
        subsets.insert(Vec::new());
        subsets.insert((0..unit_count).collect());

        let key_ops = self.select_key_operations();
        for &op_index in &key_ops {
            let range = &self.operation_ranges[op_index];
            subsets.insert((0..range.end).collect());
            subsets.insert((range.start..unit_count).collect());
            subsets.insert(range.clone().collect());
            let mut without_op: Vec<usize> = (0..range.start).collect();
            without_op.extend(range.end..unit_count);
            subsets.insert(without_op);
            insert_multi_sector_tears(range, unit_count, &mut subsets);
        }

        self.insert_pairwise_subsets(&key_ops, config.max_pairwise, &mut subsets);
        self.insert_sampled_subsets(config, &mut subsets);
        subsets
    }

    fn select_key_operations(&self) -> Vec<usize> {
        let op_count = self.operation_ranges.len();
        if op_count <= MAX_KEY_OPERATIONS {
            return (0..op_count).collect();
        }
        let mut selected = BTreeSet::new();
        selected.insert(0);
        selected.insert(op_count - 1);
        for (op_index, range) in self.operation_ranges.iter().enumerate() {
            let is_resize = matches!(self.units[range.start].effect, AtomicEffect::SetLen(_));
            if is_resize {
                selected.insert(op_index);
            }
        }
        let small_ops: Vec<usize> = self
            .operation_ranges
            .iter()
            .enumerate()
            .filter_map(|(op_index, range)| {
                let is_small = range.len() <= SMALL_WRITE_MAX_SECTORS;
                (is_small && !selected.contains(&op_index)).then_some(op_index)
            })
            .collect();
        let remaining_budget = MAX_KEY_OPERATIONS.saturating_sub(selected.len());
        insert_evenly_spaced(&small_ops, remaining_budget / 2 + 1, &mut selected);

        let all_ops: Vec<usize> = (0..op_count).collect();
        let remaining_budget = MAX_KEY_OPERATIONS.saturating_sub(selected.len());
        insert_evenly_spaced(&all_ops, remaining_budget, &mut selected);
        selected.into_iter().collect()
    }

    fn insert_pairwise_subsets(
        &self,
        key_ops: &[usize],
        max_pairwise: usize,
        subsets: &mut BTreeSet<Vec<usize>>,
    ) {
        if key_ops.len() < 2 || max_pairwise == 0 {
            return;
        }
        let unit_count = self.units.len();
        let mut pairs = BTreeSet::new();
        let resize_ops: Vec<usize> = key_ops
            .iter()
            .copied()
            .filter(|&op_index| {
                matches!(
                    self.units[self.operation_ranges[op_index].start].effect,
                    AtomicEffect::SetLen(_)
                )
            })
            .collect();
        for &resize_op in &resize_ops {
            for &other_op in key_ops {
                if resize_op != other_op {
                    let pair = if resize_op < other_op {
                        (resize_op, other_op)
                    } else {
                        (other_op, resize_op)
                    };
                    pairs.insert(pair);
                    if pairs.len() >= max_pairwise {
                        break;
                    }
                }
            }
            if pairs.len() >= max_pairwise {
                break;
            }
        }
        if pairs.len() < max_pairwise {
            let mut candidate_pairs = Vec::new();
            for left_pos in 0..key_ops.len() {
                for right_pos in (left_pos + 1)..key_ops.len() {
                    let pair = (key_ops[left_pos], key_ops[right_pos]);
                    if !pairs.contains(&pair) {
                        candidate_pairs.push(pair);
                    }
                }
            }
            let needed = max_pairwise - pairs.len();
            if candidate_pairs.len() <= needed {
                pairs.extend(candidate_pairs);
            } else {
                for slot in 0..needed {
                    let index = slot * (candidate_pairs.len() - 1) / (needed - 1).max(1);
                    pairs.insert(candidate_pairs[index]);
                }
            }
        }

        for (first_op, second_op) in pairs {
            let first_range = &self.operation_ranges[first_op];
            let second_range = &self.operation_ranges[second_op];
            let mut combined: Vec<usize> = first_range.clone().collect();
            combined.extend(second_range.clone());
            subsets.insert(combined);

            let without_pair: Vec<usize> = (0..unit_count)
                .filter(|unit| !first_range.contains(unit) && !second_range.contains(unit))
                .collect();
            subsets.insert(without_pair);
        }
    }

    fn insert_sampled_subsets(&self, config: &PowerLossConfig, subsets: &mut BTreeSet<Vec<usize>>) {
        if config.sampled_subsets == 0 {
            return;
        }
        let mut prng = SplitMix64::new(
            config
                .seed
                .wrapping_add((self.index as u64).wrapping_mul(EPOCH_SEED_STRIDE)),
        );
        let op_samples = config.sampled_subsets / 2;
        let unit_samples = config.sampled_subsets - op_samples;

        for sample in 0..op_samples {
            let threshold = sample_inclusion_threshold(sample);
            let mut subset = Vec::new();
            for range in &self.operation_ranges {
                if (prng.next_u64() & 0xFF) < threshold {
                    subset.extend(range.clone());
                }
            }
            subsets.insert(subset);
        }

        for sample in 0..unit_samples {
            let threshold = sample_inclusion_threshold(sample);
            let mut subset = Vec::new();
            for unit_index in 0..self.units.len() {
                if (prng.next_u64() & 0xFF) < threshold {
                    subset.push(unit_index);
                }
            }
            subsets.insert(subset);
        }
    }

    fn summarize_applied_units(&self, applied_units: &[usize]) -> String {
        if applied_units.len() <= MAX_LISTED_UNITS {
            return applied_units
                .iter()
                .map(|&index| self.units[index].describe())
                .collect::<Vec<_>>()
                .join(", ");
        }
        let head = applied_units[..LISTED_UNIT_HEAD]
            .iter()
            .map(|&index| self.units[index].describe())
            .collect::<Vec<_>>()
            .join(", ");
        let tail = applied_units[applied_units.len() - LISTED_UNIT_TAIL..]
            .iter()
            .map(|&index| self.units[index].describe())
            .collect::<Vec<_>>()
            .join(", ");
        let omitted = applied_units.len() - LISTED_UNIT_HEAD - LISTED_UNIT_TAIL;
        format!("{head}, ... ({omitted} more), {tail}")
    }
}

/// A single 512-byte sector write slice or resize within a [`SyncEpoch`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AtomicUnit {
    operation_index: usize,
    effect: AtomicEffect,
}

impl AtomicUnit {
    #[must_use]
    pub fn operation_index(&self) -> usize {
        self.operation_index
    }

    #[must_use]
    pub fn effect(&self) -> &AtomicEffect {
        &self.effect
    }

    fn apply(&self, image: &mut Vec<u8>) {
        match &self.effect {
            AtomicEffect::SectorWrite { offset, bytes, .. } => {
                let start = usize::try_from(*offset).expect("the sector offset fits in usize");
                let end = start
                    .checked_add(bytes.len())
                    .expect("the sector write end fits in usize");
                image.resize(image.len().max(end), 0);
                image[start..end].copy_from_slice(bytes);
            }
            AtomicEffect::SetLen(length) => {
                image.resize(
                    usize::try_from(*length).expect("the file length fits in usize"),
                    0,
                );
            }
        }
    }

    #[must_use]
    pub fn describe(&self) -> String {
        match &self.effect {
            AtomicEffect::SectorWrite {
                sector,
                offset,
                bytes,
                sector_part,
                sector_count,
            } => {
                let end = offset + bytes.len() as u64;
                if *sector_count > 1 {
                    format!(
                        "op {} write {offset}..{end} (sector {sector}, part {}/{sector_count})",
                        self.operation_index,
                        sector_part + 1
                    )
                } else {
                    format!(
                        "op {} write {offset}..{end} (sector {sector})",
                        self.operation_index
                    )
                }
            }
            AtomicEffect::SetLen(length) => {
                format!("op {} set_len {length}", self.operation_index)
            }
        }
    }
}

/// The storage effect of one [`AtomicUnit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AtomicEffect {
    /// A write slice clipped to one 512-byte sector.
    SectorWrite {
        sector: u64,
        offset: u64,
        bytes: Vec<u8>,
        /// Zero-based index of this slice within the parent write.
        sector_part: usize,
        /// Total sectors spanned by the parent write.
        sector_count: usize,
    },
    SetLen(u64),
}

/// A multi-sector write partially applied in a power-loss state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TornOperation {
    pub operation_index: usize,
    pub applied_sectors: Vec<u64>,
    pub omitted_sectors: Vec<u64>,
}

/// A candidate file image generated for one state in a [`SyncEpoch`].
#[derive(Debug)]
pub struct PowerLossState<'a> {
    epoch: &'a SyncEpoch,
    durable_base: &'a [u8],
    applied_units: &'a [usize],
    bytes: &'a [u8],
}

impl<'a> PowerLossState<'a> {
    #[must_use]
    pub fn epoch(&self) -> &'a SyncEpoch {
        self.epoch
    }

    #[must_use]
    pub fn durable_base(&self) -> &'a [u8] {
        self.durable_base
    }

    #[must_use]
    pub fn applied_units(&self) -> &'a [usize] {
        self.applied_units
    }

    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[must_use]
    pub fn torn_operations(&self) -> Vec<TornOperation> {
        self.epoch.torn_operations(self.applied_units)
    }

    #[must_use]
    pub fn describe(&self) -> String {
        let barrier = match (self.epoch.barrier, self.epoch.barrier_event) {
            (Some(Synchronization::All), Some(event)) => format!("sync_all at event {event}"),
            (Some(Synchronization::Data), Some(event)) => format!("sync_data at event {event}"),
            (Some(Synchronization::All), None) => "sync_all".to_owned(),
            (Some(Synchronization::Data), None) => "sync_data".to_owned(),
            (None, _) => "unsynced tail".to_owned(),
        };
        let units_summary = self.epoch.summarize_applied_units(self.applied_units);
        let torn = self.torn_operations();
        let torn_summary = if torn.is_empty() {
            String::new()
        } else {
            let parts: Vec<String> = torn
                .iter()
                .map(|entry| {
                    format!(
                        "op {}: applied sectors {:?}, omitted sectors {:?}",
                        entry.operation_index, entry.applied_sectors, entry.omitted_sectors
                    )
                })
                .collect();
            format!(", torn=[{}]", parts.join("; "))
        };
        format!(
            "epoch {} (durable barrier: {barrier}), base_len={} -> file_len={}, \
             applied {}/{} atomic units [{units_summary}]{torn_summary}",
            self.epoch.index,
            self.epoch.durable_base_len,
            self.bytes.len(),
            self.applied_units.len(),
            self.epoch.units.len()
        )
    }

    #[must_use]
    pub fn to_owned_state(&self) -> OwnedPowerLossState {
        OwnedPowerLossState {
            epoch_index: self.epoch.index,
            barrier: self.epoch.barrier,
            applied_units: self.applied_units.to_vec(),
            torn_operations: self.torn_operations(),
            bytes: self.bytes.to_vec(),
            description: self.describe(),
        }
    }
}

/// An owned copy of a [`PowerLossState`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OwnedPowerLossState {
    pub epoch_index: usize,
    pub barrier: Option<Synchronization>,
    pub applied_units: Vec<usize>,
    pub torn_operations: Vec<TornOperation>,
    pub bytes: Vec<u8>,
    pub description: String,
}

/// Diagnostic details for one state rejected by [`PowerLossTrace::check_states`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PowerLossFailure {
    pub epoch_index: usize,
    pub barrier: Option<Synchronization>,
    pub file_len: usize,
    pub torn_operations: Vec<TornOperation>,
    pub state_description: String,
    pub reason: String,
}

/// Summary of all states checked by [`PowerLossTrace::check_states`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PowerLossReport {
    pub total_states: usize,
    pub passed_states: usize,
    pub epoch_count: usize,
    pub exhaustive_epochs: usize,
    pub bounded_epochs: usize,
    pub failures: Vec<PowerLossFailure>,
}

impl PowerLossReport {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.failures.is_empty()
    }

    /// Asserts that every checked state passed.
    ///
    /// # Panics
    ///
    /// Panics if a checked state failed, with the descriptions of up to 10 failing states.
    pub fn assert_clean(&self, label: &str) {
        if self.failures.is_empty() {
            return;
        }
        let preview: Vec<String> = self
            .failures
            .iter()
            .take(MAX_REPORTED_FAILURES)
            .map(|failure| format!("  {}: {}", failure.state_description, failure.reason))
            .collect();
        let remaining = self.failures.len().saturating_sub(MAX_REPORTED_FAILURES);
        let tail = if remaining > 0 {
            format!("\n  ... and {remaining} more failing states")
        } else {
            String::new()
        };
        panic!(
            "{label}: {} of {} power-loss states failed across {} epoch(s) \
             ({} exhaustive, {} bounded):\n{}{tail}",
            self.failures.len(),
            self.total_states,
            self.epoch_count,
            self.exhaustive_epochs,
            self.bounded_epochs,
            preview.join("\n")
        );
    }
}

/// Errors returned when validating a [`Recording`] in [`PowerLossTrace::parse`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PowerLossTraceError {
    DuplicateOperationReference {
        event: usize,
        operation: usize,
    },
    EmptyWrite {
        event: usize,
        operation: usize,
    },
    InvalidOperationIndex {
        event: usize,
        operation: usize,
        operation_count: usize,
    },
    LengthOverflow {
        length: u64,
    },
    OffsetOverflow {
        offset: u64,
        length: usize,
    },
    UnreferencedOperation {
        operation: usize,
    },
}

impl fmt::Display for PowerLossTraceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateOperationReference { event, operation } => write!(
                formatter,
                "event {event} refers to operation {operation}, which was already referenced"
            ),
            Self::EmptyWrite { event, operation } => write!(
                formatter,
                "event {event} refers to empty write operation {operation}"
            ),
            Self::InvalidOperationIndex {
                event,
                operation,
                operation_count,
            } => write!(
                formatter,
                "event {event} refers to operation {operation}, out of bounds for {operation_count} operations"
            ),
            Self::LengthOverflow { length } => {
                write!(formatter, "resize length {length} does not fit in usize")
            }
            Self::OffsetOverflow { offset, length } => write!(
                formatter,
                "write at offset {offset} of length {length} overflows usize"
            ),
            Self::UnreferencedOperation { operation } => write!(
                formatter,
                "operation {operation} is not referenced by any recorded event"
            ),
        }
    }
}

impl CoreError for PowerLossTraceError {}

#[derive(Clone, Copy)]
struct PendingOp<'a> {
    operation_index: usize,
    operation: &'a DiskOp,
}

fn require_operation_in_bounds(operation: &DiskOp) -> Result<(), PowerLossTraceError> {
    match operation {
        DiskOp::Write { offset, bytes } => {
            let length =
                u64::try_from(bytes.len())
                    .ok()
                    .ok_or(PowerLossTraceError::OffsetOverflow {
                        offset: *offset,
                        length: bytes.len(),
                    })?;
            let end = offset
                .checked_add(length)
                .ok_or(PowerLossTraceError::OffsetOverflow {
                    offset: *offset,
                    length: bytes.len(),
                })?;
            usize::try_from(end)
                .ok()
                .ok_or(PowerLossTraceError::OffsetOverflow {
                    offset: *offset,
                    length: bytes.len(),
                })?;
            Ok(())
        }
        DiskOp::SetLen(length) => {
            usize::try_from(*length)
                .ok()
                .ok_or(PowerLossTraceError::LengthOverflow { length: *length })?;
            Ok(())
        }
    }
}

fn build_epoch(
    index: usize,
    barrier: Option<Synchronization>,
    barrier_event: Option<usize>,
    durable_base_len: usize,
    pending: &[PendingOp<'_>],
    data_barrier_prefix_op_end: usize,
) -> SyncEpoch {
    let mut units = Vec::new();
    let mut operation_ranges = Vec::with_capacity(pending.len());
    for entry in pending {
        let start = units.len();
        split_into_atomic_units(entry.operation_index, entry.operation, &mut units);
        let end = units.len();
        if start < end {
            operation_ranges.push(start..end);
        }
    }
    let data_barrier_unit_prefix_end = if data_barrier_prefix_op_end < operation_ranges.len() {
        operation_ranges[data_barrier_prefix_op_end].start
    } else {
        units.len()
    };
    SyncEpoch {
        index,
        barrier,
        barrier_event,
        durable_base_len,
        data_barrier_unit_prefix_end,
        units,
        operation_ranges,
    }
}

fn split_into_atomic_units(operation_index: usize, operation: &DiskOp, out: &mut Vec<AtomicUnit>) {
    match operation {
        DiskOp::Write { offset, bytes } => {
            if bytes.is_empty() {
                return;
            }
            let end = *offset + bytes.len() as u64;
            let first_sector = *offset / SECTOR_SIZE;
            let last_sector = (end - 1) / SECTOR_SIZE;
            let sector_count = usize::try_from(last_sector - first_sector + 1)
                .expect("sector count fits in usize");
            for (sector_part, sector) in (first_sector..=last_sector).enumerate() {
                let slice_start = (*offset).max(sector * SECTOR_SIZE);
                let slice_end = end.min((sector + 1) * SECTOR_SIZE);
                let local_start = usize::try_from(slice_start - *offset)
                    .expect("sector slice start fits in usize");
                let local_end =
                    usize::try_from(slice_end - *offset).expect("sector slice end fits in usize");
                out.push(AtomicUnit {
                    operation_index,
                    effect: AtomicEffect::SectorWrite {
                        sector,
                        offset: slice_start,
                        bytes: bytes[local_start..local_end].to_vec(),
                        sector_part,
                        sector_count,
                    },
                });
            }
        }
        DiskOp::SetLen(length) => {
            out.push(AtomicUnit {
                operation_index,
                effect: AtomicEffect::SetLen(*length),
            });
        }
    }
}

fn data_barrier_prefix_op_end(pending: &[PendingOp<'_>]) -> usize {
    let mut max_write_end_after = vec![0u64; pending.len()];
    let mut running_max = 0u64;
    for index in (0..pending.len()).rev() {
        max_write_end_after[index] = running_max;
        if let DiskOp::Write { offset, bytes } = pending[index].operation {
            running_max = running_max.max(*offset + bytes.len() as u64);
        }
    }

    pending
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| match entry.operation {
            DiskOp::SetLen(length) if max_write_end_after[index] > *length => Some(index + 1),
            DiskOp::Write { .. } | DiskOp::SetLen(_) => None,
        })
        .unwrap_or(0)
}

fn replay_event_order(base: &[u8], recording: &Recording) -> Vec<u8> {
    let mut image = base.to_vec();
    for event in &recording.events {
        if let Some(operation_index) = event.operation() {
            recording.operations[operation_index].apply(&mut image);
        }
    }
    image
}

fn insert_evenly_spaced(candidates: &[usize], limit: usize, selected: &mut BTreeSet<usize>) {
    if candidates.is_empty() || limit == 0 {
        return;
    }
    if candidates.len() <= limit {
        for &candidate in candidates {
            selected.insert(candidate);
        }
        return;
    }
    for slot in 0..limit {
        let index = slot * (candidates.len() - 1) / (limit - 1).max(1);
        selected.insert(candidates[index]);
    }
}

fn insert_multi_sector_tears(
    range: &Range<usize>,
    unit_count: usize,
    subsets: &mut BTreeSet<Vec<usize>>,
) {
    let sector_count = range.len();
    if sector_count < 2 {
        return;
    }
    if sector_count <= EXHAUSTIVE_TEAR_SECTORS {
        for unit in range.clone() {
            subsets.insert(vec![unit]);
            let mut prefix_plus_one: Vec<usize> = (0..range.start).collect();
            prefix_plus_one.push(unit);
            subsets.insert(prefix_plus_one);

            let prefix_minus_one: Vec<usize> = (0..range.end).filter(|&i| i != unit).collect();
            subsets.insert(prefix_minus_one);

            let full_minus_one: Vec<usize> = (0..unit_count).filter(|&i| i != unit).collect();
            subsets.insert(full_minus_one);
        }
    } else {
        let first = range.start;
        let last = range.end - 1;
        let mid = range.start + sector_count / 2;

        subsets.insert(vec![first]);
        subsets.insert(vec![last]);

        let mut prefix_first: Vec<usize> = (0..range.start).collect();
        prefix_first.push(first);
        subsets.insert(prefix_first);

        let mut prefix_last: Vec<usize> = (0..range.start).collect();
        prefix_last.push(last);
        subsets.insert(prefix_last);

        subsets.insert((0..mid).collect());
        let mut prefix_second_half: Vec<usize> = (0..range.start).collect();
        prefix_second_half.extend(mid..range.end);
        subsets.insert(prefix_second_half);

        subsets.insert((0..range.end).filter(|&i| i != first).collect());
        subsets.insert((0..range.end).filter(|&i| i != last).collect());
        subsets.insert((0..unit_count).filter(|&i| i != first).collect());
        subsets.insert((0..unit_count).filter(|&i| i != last).collect());
    }
}

fn sample_inclusion_threshold(sample: usize) -> u64 {
    match sample % 3 {
        0 => 64,
        1 => 128,
        _ => 192,
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Sector size in bytes used when splitting writes.
pub const SECTOR_SIZE: u64 = 512;

pub const DEFAULT_EXHAUSTIVE_UNIT_LIMIT: usize = 8;

pub const DEFAULT_SAMPLED_SUBSETS: usize = 32;

pub const DEFAULT_MAX_PAIRWISE: usize = 32;

const DEFAULT_SEED: u64 = 0x5EED_5120_D460_0001;

const EPOCH_SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

const MAX_EXHAUSTIVE_BITS: usize = 20;

const MAX_KEY_OPERATIONS: usize = 48;

const SMALL_WRITE_MAX_SECTORS: usize = 8;

const EXHAUSTIVE_TEAR_SECTORS: usize = 8;

const MAX_LISTED_UNITS: usize = 12;

const LISTED_UNIT_HEAD: usize = 6;

const LISTED_UNIT_TAIL: usize = 4;

const MAX_REPORTED_FAILURES: usize = 10;

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use rstest::rstest;

    use crate::disk_log::DiskOp;
    use crate::disk_log::IoEvent;
    use crate::disk_log::IoOutcome;
    use crate::disk_log::Recording;
    use crate::disk_log::Synchronization;

    use super::AtomicEffect;
    use super::PowerLossConfig;
    use super::PowerLossTrace;
    use super::PowerLossTraceError;
    use super::SECTOR_SIZE;
    use super::TornOperation;

    fn write_event(offset: u64, len: usize, operation: usize) -> IoEvent {
        IoEvent::Write {
            offset,
            requested: len,
            written: len,
            outcome: IoOutcome::Succeeded,
            operation: Some(operation),
        }
    }

    fn resize_event(length: u64, operation: usize) -> IoEvent {
        IoEvent::Resize {
            length,
            outcome: IoOutcome::Succeeded,
            operation: Some(operation),
        }
    }

    fn sync_event(kind: Synchronization, outcome: IoOutcome) -> IoEvent {
        IoEvent::Synchronize { kind, outcome }
    }

    #[test]
    fn multi_sector_write_produces_single_sector_torn_states() {
        let base = vec![0xAA; 1024];
        let payload = vec![0xBB; 60];
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 480,
                bytes: payload.clone(),
            }],
            events: vec![
                write_event(480, 60, 0),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base.clone(), &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.epochs()[0].units().len(), 2);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert_eq!(states.len(), 4);

        let mut expected_first_sector_only = base.clone();
        expected_first_sector_only[480..512].fill(0xBB);
        let mut expected_second_sector_only = base.clone();
        expected_second_sector_only[512..540].fill(0xBB);
        let mut expected_complete = base.clone();
        expected_complete[480..540].fill(0xBB);

        assert_eq!(states[0].bytes, base);
        assert!(states[0].torn_operations.is_empty());

        assert_eq!(states[1].bytes, expected_first_sector_only);
        assert_eq!(
            states[1].torn_operations,
            vec![TornOperation {
                operation_index: 0,
                applied_sectors: vec![0],
                omitted_sectors: vec![1],
            }]
        );
        assert!(
            states[1]
                .description
                .contains("torn=[op 0: applied sectors [0], omitted sectors [1]]")
        );

        assert_eq!(states[2].bytes, expected_second_sector_only);
        assert_eq!(
            states[2].torn_operations,
            vec![TornOperation {
                operation_index: 0,
                applied_sectors: vec![1],
                omitted_sectors: vec![0],
            }]
        );

        assert_eq!(states[3].bytes, expected_complete);
        assert!(states[3].torn_operations.is_empty());
        assert_eq!(trace.final_image(), expected_complete.as_slice());
    }

    #[rstest]
    #[case::interior(100, 60)]
    #[case::full_first_sector(0, 512)]
    #[case::full_second_sector(512, 512)]
    #[case::sector_tail(452, 60)]
    fn single_sector_write_never_tears(#[case] offset: u64, #[case] length: usize) {
        let base = vec![0x11; 1024];
        let payload = vec![0x22; length];
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset,
                bytes: payload,
            }],
            events: vec![
                write_event(offset, length, 0),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base.clone(), &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.epochs()[0].units().len(), 1);
        assert!(matches!(
            trace.epochs()[0].units()[0].effect(),
            AtomicEffect::SectorWrite {
                sector_count: 1,
                ..
            }
        ));

        let states = trace.collect_states(&PowerLossConfig::default());
        assert_eq!(states.len(), 2);
        assert!(states.iter().all(|state| state.torn_operations.is_empty()));
        assert_eq!(states[0].bytes, base);
        let mut expected_complete = base;
        let start = usize::try_from(offset).unwrap();
        expected_complete[start..start + length].fill(0x22);
        assert_eq!(states[1].bytes, expected_complete);
    }

    #[test]
    fn missing_sync_allows_overwrite_without_prerequisite_write() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 512,
                    bytes: vec![0xBB; 32],
                },
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xCC; 32],
                },
            ],
            events: vec![write_event(512, 32, 0), write_event(0, 32, 1)],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.epochs()[0].barrier(), None);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert!(states.iter().any(|state| {
            state.bytes[0..32] == [0xCC; 32] && state.bytes[512..544] == [0xAA; 32]
        }));
    }

    #[test]
    fn missing_sync_allows_truncation_without_header_update() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xDD; 48],
                },
                DiskOp::SetLen(512),
            ],
            events: vec![write_event(0, 48, 0), resize_event(512, 1)],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert!(
            states
                .iter()
                .any(|state| { state.bytes.len() == 512 && state.bytes[0..48] == [0xAA; 48] })
        );
    }

    #[test]
    fn succeeded_sync_all_orders_earlier_epoch_before_later_epoch() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 512,
                    bytes: vec![0xBB; 32],
                },
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xCC; 32],
                },
            ],
            events: vec![
                write_event(512, 32, 0),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
                write_event(0, 32, 1),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 2);
        assert_eq!(trace.epochs()[0].barrier(), Some(Synchronization::All));
        assert_eq!(trace.epochs()[1].barrier(), Some(Synchronization::All));

        let states = trace.collect_states(&PowerLossConfig::default());
        for state in &states {
            if state.bytes[0..32] == [0xCC; 32] {
                assert_eq!(state.bytes[512..544], [0xBB; 32]);
            }
            if state.epoch_index == 1 {
                assert_eq!(state.bytes[512..544], [0xBB; 32]);
            }
        }
    }

    #[test]
    fn failed_synchronize_does_not_create_durable_epoch_boundary() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 512,
                    bytes: vec![0xBB; 32],
                },
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xCC; 32],
                },
            ],
            events: vec![
                write_event(512, 32, 0),
                sync_event(Synchronization::All, IoOutcome::Failed(ErrorKind::Other)),
                write_event(0, 32, 1),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.epochs()[0].units().len(), 2);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert!(states.iter().any(|state| {
            state.bytes[0..32] == [0xCC; 32] && state.bytes[512..544] == [0xAA; 32]
        }));
    }

    #[test]
    fn sync_data_makes_extending_writes_durable_before_next_epoch() {
        let base = vec![0xAA; 512];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 512,
                    bytes: vec![0xBB; 512],
                },
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xCC; 48],
                },
            ],
            events: vec![
                write_event(512, 512, 0),
                sync_event(Synchronization::Data, IoOutcome::Succeeded),
                write_event(0, 48, 1),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 2);
        assert_eq!(trace.epochs()[0].barrier(), Some(Synchronization::Data));
        assert_eq!(trace.epochs()[1].durable_base_len(), 1024);
        assert_eq!(trace.epoch_durable_base(1).unwrap().len(), 1024);

        let states = trace.collect_states(&PowerLossConfig::default());
        for state in &states {
            if state.bytes[0..48] == [0xCC; 48] {
                assert_eq!(state.bytes.len(), 1024);
                assert_eq!(state.bytes[512..1024], [0xBB; 512]);
            }
        }
    }

    #[test]
    fn sync_data_defers_metadata_only_set_len_until_sync_all() {
        let base = vec![0xAA; 512];
        let recording = Recording {
            operations: vec![
                DiskOp::SetLen(1024),
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0xCC; 48],
                },
            ],
            events: vec![
                resize_event(1024, 0),
                sync_event(Synchronization::Data, IoOutcome::Succeeded),
                write_event(0, 48, 1),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 2);
        assert_eq!(trace.epochs()[1].durable_base_len(), 512);
        assert_eq!(trace.epoch_durable_base(1).unwrap().len(), 512);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert!(states.iter().any(|state| {
            state.epoch_index == 1 && state.bytes.len() == 512 && state.bytes[0..48] == [0xCC; 48]
        }));
        assert_eq!(trace.final_image().len(), 1024);
        assert_eq!(trace.final_image()[0..48], [0xCC; 48]);
        assert_eq!(trace.final_image()[512..1024], [0x00; 512]);
    }

    #[test]
    fn sync_data_preserves_writes_and_carries_trailing_truncation_to_sync_all() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0x11; 48],
                },
                DiskOp::SetLen(512),
                DiskOp::Write {
                    offset: 48,
                    bytes: vec![0x22; 48],
                },
            ],
            events: vec![
                write_event(0, 48, 0),
                resize_event(512, 1),
                sync_event(Synchronization::Data, IoOutcome::Succeeded),
                write_event(48, 48, 2),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 2);
        assert_eq!(trace.epochs()[1].durable_base_len(), 1024);
        let epoch_one_base = trace.epoch_durable_base(1).unwrap();
        assert_eq!(epoch_one_base.len(), 1024);
        assert_eq!(epoch_one_base[0..48], [0x11; 48]);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert!(states.iter().any(|state| {
            state.epoch_index == 1
                && state.bytes.len() == 1024
                && state.bytes[0..48] == [0x11; 48]
                && state.bytes[48..96] == [0x22; 48]
        }));
        assert_eq!(trace.final_image().len(), 512);
        assert_eq!(trace.final_image()[0..48], [0x11; 48]);
        assert_eq!(trace.final_image()[48..96], [0x22; 48]);
    }

    #[test]
    fn sync_data_applies_set_len_superseded_by_later_extending_write() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::SetLen(256),
                DiskOp::Write {
                    offset: 300,
                    bytes: vec![0x33; 100],
                },
            ],
            events: vec![
                resize_event(256, 0),
                write_event(300, 100, 1),
                sync_event(Synchronization::Data, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.final_image().len(), 400);
        assert_eq!(trace.final_image()[0..256], [0xAA; 256]);
        assert_eq!(trace.final_image()[256..300], [0x00; 44]);
        assert_eq!(trace.final_image()[300..400], [0x33; 100]);
    }

    #[test]
    fn bounded_generation_is_deterministic_and_covers_tears_and_reordering() {
        let base = vec![0xAA; 16 * SECTOR_SIZE as usize];
        let mut operations = Vec::new();
        let mut events = Vec::new();
        for index in 0..10u64 {
            let offset = (index + 1) * SECTOR_SIZE;
            operations.push(DiskOp::Write {
                offset,
                bytes: vec![0x10 + index as u8; 64],
            });
            events.push(write_event(offset, 64, operations.len() - 1));
        }
        let torn_op_index = operations.len();
        operations.push(DiskOp::Write {
            offset: 12 * SECTOR_SIZE - 30,
            bytes: vec![0xEE; 60],
        });
        events.push(write_event(12 * SECTOR_SIZE - 30, 60, torn_op_index));

        let overwrite_op_index = operations.len();
        operations.push(DiskOp::Write {
            offset: 0,
            bytes: vec![0xCC; 48],
        });
        events.push(write_event(0, 48, overwrite_op_index));

        let truncate_op_index = operations.len();
        operations.push(DiskOp::SetLen(8 * SECTOR_SIZE));
        events.push(resize_event(8 * SECTOR_SIZE, truncate_op_index));

        let recording = Recording { operations, events };
        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        let config = PowerLossConfig::default();
        assert!(!trace.epochs()[0].is_exhaustive(&config));

        let first_run = trace.collect_states(&config);
        let second_run = trace.collect_states(&config);
        assert_eq!(first_run, second_run);
        assert!(
            first_run.len() < 400,
            "bounded run produced {} states",
            first_run.len()
        );

        assert!(first_run.iter().any(|state| {
            state.torn_operations.contains(&TornOperation {
                operation_index: torn_op_index,
                applied_sectors: vec![11],
                omitted_sectors: vec![12],
            })
        }));
        assert!(first_run.iter().any(|state| {
            state.torn_operations.contains(&TornOperation {
                operation_index: torn_op_index,
                applied_sectors: vec![12],
                omitted_sectors: vec![11],
            })
        }));
        assert!(first_run.iter().any(|state| {
            state.bytes.len() == 8 * SECTOR_SIZE as usize && state.bytes[0..48] == [0xAA; 48]
        }));
        assert!(first_run.iter().any(|state| {
            state.bytes[0..48] == [0xCC; 48]
                && state.bytes[SECTOR_SIZE as usize..SECTOR_SIZE as usize + 64] == [0xAA; 64]
        }));
    }

    #[test]
    fn parse_rejects_empty_write_operation() {
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 128,
                bytes: Vec::new(),
            }],
            events: vec![write_event(128, 0, 0)],
        };
        let error = PowerLossTrace::parse(Vec::new(), &recording).unwrap_err();
        assert_eq!(
            error,
            PowerLossTraceError::EmptyWrite {
                event: 0,
                operation: 0,
            }
        );
    }

    #[test]
    fn parse_rejects_invalid_operation_index() {
        let recording = Recording {
            operations: Vec::new(),
            events: vec![write_event(0, 4, 0)],
        };
        let error = PowerLossTrace::parse(Vec::new(), &recording).unwrap_err();
        assert_eq!(
            error,
            PowerLossTraceError::InvalidOperationIndex {
                event: 0,
                operation: 0,
                operation_count: 0,
            }
        );
    }

    #[test]
    fn parse_rejects_duplicate_operation_reference() {
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 0,
                bytes: vec![1, 2, 3, 4],
            }],
            events: vec![write_event(0, 4, 0), write_event(0, 4, 0)],
        };
        let error = PowerLossTrace::parse(Vec::new(), &recording).unwrap_err();
        assert_eq!(
            error,
            PowerLossTraceError::DuplicateOperationReference {
                event: 1,
                operation: 0,
            }
        );
    }

    #[test]
    fn parse_rejects_unreferenced_operation() {
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 0,
                bytes: vec![1, 2, 3, 4],
            }],
            events: Vec::new(),
        };
        let error = PowerLossTrace::parse(Vec::new(), &recording).unwrap_err();
        assert_eq!(
            error,
            PowerLossTraceError::UnreferencedOperation { operation: 0 }
        );
    }

    #[test]
    fn parse_rejects_overflowing_write_offset() {
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: u64::MAX - 2,
                bytes: vec![1, 2, 3, 4],
            }],
            events: vec![write_event(u64::MAX - 2, 4, 0)],
        };
        let error = PowerLossTrace::parse(Vec::new(), &recording).unwrap_err();
        assert_eq!(
            error,
            PowerLossTraceError::OffsetOverflow {
                offset: u64::MAX - 2,
                length: 4,
            }
        );
    }

    #[test]
    fn report_failure_diagnostics_include_epoch_units_tears_and_length() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 480,
                bytes: vec![0xBB; 60],
            }],
            events: vec![
                write_event(480, 60, 0),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };
        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        let report = trace.check_states(&PowerLossConfig::default(), |state| {
            if state.bytes()[480..540] == [0xAA; 60] || state.bytes()[480..540] == [0xBB; 60] {
                Ok(())
            } else {
                Err("checksum mismatch after torn write".to_owned())
            }
        });

        assert!(!report.is_clean());
        assert_eq!(report.total_states, 4);
        assert_eq!(report.passed_states, 2);
        assert_eq!(report.failures.len(), 2);
        let first = &report.failures[0];
        assert_eq!(first.epoch_index, 0);
        assert_eq!(first.barrier, Some(Synchronization::All));
        assert_eq!(first.file_len, 1024);
        assert_eq!(
            first.torn_operations,
            vec![TornOperation {
                operation_index: 0,
                applied_sectors: vec![0],
                omitted_sectors: vec![1],
            }]
        );
        assert!(first.state_description.contains("epoch 0"));
        assert!(first.state_description.contains("sync_all at event 1"));
        assert!(first.state_description.contains("file_len=1024"));
        assert!(first.state_description.contains("op 0 write 480..512"));
        assert_eq!(first.reason, "checksum mismatch after torn write");
    }

    #[test]
    fn failed_write_with_completed_prefix_enters_the_unsynced_epoch() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![DiskOp::Write {
                offset: 480,
                bytes: vec![0xBB; 40],
            }],
            events: vec![IoEvent::Write {
                offset: 480,
                requested: 60,
                written: 40,
                outcome: IoOutcome::Failed(ErrorKind::Other),
                operation: Some(0),
            }],
        };

        let trace = PowerLossTrace::parse(base, &recording).unwrap();
        assert_eq!(trace.epochs().len(), 1);
        assert_eq!(trace.epochs()[0].barrier(), None);
        assert_eq!(trace.epochs()[0].units().len(), 2);

        let states = trace.collect_states(&PowerLossConfig::default());
        assert_eq!(states.len(), 4);
        assert!(states.iter().any(|state| {
            state.torn_operations
                == vec![TornOperation {
                    operation_index: 0,
                    applied_sectors: vec![0],
                    omitted_sectors: vec![1],
                }]
                && state.bytes[480..512] == [0xBB; 32]
                && state.bytes[512..520] == [0xAA; 8]
        }));
    }

    #[test]
    fn empty_recording_produces_zero_epochs_and_clean_report() {
        let base = vec![0x55; 64];
        let trace = PowerLossTrace::parse(base.clone(), &Recording::default()).unwrap();
        assert!(trace.epochs().is_empty());
        assert_eq!(trace.base(), base.as_slice());
        assert_eq!(trace.final_image(), base.as_slice());
        let report = trace.check_states(&PowerLossConfig::default(), |_| {
            Err("unexpected state".to_owned())
        });
        assert!(report.is_clean());
        assert_eq!(report.total_states, 0);
        assert_eq!(report.epoch_count, 0);
        assert_eq!(trace.epoch_durable_base(0), None);
        assert_eq!(trace.apply_subset(0, &[]), None);
    }

    #[test]
    fn rolling_durable_base_matches_lazy_epoch_access_and_subset_replay() {
        let base = vec![0xAA; 1024];
        let recording = Recording {
            operations: vec![
                DiskOp::Write {
                    offset: 0,
                    bytes: vec![0x11; 48],
                },
                DiskOp::SetLen(512),
                DiskOp::Write {
                    offset: 48,
                    bytes: vec![0x22; 48],
                },
                DiskOp::Write {
                    offset: 96,
                    bytes: vec![0x33; 48],
                },
            ],
            events: vec![
                write_event(0, 48, 0),
                resize_event(512, 1),
                sync_event(Synchronization::Data, IoOutcome::Succeeded),
                write_event(48, 48, 2),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
                write_event(96, 48, 3),
                sync_event(Synchronization::All, IoOutcome::Succeeded),
            ],
        };

        let trace = PowerLossTrace::parse(base.clone(), &recording).unwrap();
        assert_eq!(trace.epochs().len(), 3);
        assert_eq!(trace.epoch_durable_base(3), None);
        assert_eq!(trace.apply_subset(3, &[]), None);
        assert_eq!(trace.apply_subset(2, &[99]), None);

        let expected_bases = [
            trace.epoch_durable_base(0).unwrap(),
            trace.epoch_durable_base(1).unwrap(),
            trace.epoch_durable_base(2).unwrap(),
        ];
        assert_eq!(expected_bases[0], base);
        assert_eq!(expected_bases[1].len(), 1024);
        assert_eq!(expected_bases[1][0..48], [0x11; 48]);
        assert_eq!(expected_bases[2].len(), 512);
        assert_eq!(expected_bases[2][0..48], [0x11; 48]);
        assert_eq!(expected_bases[2][48..96], [0x22; 48]);

        trace.for_each_state(&PowerLossConfig::default(), |state| {
            let epoch_index = state.epoch().index();
            assert_eq!(state.durable_base(), expected_bases[epoch_index].as_slice());
            assert_eq!(
                state.bytes(),
                trace
                    .apply_subset(epoch_index, state.applied_units())
                    .unwrap()
                    .as_slice()
            );
        });
    }
}
