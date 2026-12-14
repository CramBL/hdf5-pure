use std::fmt;
use std::fs;
use std::path::Path;

use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use test_util::disk_log;
use test_util::disk_log::DiskOp;
use test_util::disk_log::IoEvent;
use test_util::disk_log::IoOutcome;
use test_util::disk_log::Recording;
use test_util::publication_order::EofChange;
use test_util::publication_order::OrderError;
use test_util::publication_order::Policy;
use test_util::publication_order::Publication;

use super::super::ordering_facts::PublicationFacts;
use super::super::support as replay_support;
use crate::File;
use crate::FileBuilder;
use crate::FileLocking;
use crate::PersistedFreeSpacePolicy;
use crate::SyncPolicy;
use crate::edit::WriteEngine;
use crate::image::WriteBuffering;
use crate::source::MetadataCacheConfig;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Buffering {
    Operation,
    Session,
    Unbuffered,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum WriteFailure {
    After,
    Before,
    Partial,
}

pub(super) struct Observation {
    pub(super) base: Vec<u8>,
    pub(super) final_bytes: Vec<u8>,
    pub(super) trace: Recording,
    expected: Vec<i32>,
    pub(super) facts: Vec<PublicationFacts>,
}

impl Observation {
    pub(super) fn new(
        base: Vec<u8>,
        final_bytes: Vec<u8>,
        trace: Recording,
        expected: Vec<i32>,
    ) -> Self {
        let facts = PublicationFacts::read(&base, &final_bytes, &trace);
        Self {
            base,
            final_bytes,
            trace,
            expected,
            facts,
        }
    }

    /// Builds [`Gate`] values with [`Recording::events`] indices from parsed [`PublicationFacts`].
    ///
    /// Includes every write event between the previous publication and the current publication in
    /// each gate's `content` list.
    pub(super) fn gates(&self) -> Vec<Gate> {
        let locate = |operation| {
            self.trace
                .events
                .iter()
                .position(|event| event.operation() == Some(operation))
                .unwrap()
        };
        let mut previous = 0;
        self.facts
            .iter()
            .map(|fact| {
                let publication = locate(fact.operation);
                let reference = fact
                    .references
                    .iter()
                    .map(|&operation| locate(operation))
                    .min()
                    .unwrap();
                let mut content: Vec<_> = fact
                    .prepared
                    .iter()
                    .map(|&operation| locate(operation))
                    .collect();
                content.extend(
                    self.trace.events[previous..publication]
                        .iter()
                        .enumerate()
                        .filter_map(|(index, event)| {
                            matches!(event, IoEvent::Write { .. }).then_some(previous + index)
                        }),
                );
                content.sort_unstable();
                content.dedup();
                previous = publication + 1;
                Gate {
                    content,
                    publication,
                    reference,
                    eof: fact.eof,
                }
            })
            .collect()
    }

    pub(super) fn assert_complete(&self, path: &Path) {
        assert!(!self.trace.events.is_empty());
        assert!(!self.trace.operations.is_empty());
        let mut replay = self.base.clone();
        let mut used = std::collections::BTreeSet::new();
        for event in &self.trace.events {
            if let Some(operation) = event.operation() {
                assert!(
                    used.insert(operation),
                    "operation {operation} is issued twice"
                );
                self.trace.operations[operation].apply(&mut replay);
            }
        }
        assert_eq!(
            used.len(),
            self.trace.operations.len(),
            "the event trace omits a byte operation"
        );
        assert_eq!(replay, self.final_bytes, "full I/O reconstruction differs");
        let before = fs::read(path).unwrap();
        let file = File::open(path).unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_i32().unwrap(),
            self.expected
        );
        file.persisted_free_sections().unwrap();
        drop(file);
        assert_eq!(
            fs::read(path).unwrap(),
            before,
            "inspection changes fixture bytes"
        );
    }

    /// Folds the publication and reference writes of `gate` into one write starting at offset 0.
    ///
    /// Updates both `self.trace` and `self.facts` so replaying the altered trace produces the same
    /// file bytes while sharing one write event for publication and reference.
    pub(super) fn coalesce_reference(&mut self, gate: &Gate) {
        let publication = self.trace.events[gate.publication].operation().unwrap();
        let reference = self.trace.events[gate.reference].operation().unwrap();
        assert!(publication < reference);
        let mut image = self.base.clone();
        for operation in &self.trace.operations[..publication] {
            operation.apply(&mut image);
        }
        self.trace.operations[publication].apply(&mut image);
        self.trace.operations[reference].apply(&mut image);
        let DiskOp::Write { offset, bytes } = &self.trace.operations[reference] else {
            panic!("the reference is a write")
        };
        let end = usize::try_from(*offset)
            .unwrap()
            .checked_add(bytes.len())
            .unwrap();
        let bytes = image[..end].to_vec();
        let length = bytes.len();
        self.trace.operations[publication] = DiskOp::Write { offset: 0, bytes };
        self.trace.operations.remove(reference);
        for fact in &mut self.facts {
            fact.fold_operation(reference, publication);
        }
        self.trace.events[gate.publication] = IoEvent::Write {
            offset: 0,
            requested: length,
            written: length,
            outcome: IoOutcome::Succeeded,
            operation: Some(publication),
        };
        self.trace.events.remove(gate.reference);
        for event in &mut self.trace.events {
            if let IoEvent::Write {
                operation: Some(operation),
                ..
            }
            | IoEvent::Resize {
                operation: Some(operation),
                ..
            } = event
                && *operation > reference
            {
                *operation -= 1;
            }
        }
    }
}

impl fmt::Debug for Observation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Observation")
            .field("base_length", &self.base.len())
            .field("final_length", &self.final_bytes.len())
            .field("events", &self.trace.events)
            .field("facts", &self.facts)
            .finish()
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Fixture {
    AppendOnly,
    Persistent {
        paged: bool,
        deferred: bool,
        filtered: bool,
    },
}

/// Indices into [`Recording::events`] for one allocation publication and its first reference.
#[derive(Debug)]
pub(super) struct Gate {
    pub(super) content: Vec<usize>,
    pub(super) publication: usize,
    pub(super) reference: usize,
    pub(super) eof: EofChange,
}

impl Gate {
    /// Checks this gate's event indices against `recording` through [`Publication::parse`].
    ///
    /// # Errors
    ///
    /// Returns an [`OrderError`] if `content` is empty, if any index is not a complete successful
    /// replayed write, if phases overlap or are out of order, if an intervening call failed, or if
    /// an intervening write is missing from `content`.
    pub(super) fn parse<'a>(
        &self,
        recording: &'a Recording,
    ) -> Result<Publication<'a>, OrderError> {
        Publication::parse(
            recording,
            &self.content,
            self.publication,
            self.reference,
            self.eof,
        )
    }
}

pub(super) fn record(
    path: &Path,
    fixture: Fixture,
    policy: SyncPolicy,
    buffering: Buffering,
    rounds: i32,
) -> Observation {
    let deferred = match fixture {
        Fixture::AppendOnly => {
            let mut builder = FileBuilder::new();
            builder.with_file_space_settings(FileSpaceSettings::new(FileSpaceStrategy::None));
            builder
                .create_dataset("d")
                .with_i32_data(&[0, 1, 2, 3])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
            builder.write(path).unwrap();
            false
        }
        Fixture::Persistent {
            paged,
            deferred,
            filtered,
        } => {
            replay_support::deferred_base(path, filtered, paged);
            if !deferred {
                let mut engine = open(path, policy, buffering);
                replay_support::append(&mut engine, 0, 4);
                drop(engine);
            }
            deferred
        }
    };
    let base = fs::read(path).unwrap();
    let mut engine = open(path, policy, buffering);
    disk_log::start();
    let start = if deferred { 0 } else { 4 };
    for round in 0..rounds {
        replay_support::append(&mut engine, start + round * 4, 4);
    }
    let trace = disk_log::finish();
    let final_bytes = engine.disk_bytes().unwrap();
    drop(engine);
    assert_eq!(
        fs::read(path).unwrap(),
        final_bytes,
        "Drop modifies completed append bytes"
    );
    let observed = Observation::new(base, final_bytes, trace, (0..start + rounds * 4).collect());
    observed.assert_complete(path);
    observed
}

pub(super) fn open(path: &Path, policy: SyncPolicy, buffering: Buffering) -> WriteEngine {
    let mut engine = WriteEngine::open_rw(
        path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Strict,
    )
    .unwrap();
    engine.set_sync_policy(policy);
    match buffering {
        Buffering::Operation => {}
        Buffering::Session => engine
            .set_write_buffering(WriteBuffering::Session {
                page_size: 4096,
                max_bytes: 65_536,
            })
            .unwrap(),
        Buffering::Unbuffered => engine
            .set_write_buffering(WriteBuffering::Unbuffered)
            .unwrap(),
    }
    engine
}

pub(super) fn oracle_policy(policy: SyncPolicy) -> Policy {
    match policy {
        SyncPolicy::Always => Policy::Always,
        SyncPolicy::OnClose => Policy::OnClose,
    }
}
