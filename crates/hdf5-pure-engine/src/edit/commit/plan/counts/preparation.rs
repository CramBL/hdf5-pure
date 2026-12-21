//! Original count preflight and retirement inputs for prepared tree edits.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_space::__private::FreeClass;

use super::OwnedCountProjection;
use crate::edit::WriteEngine;
use crate::edit::analysis::counts::{CopyUsersError, CopyUsersUnion, CountEvidenceError};
use crate::edit::analysis::{
    AnalysisPhase, CountHandoffError, CountPreflightError, CountProtectionError, NetCountError,
    OriginalOwnerFacts, ProtectedCounts,
};
use crate::edit::commit::plan::Node;
use crate::edit::staging::StagedEdits;
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;

pub(in crate::edit::commit) enum PreparedTreeCounts {
    Complete(ProtectedCounts),
    Unavailable,
}

impl PreparedTreeCounts {
    fn input_error(error: EditInputError) -> Error {
        match error {
            EditInputError::Copy(error) => error,
            EditInputError::Users(CopyUsersError::Address(error))
            | EditInputError::Counts(NetCountError::Association(CopyUsersError::Address(error))) => {
                error.into()
            }
            EditInputError::Counts(NetCountError::Evidence(CountEvidenceError::Contradiction(
                error,
            ))) => Error::InconsistentReferenceCount {
                address: error.object.header_address().get(),
                observed: error.observed,
                minimum: error.minimum,
            },
            EditInputError::Counts(NetCountError::Evidence(
                CountEvidenceError::Source(error) | CountEvidenceError::Topology(error),
            )) => error.into(),
            EditInputError::Counts(NetCountError::Arithmetic(_))
            | EditInputError::Users(CopyUsersError::Overflow) => {
                Error::EditUnsupported("the planned reference count does not fit its stored field")
            }
            EditInputError::IncompleteCopy => {
                Error::EditUnsupported("the copy's committed-datatype users cannot be established")
            }
            error => {
                FormatError::Internal(format!("invalid count preparation inputs: {error:?}")).into()
            }
        }
    }
}

pub(in crate::edit::commit::plan) enum CountedPreparation {
    Complete {
        original: OriginalOwnerFacts,
        protected: ProtectedCounts,
    },
    Unavailable,
}

impl CountedPreparation {
    pub(in crate::edit::commit::plan) fn prepare(
        engine: &WriteEngine,
        phase: &mut AnalysisPhase<'_>,
        groups: &mut BTreeMap<ObjectPathBuf, Node>,
        staged: &StagedEdits,
    ) -> Result<Self, Error> {
        let facts = match count_inputs(engine, phase, groups, staged) {
            Ok(facts) => facts,
            Err(EditInputError::IncompleteCounts) => return Ok(Self::Unavailable),
            Err(error) => return Err(PreparedTreeCounts::input_error(error)),
        };
        let preflight = facts
            .preflight(
                engine,
                groups.values().flat_map(|node| {
                    node.prepared
                        .replaces
                        .iter()
                        .map(|replacement| replacement.source())
                        .chain(node.prepared.writes.iter().map(|write| &write.source))
                }),
            )
            .map_err(|error| match error {
                CountPreflightError::Protection(CountProtectionError::Source(error)) => {
                    error.into()
                }
                CountPreflightError::Protection(CountProtectionError::Publication(error)) => error,
                _ => Error::EditUnsupported(
                    "the original reference-count updates cannot be protected",
                ),
            })?;
        let proof = OwnedCountProjection::prepare(
            preflight.counts(),
            groups.values_mut().map(|node| &mut node.prepared),
        )
        .map_err(|error| {
            FormatError::Internal(format!("invalid local count projection: {error:?}"))
        })?
        .apply()
        .map_err(|error| FormatError::Internal(format!("invalid local count update: {error:?}")))?;
        let (facts, protected) = preflight.into_parts(proof).map_err(|error| {
            FormatError::Internal(format!("invalid count projection proof: {error:?}"))
        })?;
        Ok(Self::Complete {
            original: facts,
            protected,
        })
    }

    pub(in crate::edit::commit::plan) fn into_tree(self) -> TreeCountInputs {
        match self {
            Self::Complete {
                original,
                protected,
            } => {
                let retirement = original.into_storage().into_allocations();
                TreeCountInputs {
                    counts: PreparedTreeCounts::Complete(protected),
                    retirement,
                }
            }
            Self::Unavailable => TreeCountInputs {
                counts: PreparedTreeCounts::Unavailable,
                retirement: Vec::new(),
            },
        }
    }
}

pub(in crate::edit::commit::plan) struct TreeCountInputs {
    pub(in crate::edit::commit::plan) counts: PreparedTreeCounts,
    pub(in crate::edit::commit::plan) retirement: Vec<(FileRange, FreeClass)>,
}

fn count_inputs(
    engine: &WriteEngine,
    phase: &mut AnalysisPhase<'_>,
    groups: &BTreeMap<ObjectPathBuf, Node>,
    staged: &StagedEdits,
) -> Result<OriginalOwnerFacts, EditInputError> {
    for (_, copy) in staged.cross_copies() {
        copy.require_foreign_datatype_users_absent()
            .map_err(EditInputError::Copy)?;
    }
    let mut added = CopyUsersUnion::new();
    for (_, copy) in groups.values().flat_map(|node| &node.prepared.copies) {
        let users = phase.copy_users(copy).map_err(EditInputError::Copy)?;
        added = added
            .add(phase, users.as_ref())
            .map_err(EditInputError::Users)?
            .ok_or(EditInputError::IncompleteCopy)?;
    }
    phase
        .net_count_plan(
            groups.values().flat_map(|node| &node.prepared.deletes),
            &added.finish(),
        )
        .map_err(EditInputError::Counts)?
        .ok_or(EditInputError::IncompleteCounts)?
        .original_owners(engine)
        .map_err(EditInputError::Handoff)
}

#[derive(Debug)]
enum EditInputError {
    Copy(Error),
    Counts(NetCountError),
    Handoff(CountHandoffError),
    IncompleteCopy,
    IncompleteCounts,
    Users(CopyUsersError),
}
