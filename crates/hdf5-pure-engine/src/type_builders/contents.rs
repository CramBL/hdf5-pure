use hdf5_pure_core::Datatype;

use crate::dataset_request::{PreparedElements, PreparedStorage};
use crate::error::FormatError;

use super::DatasetBuilder;

/// The datatype and storage that the setters of a [`DatasetBuilder`] stage, or their deferred
/// error.
pub(crate) enum DatasetContents {
    DatatypeOnly(Datatype),
    /// The deferred error of a failed or conflicting call.
    Invalid {
        /// The kind of call that replaces the error, or `None` if the error is permanent.
        replaced_by: Option<ReplaceableKind>,
        error: FormatError,
    },
    Staged {
        datatype: Datatype,
        storage: PreparedStorage,
    },
}

impl DatasetContents {
    /// Returns the kind of call that replaces these contents, or `None` if no single kind does.
    fn replaceable_kind(&self) -> Option<ReplaceableKind> {
        match self {
            Self::DatatypeOnly(_) => None,
            Self::Invalid { replaced_by, .. } => *replaced_by,
            Self::Staged { storage, .. } => match storage {
                PreparedStorage::Elements(PreparedElements::Bytes(_)) => {
                    Some(ReplaceableKind::ElementData)
                }
                PreparedStorage::Elements(PreparedElements::Unallocated) => {
                    Some(ReplaceableKind::Declaration)
                }
                PreparedStorage::Chunks(_) | PreparedStorage::Produced(_) => None,
            },
        }
    }
}

/// The kind of a setter call whose contents a later call of the same kind replaces.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum ReplaceableKind {
    Declaration,
    ElementData,
}

impl DatasetBuilder {
    /// Stages `contents`, or a permanent error if they conflict with the staged contents.
    pub(crate) fn stage_contents(&mut self, contents: DatasetContents) -> &mut Self {
        let kind = contents.replaceable_kind();
        self.contents = Some(match (self.contents.take(), contents) {
            (None | Some(DatasetContents::DatatypeOnly(_)), contents) => contents,
            (Some(previous), contents) if kind.is_some() && previous.replaceable_kind() == kind => {
                contents
            }
            (Some(DatasetContents::Invalid { error, .. }), _)
            | (_, DatasetContents::Invalid { error, .. }) => DatasetContents::Invalid {
                replaced_by: None,
                error,
            },
            _ => DatasetContents::Invalid {
                replaced_by: None,
                error: FormatError::ConflictingDatasetStorage,
            },
        });
        self
    }
}
