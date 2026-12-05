//! The path of an object in a file, parsed into the sequence of link names to walk.

use core::fmt;

pub(crate) use hdf5_pure_metadata::__private::LinkName;
pub(crate) use hdf5_pure_metadata::__private::LinkNameBuf;
pub(crate) use hdf5_pure_metadata::__private::ObjectPath;
pub(crate) use hdf5_pure_metadata::__private::ObjectPathBuf;
pub(crate) use hdf5_pure_metadata::__private::SoftLinkPath;

use crate::error::FormatError;

/// A writer target identified by a parsed path or an indexed source object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ObjectTarget {
    /// Resolves the path in the file under construction.
    Path(ObjectPathBuf),
    /// Resolves an object by its source index during repacking.
    SourceIndex(usize),
}

impl ObjectTarget {
    /// Returns the parsed path for a writer that requires path-based targets.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] for a source-index target.
    pub(crate) fn path(&self) -> Result<&ObjectPathBuf, FormatError> {
        match self {
            Self::Path(path) => Ok(path),
            Self::SourceIndex(_) => Err(FormatError::Internal(
                "a source object index reaches a path writer".into(),
            )),
        }
    }
}

impl fmt::Display for ObjectTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Path(path) => path.fmt(formatter),
            Self::SourceIndex(index) => write!(formatter, "source object {index}"),
        }
    }
}
