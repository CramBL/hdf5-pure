//! The path of an object in a file, parsed into the sequence of link names to walk.

use core::fmt;

pub use hdf5_pure_metadata::__private::ObjectPath;
pub(crate) use hdf5_pure_metadata::__private::ObjectPathBuf;
pub use hdf5_pure_metadata::__private::PathComponent;
pub use hdf5_pure_metadata::__private::PathComponentBuf;

use hdf5_pure_core::FormatError;

/// A writer target identified by a parsed path or an indexed source object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObjectTarget {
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
    pub fn path(&self) -> Result<&ObjectPathBuf, FormatError> {
        match self {
            Self::Path(path) => Ok(path),
            Self::SourceIndex(_) => Err(FormatError::Internal(
                "a source object index reaches a path writer".into(),
            )),
        }
    }

    pub(crate) fn into_path(self) -> Result<ObjectPathBuf, FormatError> {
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
