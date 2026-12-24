use std::io;
use std::path::Path;

/// The error of opening, locking, reading, truncating, or writing a file at a path.
///
/// [`SameAsSource`](Self::SameAsSource) and [`WouldBlock`](Self::WouldBlock) hold the path that
/// the caller passed.
#[derive(Debug)]
pub enum FileError<'a> {
    /// An OS I/O error.
    Io(io::Error),
    /// The file at the path is the file the output is read from.
    SameAsSource(&'a Path),
    /// Another handle holds a conflicting lock on the file at the path.
    WouldBlock(&'a Path),
}

impl From<io::Error> for FileError<'_> {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
