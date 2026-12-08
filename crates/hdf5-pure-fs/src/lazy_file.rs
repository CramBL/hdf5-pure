//! Deferred file creation adapter implementing [`Write`].

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

/// A [`Write`] adapter that creates its destination file on the first [`Write::write`] call.
///
/// Calling [`Write::flush`] or dropping the adapter before any write leaves the filesystem
/// untouched.
#[derive(Debug)]
pub struct LazyFile {
    path: PathBuf,
    file: Option<fs::File>,
}

impl LazyFile {
    /// Returns a deferred writer for `path` without creating or truncating the file.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            file: None,
        }
    }
}

impl Write for LazyFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let file = match &mut self.file {
            Some(f) => f,
            slot => slot.insert(fs::File::create(&self.path)?),
        };
        file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        // Flushing an unopened destination must not create or truncate it.
        match &mut self.file {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}
