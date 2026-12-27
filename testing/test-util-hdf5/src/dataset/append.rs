//! Dataset append modes and pure-Rust append helpers.

use std::path::Path;

use hdf5_pure_engine::{Dataset, Error, File, H5Element};

/// A public append API used to grow a test dataset.
#[derive(Clone, Copy, Debug)]
pub enum AppendMode {
    /// An appender that borrows the dataset and finishes after two-element batches.
    Buffered,
    /// An immediate append of the complete input.
    Immediate,
    /// An appender that owns the dataset and finishes after two-element batches.
    OwnedBuffered,
    /// A staged append followed by a commit of the file's pending edits.
    Staged,
}

impl AppendMode {
    /// Appends `data`, finishing buffered appenders or committing staged edits before returning.
    ///
    /// Buffered modes submit two-element batches. Empty input is submitted once so that invalid
    /// element widths are reported.
    ///
    /// # Errors
    ///
    /// Returns errors from creating the appender, appending elements, finishing the appender,
    /// or committing staged edits.
    ///
    /// # Panics
    ///
    /// Panics if the append buffer's capacity exceeds [`isize::MAX`] bytes.
    pub fn append<T: H5Element>(
        self,
        file: &File,
        dataset: &mut Dataset,
        data: &[T],
    ) -> Result<(), Error> {
        match self {
            Self::Buffered => {
                let mut appender = dataset.buffered_appender()?;
                if data.is_empty() {
                    appender.append(data)?;
                }
                for batch in data.chunks(2) {
                    appender.append(batch)?;
                }
                appender.finish()
            }
            Self::Immediate => dataset.append(data),
            Self::OwnedBuffered => {
                let mut appender = dataset.clone().into_buffered_appender()?;
                if data.is_empty() {
                    appender.append(data)?;
                }
                for batch in data.chunks(2) {
                    appender.append(batch)?;
                }
                appender.finish()
            }
            Self::Staged => {
                dataset.append_staged(|append| {
                    append.append(data);
                })?;
                file.commit()
            }
        }
    }
}

/// Appends `values` to dataset `name` in place and closes the session before returning.
///
/// # Panics
///
/// Panics if opening the file or dataset, appending `values`, or closing the file fails.
#[track_caller]
pub fn pure_append<T: H5Element>(path: &Path, name: &str, values: &[T]) {
    let file = File::open_rw(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    file.dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .append(values)
        .unwrap_or_else(|e| panic!("append to {name:?} in {path:?}: {e}"));
    file.close()
        .unwrap_or_else(|e| panic!("close {path:?}: {e}"));
}

/// Appends `values` to dataset `name` through a staged append and commits the edit.
///
/// Committing a staged append rebuilds the dataset's chunk index.
///
/// # Panics
///
/// Panics if opening the file or dataset, staging the append, or committing the file fails.
#[track_caller]
pub fn pure_append_staged<T: H5Element>(path: &Path, name: &str, values: &[T]) {
    let file = File::open_rw(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    file.dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .append_staged(|builder| {
            builder.append(values);
        })
        .unwrap_or_else(|e| panic!("stage an append to {name:?} in {path:?}: {e}"));
    file.commit()
        .unwrap_or_else(|e| panic!("commit {path:?}: {e}"));
}
