//! Dataset value readers for `hdf5-pure` and libhdf5.

use std::path::Path;

use hdf5_pure_engine::File;
use hdf5_pure_engine::H5Element;

/// Returns every element of the dataset at `name`, read by `hdf5-pure`.
///
/// # Panics
///
/// Panics if the file or dataset cannot be opened, or the elements cannot be read.
#[track_caller]
pub fn read_pure<T: H5Element>(path: &Path, name: &str) -> Vec<T> {
    File::open(path)
        .unwrap_or_else(|e| panic!("open {path:?}: {e}"))
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"))
}

/// Returns every element of the dataset at `name`, read by the C library.
///
/// # Panics
///
/// Panics if the file or dataset cannot be opened, the elements cannot be read, or the file
/// cannot be closed.
#[cfg(feature = "libhdf5")]
#[track_caller]
pub fn read_libhdf5<T: libhdf5::H5Type>(path: &Path, name: &str) -> Vec<T> {
    let file = libhdf5::File::open(path).unwrap_or_else(|e| panic!("open {path:?}: {e}"));
    let values = file
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read_raw()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"));
    file.close()
        .unwrap_or_else(|e| panic!("close {path:?}: {e}"));
    values
}

/// Returns every string of the dataset at `name`, read by `hdf5-pure`.
///
/// # Panics
///
/// Panics if the file or the dataset cannot be opened, or the strings cannot be read.
#[track_caller]
pub fn read_pure_strings(path: &Path, name: &str) -> Vec<String> {
    File::open(path)
        .unwrap_or_else(|e| panic!("open {path:?}: {e}"))
        .dataset(name)
        .unwrap_or_else(|e| panic!("open {name:?} in {path:?}: {e}"))
        .read_string()
        .unwrap_or_else(|e| panic!("read {name:?} in {path:?}: {e}"))
}

/// Returns every variable-length UTF-8 string of the dataset at `name`, read by the C library.
///
/// # Panics
///
/// Panics if the file or the dataset cannot be opened, the strings cannot be read, or the file
/// cannot be closed.
#[cfg(feature = "libhdf5")]
#[track_caller]
pub fn read_libhdf5_strings(path: &Path, name: &str) -> Vec<String> {
    read_libhdf5::<libhdf5::types::VarLenUnicode>(path, name)
        .into_iter()
        .map(|string| string.as_str().to_owned())
        .collect()
}
