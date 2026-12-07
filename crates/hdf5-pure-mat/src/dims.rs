//! Dimension conversions between Rust extents, MATLAB workspace shapes, and
//! HDF5 on-disk shapes.
//!
//! HDF5 stores datasets in C (row-major) order, whereas MATLAB interprets them
//! in Fortran (column-major) order. A MATLAB matrix of shape `[rows, cols]` is
//! stored on disk with HDF5 shape `[cols, rows]`.

use super::options::OneDimensionalMode;

/// Stack scratch buffer capacity used by [`storage_dims_u64`] for shapes up to
/// this rank before allocating the output buffer directly.
pub const STORAGE_DIMS_BUF_LEN: usize = 8;

/// Returns the MATLAB shape of a 1-D vector of length `len` under `mode`.
///
/// An empty vector (`len == 0`) always returns `[0, 0]`, MATLAB's canonical
/// empty `[]`, regardless of `mode`.
#[inline]
pub fn vector_dims(len: usize, mode: OneDimensionalMode) -> [usize; 2] {
    if len == 0 {
        return [0, 0];
    }
    match mode {
        OneDimensionalMode::ColumnVector => [len, 1],
        OneDimensionalMode::RowVector => [1, len],
    }
}

/// Returns the MATLAB shape for `extents` under `mode`.
///
/// Empty `extents` map to `[1, 1]` (scalar). One-dimensional `extents` follow
/// [`vector_dims`]. Higher-dimensional `extents` are copied unchanged.
#[inline]
pub fn matrix_dims(extents: &[usize], mode: OneDimensionalMode) -> Vec<usize> {
    match extents {
        [] => vec![1, 1],
        [len] => vector_dims(*len, mode).to_vec(),
        _ => extents.to_vec(),
    }
}

/// Converts MATLAB dimensions to HDF5 storage dimensions (`u64`) in `buf` and
/// returns the populated slice.
///
/// Pads 0-D and 1-D shapes to two dimensions with `1`s and reverses the axis
/// order from MATLAB column-major to HDF5 row-major.
///
/// # Panics
///
/// Panics if `buf.len()` is less than `matlab_dims.len().max(2)`.
#[inline]
pub fn storage_dims_u64_into<'a>(matlab_dims: &[usize], buf: &'a mut [u64]) -> &'a [u64] {
    let n = matlab_dims.len().max(2);
    assert!(
        n <= buf.len(),
        "storage_dims_u64_into: need {n} slots, buf has {}",
        buf.len()
    );
    if matlab_dims.is_empty() {
        buf[0] = 1;
        buf[1] = 1;
    } else if matlab_dims.len() == 1 {
        buf[0] = 1;
        buf[1] = matlab_dims[0] as u64;
    } else {
        for (i, &d) in matlab_dims.iter().enumerate() {
            buf[n - 1 - i] = d as u64;
        }
    }
    &buf[..n]
}

/// Converts MATLAB dimensions to HDF5 storage dimensions (`u64`).
///
/// Pads 0-D and 1-D shapes to two dimensions with `1`s and reverses the axis
/// order from MATLAB column-major to HDF5 row-major.
#[inline]
pub fn storage_dims_u64(matlab_dims: &[usize]) -> Vec<u64> {
    let mut buf = [0u64; STORAGE_DIMS_BUF_LEN];
    if matlab_dims.len() > STORAGE_DIMS_BUF_LEN {
        return storage_dims_u64_heap(matlab_dims);
    }
    storage_dims_u64_into(matlab_dims, &mut buf).to_vec()
}

#[cold]
fn storage_dims_u64_heap(matlab_dims: &[usize]) -> Vec<u64> {
    let n = matlab_dims.len().max(2);
    let mut out = vec![0u64; n];
    storage_dims_u64_into(matlab_dims, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_dims_modes() {
        assert_eq!(vector_dims(5, OneDimensionalMode::ColumnVector), [5, 1]);
        assert_eq!(vector_dims(5, OneDimensionalMode::RowVector), [1, 5]);
    }

    #[test]
    fn matrix_dims_maps_scalar_vector_and_matrix_extents() {
        assert_eq!(
            matrix_dims(&[], OneDimensionalMode::ColumnVector),
            vec![1, 1]
        );
        assert_eq!(
            matrix_dims(&[7], OneDimensionalMode::ColumnVector),
            vec![7, 1]
        );
        assert_eq!(
            matrix_dims(&[3, 4], OneDimensionalMode::ColumnVector),
            vec![3, 4]
        );
    }

    #[test]
    fn storage_dims_u64_pads_and_reverses() {
        let mut buf = [0u64; STORAGE_DIMS_BUF_LEN];
        assert_eq!(storage_dims_u64_into(&[], &mut buf), &[1u64, 1]);
        assert_eq!(storage_dims_u64_into(&[5], &mut buf), &[1u64, 5]);
        assert_eq!(storage_dims_u64_into(&[3, 4], &mut buf), &[4u64, 3]);
        assert_eq!(storage_dims_u64_into(&[2, 3, 4], &mut buf), &[4u64, 3, 2]);
    }

    #[test]
    fn storage_dims_u64_alloc_path_matches() {
        assert_eq!(storage_dims_u64(&[5]), vec![1u64, 5]);
        assert_eq!(storage_dims_u64(&[3, 4]), vec![4u64, 3]);
        assert_eq!(storage_dims_u64(&[2, 3, 4]), vec![4u64, 3, 2]);
    }
}
