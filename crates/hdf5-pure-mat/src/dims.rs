//! Dimension conversions between Rust extents, MATLAB shapes, and HDF5 storage shapes.
//!
//! HDF5 stores datasets in row-major order and MATLAB interprets them in column-major order, so a
//! MATLAB matrix of shape `[rows, cols]` has HDF5 storage shape `[cols, rows]`.

use alloc::vec;
use alloc::vec::Vec;

use crate::options::OneDimensionalMode;

/// Stack buffer capacity for HDF5 storage dimensions in [`storage_dims_u64`].
pub(crate) const STORAGE_DIMS_BUF_LEN: usize = 8;

/// Returns the two-dimensional MATLAB shape for a 1-D vector of length `len`.
///
/// Returns `[0, 0]` when `len` is zero under either `mode`, matching MATLAB's canonical empty
/// array `[]`.
#[inline]
pub(crate) fn vector_dims(len: usize, mode: OneDimensionalMode) -> [usize; 2] {
    if len == 0 {
        return [0, 0];
    }
    match mode {
        OneDimensionalMode::ColumnVector => [len, 1],
        OneDimensionalMode::RowVector => [1, len],
    }
}

/// Normalizes Rust `extents` into a MATLAB dimension vector of rank at least 2.
///
/// Empty `extents` map to `[1, 1]`, 1-D `extents` follow [`vector_dims`], and higher ranks are
/// returned unchanged.
#[inline]
pub(crate) fn matrix_dims(extents: &[usize], mode: OneDimensionalMode) -> Vec<usize> {
    match extents {
        [] => vec![1, 1],
        [len] => vector_dims(*len, mode).to_vec(),
        _ => extents.to_vec(),
    }
}

/// Converts MATLAB dimensions into HDF5 storage dimensions inside `buf` and returns the filled
/// prefix.
///
/// Pads ranks below 2 with leading `1`s (`[]` becomes `[1, 1]` and `[n]` becomes `[1, n]`) and
/// reverses higher ranks from column-major to row-major order.
///
/// # Panics
///
/// Panics if `buf.len()` is less than `matlab_dims.len().max(2)`.
#[inline]
pub(crate) fn storage_dims_u64_into<'a>(matlab_dims: &[usize], buf: &'a mut [u64]) -> &'a [u64] {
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
        for (i, &dim) in matlab_dims.iter().enumerate() {
            buf[n - 1 - i] = dim as u64;
        }
    }
    &buf[..n]
}

/// Converts MATLAB dimensions into an owned HDF5 storage shape vector.
///
/// Applies the same padding and axis reversal as [`storage_dims_u64_into`].
#[inline]
pub(crate) fn storage_dims_u64(matlab_dims: &[usize]) -> Vec<u64> {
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
    use alloc::vec;

    use super::*;

    #[test]
    fn vector_dims_orients_nonempty_and_normalizes_empty_vectors() {
        assert_eq!(vector_dims(5, OneDimensionalMode::ColumnVector), [5, 1]);
        assert_eq!(vector_dims(5, OneDimensionalMode::RowVector), [1, 5]);
        assert_eq!(vector_dims(0, OneDimensionalMode::ColumnVector), [0, 0]);
        assert_eq!(vector_dims(0, OneDimensionalMode::RowVector), [0, 0]);
    }

    #[test]
    fn matrix_dims_maps_scalar_vector_and_multidimensional_extents() {
        assert_eq!(
            matrix_dims(&[], OneDimensionalMode::ColumnVector),
            vec![1, 1]
        );
        assert_eq!(
            matrix_dims(&[7], OneDimensionalMode::ColumnVector),
            vec![7, 1]
        );
        assert_eq!(matrix_dims(&[7], OneDimensionalMode::RowVector), vec![1, 7]);
        assert_eq!(
            matrix_dims(&[3, 4], OneDimensionalMode::ColumnVector),
            vec![3, 4]
        );
    }

    #[test]
    fn storage_dims_u64_into_pads_and_reverses_dimensions() {
        let mut buf = [0u64; STORAGE_DIMS_BUF_LEN];
        assert_eq!(storage_dims_u64_into(&[], &mut buf), &[1u64, 1]);
        assert_eq!(storage_dims_u64_into(&[5], &mut buf), &[1u64, 5]);
        assert_eq!(storage_dims_u64_into(&[3, 4], &mut buf), &[4u64, 3]);
        assert_eq!(storage_dims_u64_into(&[2, 3, 4], &mut buf), &[4u64, 3, 2]);
    }

    #[test]
    fn storage_dims_u64_pads_and_reverses_stack_and_heap_ranks() {
        assert_eq!(storage_dims_u64(&[5]), vec![1u64, 5]);
        assert_eq!(storage_dims_u64(&[3, 4]), vec![4u64, 3]);
        assert_eq!(storage_dims_u64(&[2, 3, 4]), vec![4u64, 3, 2]);
        assert_eq!(
            storage_dims_u64(&[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            vec![9u64, 8, 7, 6, 5, 4, 3, 2, 1]
        );
    }
}
