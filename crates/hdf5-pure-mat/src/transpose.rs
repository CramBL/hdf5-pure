//! Cache-tiled 2-D row-major to column-major matrix transposition.

use alloc::vec::Vec;

/// Transposes a `rows` by `cols` row-major slice of scalars into column-major order.
///
/// # Panics
///
/// Panics if `rows * cols` overflows `usize` or if `row_major.len() != rows * cols`.
#[inline]
pub(crate) fn transpose_scalars<T: Copy>(rows: usize, cols: usize, row_major: &[T]) -> Vec<T> {
    transpose_2d(rows, cols, row_major)
}

/// Transposes a `rows` by `cols` row-major slice of `(real, imag)` pairs into column-major order.
///
/// # Panics
///
/// Panics if `rows * cols` overflows `usize` or if `row_major.len() != rows * cols`.
#[inline]
pub(crate) fn transpose_pairs<T: Copy>(
    rows: usize,
    cols: usize,
    row_major: &[(T, T)],
) -> Vec<(T, T)> {
    transpose_2d(rows, cols, row_major)
}

fn transpose_2d<T: Copy>(rows: usize, cols: usize, row_major: &[T]) -> Vec<T> {
    let total = rows.checked_mul(cols);
    assert!(
        total.is_some(),
        "transpose: rows * cols overflows usize ({rows}x{cols})"
    );
    #[expect(
        clippy::expect_used,
        reason = "the assertion immediately above panics when rows * cols overflows usize"
    )]
    let total = total.expect("checked above");
    assert_eq!(
        row_major.len(),
        total,
        "transpose: source length {} does not match {rows}x{cols} = {total}",
        row_major.len()
    );
    let mut out: Vec<T> = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }

    let dst = out.as_mut_ptr();
    for cb in (0..cols).step_by(TILE_SIZE) {
        let c_end = (cb + TILE_SIZE).min(cols);
        for rb in (0..rows).step_by(TILE_SIZE) {
            let r_end = (rb + TILE_SIZE).min(rows);
            for r in rb..r_end {
                let src_row_base = r * cols;
                for c in cb..c_end {
                    let value = row_major[src_row_base + c];
                    #[expect(
                        unsafe_code,
                        reason = "computes the destination slot pointer within reserved output capacity"
                    )]
                    // SAFETY: `c < cols` and `r < rows` place the index within the capacity.
                    let slot = unsafe { dst.add(c * rows + r) };
                    #[expect(
                        unsafe_code,
                        reason = "writes each transposed element directly into uninitialized capacity"
                    )]
                    // SAFETY: `slot` is an aligned element of `out` that nothing borrows.
                    unsafe {
                        slot.write(value);
                    }
                }
            }
        }
    }
    #[expect(
        unsafe_code,
        reason = "commits the fully initialized transposed output buffer"
    )]
    // SAFETY: every index in `0..total` was initialized once because `(r, c) -> c * rows + r` is a
    // bijection onto `0..total`.
    unsafe {
        out.set_len(total);
    }
    out
}

const TILE_SIZE: usize = 32;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;
    use crate::matrix::Matrix;

    fn transpose_reference<T: Copy>(rows: usize, cols: usize, row_major: &[T]) -> Vec<T> {
        let mut out = Vec::with_capacity(rows * cols);
        for c in 0..cols {
            for r in 0..rows {
                out.push(row_major[r * cols + c]);
            }
        }
        out
    }

    const SHAPES: &[(usize, usize)] = &[
        (0, 0),
        (0, 5),
        (5, 0),
        (1, 1),
        (1, 7),
        (7, 1),
        (3, 4),
        (32, 32),
        (33, 32),
        (32, 33),
        (33, 47),
        (65, 3),
    ];

    const WRAPS_TO_FOUR: usize = usize::MAX / 4 + 2;

    #[test]
    fn transpose_scalars_matches_reference_across_tile_boundaries() {
        for &(rows, cols) in SHAPES {
            let count = u32::try_from(rows * cols).unwrap();
            let src: Vec<u32> = (0..count).collect();
            assert_eq!(
                transpose_scalars(rows, cols, &src),
                transpose_reference(rows, cols, &src),
                "shape {rows}x{cols}"
            );
        }
    }

    #[test]
    fn transpose_pairs_matches_reference_across_tile_boundaries() {
        for &(rows, cols) in SHAPES {
            let src: Vec<(f64, f64)> = (0..rows * cols).map(|i| (i as f64, -(i as f64))).collect();
            assert_eq!(
                transpose_pairs(rows, cols, &src),
                transpose_reference(rows, cols, &src),
                "shape {rows}x{cols}"
            );
        }
    }

    #[test]
    fn transpose_returns_empty_vec_for_zero_element_shapes() {
        assert!(transpose_scalars::<u8>(0, 0, &[]).is_empty());
        assert!(transpose_pairs::<f64>(4, 0, &[]).is_empty());
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn transpose_scalars_panics_when_dimensions_overflow_usize() {
        let src = vec![0u8; 4];
        transpose_scalars(WRAPS_TO_FOUR, 4, &src);
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn matrix_from_row_major_panics_when_dimensions_overflow_usize() {
        drop(Matrix::from_row_major(WRAPS_TO_FOUR, 4, vec![0u8; 4]));
    }
}
