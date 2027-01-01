//! Fallible heap-allocation helpers.

use alloc::string::String;
use alloc::vec::Vec;

use crate::error::FormatError;

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn collect_exact_size<T>(
    iter: impl ExactSizeIterator<Item = T>,
) -> Result<Vec<T>, FormatError> {
    let mut vec = vec_with_exact_capacity(iter.len())?;
    for item in iter {
        push_vec(&mut vec, item)?;
    }
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
#[inline]
pub fn zeroed_bytes(len: usize) -> Result<Vec<u8>, FormatError> {
    filled_vec(len, 0)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn filled_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, FormatError> {
    let mut vec = Vec::new();
    resize_vec_exact(&mut vec, len, value)?;
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn vec_from_array<T, const N: usize>(values: [T; N]) -> Result<Vec<T>, FormatError> {
    let mut vec = vec_with_exact_capacity(N)?;
    for value in values {
        vec.push(value);
    }
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn copy_slice<T: Clone>(slice: &[T]) -> Result<Vec<T>, FormatError> {
    let mut vec = vec_with_exact_capacity(slice.len())?;
    vec.extend_from_slice(slice);
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn vec_with_exact_capacity<T>(capacity: usize) -> Result<Vec<T>, FormatError> {
    let mut vec = Vec::new();
    reserve_vec_exact(&mut vec, capacity)?;
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn vec_with_capacity<T>(capacity: usize) -> Result<Vec<T>, FormatError> {
    let mut vec = Vec::new();
    reserve_vec(&mut vec, capacity)?;
    Ok(vec)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn resize_vec_exact<T: Clone>(
    vec: &mut Vec<T>,
    new_len: usize,
    value: T,
) -> Result<(), FormatError> {
    if let Some(additional) = new_len.checked_sub(vec.len()) {
        reserve_vec_exact(vec, additional)?;
    }
    #[expect(
        clippy::allow_attributes,
        reason = "clippy::disallowed_methods is config-driven and only fires under alloc-gate"
    )]
    #[allow(
        clippy::disallowed_methods,
        reason = "exact capacity for new_len was reserved fallibly above"
    )]
    vec.resize(new_len, value);
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn resize_vec<T: Clone>(vec: &mut Vec<T>, new_len: usize, value: T) -> Result<(), FormatError> {
    if let Some(additional) = new_len.checked_sub(vec.len()) {
        reserve_vec(vec, additional)?;
    }
    #[expect(
        clippy::allow_attributes,
        reason = "clippy::disallowed_methods is config-driven and only fires under alloc-gate"
    )]
    #[allow(
        clippy::disallowed_methods,
        reason = "amortized capacity for new_len was reserved fallibly above"
    )]
    vec.resize(new_len, value);
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn push_vec<T>(vec: &mut Vec<T>, value: T) -> Result<(), FormatError> {
    reserve_vec(vec, 1)?;
    vec.push(value);
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn push_vec_bounded<T>(
    vec: &mut Vec<T>,
    expected_len: usize,
    value: T,
) -> Result<(), FormatError> {
    let len = vec.len();
    if vec.capacity() == len {
        let remaining = expected_len.saturating_sub(len).max(1);
        let additional = len.max(BOUNDED_GROWTH_MIN_STEP).min(remaining);
        reserve_vec_exact(vec, additional)?;
    }
    vec.push(value);
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn extend_vec_from_slice<T: Clone>(vec: &mut Vec<T>, slice: &[T]) -> Result<(), FormatError> {
    reserve_vec(vec, slice.len())?;
    vec.extend_from_slice(slice);
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn reserve_vec_exact<T>(vec: &mut Vec<T>, additional: usize) -> Result<(), FormatError> {
    if let Err(source) = vec.try_reserve_exact(additional) {
        return Err(FormatError::AllocationFailed {
            values: vec.len().saturating_add(additional),
            source,
        });
    }
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
pub fn reserve_vec<T>(vec: &mut Vec<T>, additional: usize) -> Result<(), FormatError> {
    if let Err(source) = vec.try_reserve(additional) {
        return Err(FormatError::AllocationFailed {
            values: vec.len().saturating_add(additional),
            source,
        });
    }
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
#[inline]
pub fn string_with_exact_capacity(capacity: usize) -> Result<String, FormatError> {
    let mut string = String::new();
    reserve_string_exact(&mut string, capacity)?;
    Ok(string)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
#[inline]
pub fn string_with_capacity(capacity: usize) -> Result<String, FormatError> {
    let mut string = String::new();
    reserve_string(&mut string, capacity)?;
    Ok(string)
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
#[inline]
pub fn reserve_string_exact(string: &mut String, additional: usize) -> Result<(), FormatError> {
    if let Err(source) = string.try_reserve_exact(additional) {
        return Err(FormatError::AllocationFailed {
            values: string.len().saturating_add(additional),
            source,
        });
    }
    Ok(())
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private fallible allocation helper behind #[doc(hidden)] __private"
)]
#[inline]
pub fn reserve_string(string: &mut String, additional: usize) -> Result<(), FormatError> {
    if let Err(source) = string.try_reserve(additional) {
        return Err(FormatError::AllocationFailed {
            values: string.len().saturating_add(additional),
            source,
        });
    }
    Ok(())
}

const BOUNDED_GROWTH_MIN_STEP: usize = 4;

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::error::FormatError;
    use crate::fallible_alloc;

    #[test]
    fn vec_capacity_constructors_reserve_and_report_total_target_values() {
        let exact: Vec<u32> = fallible_alloc::vec_with_exact_capacity(13).unwrap();
        assert!(exact.is_empty());
        assert_eq!(exact.capacity(), 13);

        let amortized: Vec<u32> = fallible_alloc::vec_with_capacity(13).unwrap();
        assert!(amortized.is_empty());
        assert!(amortized.capacity() >= 13);

        let err = fallible_alloc::vec_with_exact_capacity::<u32>(usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);

        let err = fallible_alloc::vec_with_capacity::<u32>(usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
    }

    #[test]
    fn zeroed_and_filled_constructors_initialize_elements_with_exact_capacity() {
        let zeros = fallible_alloc::zeroed_bytes(5).unwrap();
        assert_eq!(zeros, [0, 0, 0, 0, 0]);
        assert_eq!(zeros.capacity(), 5);

        let filled = fallible_alloc::filled_vec(4, 0xABu8).unwrap();
        assert_eq!(filled, [0xAB, 0xAB, 0xAB, 0xAB]);
        assert_eq!(filled.capacity(), 4);

        let from_array = fallible_alloc::vec_from_array([10u16, 20, 30]).unwrap();
        assert_eq!(from_array, [10, 20, 30]);
        assert_eq!(from_array.capacity(), 3);

        let copied = fallible_alloc::copy_slice(&[1i32, 2, 3, 4]).unwrap();
        assert_eq!(copied, [1, 2, 3, 4]);
        assert_eq!(copied.capacity(), 4);

        let err = fallible_alloc::zeroed_bytes(usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
    }

    #[test]
    fn reserve_vec_helpers_report_total_target_values_on_growth_failure() {
        let mut exact = vec![1u8, 2, 3];
        let request = (usize::MAX / 2) + 1;
        let err = fallible_alloc::reserve_vec_exact(&mut exact, request).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, 3 + request);
        assert_eq!(exact, [1, 2, 3]);

        let mut amortized = vec![4u8, 5];
        let err = fallible_alloc::reserve_vec(&mut amortized, usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(amortized, [4, 5]);
    }

    #[test]
    fn resize_vec_exact_preserves_existing_capacity_and_leaves_buffer_intact_on_failure() {
        let mut buf = fallible_alloc::zeroed_bytes(64).unwrap();
        buf[0] = 0xAA;
        buf[15] = 0xBB;
        let initial_ptr = buf.as_ptr();
        let initial_cap = buf.capacity();

        fallible_alloc::resize_vec_exact(&mut buf, 16, 0).unwrap();
        assert_eq!(buf.len(), 16);
        assert_eq!(buf.capacity(), initial_cap);
        assert_eq!(buf.as_ptr(), initial_ptr);
        assert_eq!(buf[0], 0xAA);
        assert_eq!(buf[15], 0xBB);

        fallible_alloc::resize_vec_exact(&mut buf, 48, 0xCC).unwrap();
        assert_eq!(buf.len(), 48);
        assert_eq!(buf.capacity(), initial_cap);
        assert_eq!(buf.as_ptr(), initial_ptr);
        assert_eq!(buf[15], 0xBB);
        assert!(buf[16..48].iter().all(|&byte| byte == 0xCC));

        let err = fallible_alloc::resize_vec_exact(&mut buf, usize::MAX, 0).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(buf.len(), 48);
        assert_eq!(buf.as_ptr(), initial_ptr);
    }

    #[test]
    fn resize_vec_grows_amortized_and_preserves_existing_capacity() {
        let mut buf = vec![1u8, 2, 3, 4];
        fallible_alloc::resize_vec(&mut buf, 12, 0).unwrap();
        assert_eq!(buf, [1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
        let cap = buf.capacity();
        let ptr = buf.as_ptr();

        fallible_alloc::resize_vec(&mut buf, 6, 0).unwrap();
        assert_eq!(buf, [1, 2, 3, 4, 0, 0]);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(buf.as_ptr(), ptr);

        let err = fallible_alloc::resize_vec(&mut buf, usize::MAX, 0).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(buf, [1, 2, 3, 4, 0, 0]);
    }

    #[test]
    fn push_and_extend_grow_amortized() {
        let mut vec = Vec::new();
        for value in 0u32..17 {
            fallible_alloc::push_vec(&mut vec, value).unwrap();
        }
        assert_eq!(vec, (0u32..17).collect::<Vec<_>>());
        assert!(vec.capacity() >= 17);

        fallible_alloc::extend_vec_from_slice(&mut vec, &[100, 200, 300]).unwrap();
        assert_eq!(vec.len(), 20);
        assert_eq!(&vec[17..], &[100, 200, 300]);
    }

    #[test]
    fn push_vec_bounded_grows_geometrically_without_exceeding_expected_len() {
        let mut vec = Vec::new();
        let expected_len = 10;
        let mut observed_capacities = Vec::new();
        for value in 0usize..expected_len {
            fallible_alloc::push_vec_bounded(&mut vec, expected_len, value).unwrap();
            if observed_capacities.last() != Some(&vec.capacity()) {
                observed_capacities.push(vec.capacity());
            }
        }
        assert_eq!(vec, (0..10).collect::<Vec<_>>());
        assert_eq!(observed_capacities, [4, 8, 10]);

        let mut small = Vec::new();
        fallible_alloc::push_vec_bounded(&mut small, 2, 10u8).unwrap();
        assert_eq!(small.capacity(), 2);
        fallible_alloc::push_vec_bounded(&mut small, 2, 20u8).unwrap();
        assert_eq!(small.capacity(), 2);
        fallible_alloc::push_vec_bounded(&mut small, 2, 30u8).unwrap();
        assert_eq!(small, [10, 20, 30]);
        assert_eq!(small.capacity(), 3);

        let mut huge_declared = Vec::new();
        fallible_alloc::push_vec_bounded(&mut huge_declared, usize::MAX, 1u8).unwrap();
        assert_eq!(huge_declared, [1]);
        assert_eq!(huge_declared.capacity(), 4);
    }

    #[test]
    fn collect_exact_size_reserves_once_and_handles_over_yielding_iterators() {
        let normal = fallible_alloc::collect_exact_size(0u32..5).unwrap();
        assert_eq!(normal, [0, 1, 2, 3, 4]);
        assert_eq!(normal.capacity(), 5);

        let over = fallible_alloc::collect_exact_size(MismatchedLenIter {
            yielded: 0,
            actual: 7,
            reported: 2,
        })
        .unwrap();
        assert_eq!(over, [0, 1, 2, 3, 4, 5, 6]);

        let under = fallible_alloc::collect_exact_size(MismatchedLenIter {
            yielded: 0,
            actual: 2,
            reported: 6,
        })
        .unwrap();
        assert_eq!(under, [0, 1]);
        assert_eq!(under.capacity(), 6);
    }

    #[test]
    fn string_capacity_helpers_reserve_and_report_total_target_values() {
        let exact = fallible_alloc::string_with_exact_capacity(11).unwrap();
        assert!(exact.is_empty());
        assert_eq!(exact.capacity(), 11);

        let amortized = fallible_alloc::string_with_capacity(11).unwrap();
        assert!(amortized.is_empty());
        assert!(amortized.capacity() >= 11);

        let mut text = String::from("abc");
        let request = (usize::MAX / 2) + 1;
        let err = fallible_alloc::reserve_string_exact(&mut text, request).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, 3 + request);
        assert_eq!(text, "abc");

        let err = fallible_alloc::reserve_string(&mut text, usize::MAX).unwrap_err();
        let FormatError::AllocationFailed { values, .. } = err else {
            panic!("expected AllocationFailed, got {err:?}");
        };
        assert_eq!(values, usize::MAX);
        assert_eq!(text, "abc");
    }

    struct MismatchedLenIter {
        yielded: usize,
        actual: usize,
        reported: usize,
    }

    impl Iterator for MismatchedLenIter {
        type Item = usize;

        fn next(&mut self) -> Option<Self::Item> {
            if self.yielded >= self.actual {
                return None;
            }
            let value = self.yielded;
            self.yielded += 1;
            Some(value)
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            let rem = self.reported.saturating_sub(self.yielded);
            (rem, Some(rem))
        }
    }

    impl ExactSizeIterator for MismatchedLenIter {}
}
