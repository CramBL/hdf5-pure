//! Byte copies for native and little-endian numeric representations.

use alloc::vec::Vec;
use core::ptr;
#[cfg(target_endian = "little")]
use core::slice;

use hdf5_pure_core::FormatError;

/// A fixed-width numeric primitive with a padding-free representation.
///
/// This trait is sealed to [`i8`], [`i16`], [`i32`], [`i64`], [`u8`], [`u16`], [`u32`], [`u64`],
/// [`f32`], and [`f64`]. Every bit pattern is valid for each of these types.
pub trait PrimitiveBytes: Copy + sealed::Sealed {
    /// Appends the little-endian bytes of `src`, preserving the existing bytes in `dst`.
    ///
    /// Copies the native representation on little-endian targets and encodes each element on
    /// big-endian targets.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    #[cfg(target_endian = "little")]
    fn append_le(src: &[Self], dst: &mut Vec<u8>) {
        #[expect(
            unsafe_code,
            reason = "reinterprets a slice of padding-free numeric primitives as bytes without copying"
        )]
        // SAFETY: Sealing restricts `Self` to numeric primitives with initialized, padding-free
        // representations, and `size_of_val` covers exactly the live slice within one allocation.
        let bytes = unsafe { slice::from_raw_parts(src.as_ptr().cast::<u8>(), size_of_val(src)) };
        dst.extend_from_slice(bytes);
    }

    /// Appends the little-endian bytes of `src`, preserving the existing bytes in `dst`.
    ///
    /// Copies the native representation on little-endian targets and encodes each element on
    /// big-endian targets.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    #[cfg(target_endian = "big")]
    fn append_le(src: &[Self], dst: &mut Vec<u8>);

    /// Appends `src` as native-endian values, preserving the existing elements of `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataSizeMismatch`] if `src` contains an incomplete element.
    /// On error, `dst` is unchanged.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    fn append_native(src: &[u8], dst: &mut Vec<Self>) -> Result<(), FormatError> {
        let remainder = src.len() % size_of::<Self>();
        if remainder != 0 {
            return Err(FormatError::DataSizeMismatch {
                expected: src.len() - remainder,
                actual: src.len(),
            });
        }

        let count = src.len() / size_of::<Self>();
        let len = dst.len();
        dst.reserve(count);
        #[expect(
            unsafe_code,
            reason = "copies raw bytes into reserved vector capacity without intermediate zeroing"
        )]
        // SAFETY: `reserve` provides `src.len()` writable bytes disjoint from `src`.
        unsafe {
            ptr::copy_nonoverlapping(
                src.as_ptr(),
                dst.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                src.len(),
            );
        }
        #[expect(
            unsafe_code,
            reason = "commits the elements initialized by the copy above"
        )]
        // SAFETY: The copy filled `count` elements of the reserved capacity with valid values.
        unsafe {
            dst.set_len(len + count);
        }
        Ok(())
    }
}

macro_rules! impl_primitive_bytes {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl PrimitiveBytes for $ty {
                #[cfg(target_endian = "big")]
                fn append_le(src: &[Self], dst: &mut Vec<u8>) {
                    dst.reserve(size_of_val(src));
                    for &value in src {
                        dst.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        )+
    };
}

impl_primitive_bytes!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);

mod sealed {
    #[expect(
        unnameable_types,
        reason = "the private supertrait prevents implementations outside the supported numeric primitives"
    )]
    pub trait Sealed {}
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::FormatError;
    use rstest::rstest;

    use crate::primitive_bytes::PrimitiveBytes;

    macro_rules! primitive_bytes_test {
        ($name:ident, $ty:ty, $samples:expr) => {
            #[rstest]
            #[case::empty(0)]
            #[case::single(1)]
            #[case::multiple(17)]
            #[cfg_attr(not(miri), case::large(65_536))]
            fn $name(#[case] count: usize) {
                let samples: &[$ty] = &$samples;
                let values: Vec<_> = samples.iter().copied().cycle().take(count).collect();
                let expected_le: Vec<_> = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                let mut bytes = vec![0xA5];
                <$ty>::append_le(&values, &mut bytes);
                assert_eq!(&bytes[1..], expected_le);
                assert_eq!(bytes[0], 0xA5);

                let raw_native: Vec<_> = values
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect();
                let mut dst = vec![samples[0]];
                <$ty>::append_native(&raw_native, &mut dst).unwrap();
                let expected_ne: Vec<_> = core::iter::once(samples[0])
                    .chain(values)
                    .flat_map(<$ty>::to_ne_bytes)
                    .collect();
                assert_eq!(
                    dst.into_iter()
                        .flat_map(<$ty>::to_ne_bytes)
                        .collect::<Vec<_>>(),
                    expected_ne,
                );
            }
        };
    }

    primitive_bytes_test!(append_i8, i8, [i8::MIN, 0, i8::MAX]);
    primitive_bytes_test!(append_i16, i16, [i16::MIN, 0, i16::MAX]);
    primitive_bytes_test!(append_i32, i32, [i32::MIN, 0, i32::MAX]);
    primitive_bytes_test!(append_i64, i64, [i64::MIN, 0, i64::MAX]);
    primitive_bytes_test!(append_u8, u8, [0, 1, u8::MAX]);
    primitive_bytes_test!(append_u16, u16, [0, 1, u16::MAX]);
    primitive_bytes_test!(append_u32, u32, [0, 1, u32::MAX]);
    primitive_bytes_test!(append_u64, u64, [0, 1, u64::MAX]);
    primitive_bytes_test!(
        append_f32,
        f32,
        [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            f32::from_bits(0x7FC0_1234),
            f32::from_bits(0x7F80_1234),
            f32::from_bits(0xFFC0_5678),
        ]
    );
    primitive_bytes_test!(
        append_f64,
        f64,
        [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            f64::from_bits(0x7FF8_0000_0000_1234),
            f64::from_bits(0x7FF0_0000_0000_1234),
            f64::from_bits(0xFFF8_0000_0000_5678),
        ]
    );

    #[test]
    fn append_native_rejects_incomplete_elements_without_mutating_dst() {
        fn check_incomplete<T: PrimitiveBytes + PartialEq + core::fmt::Debug>(initial: T) {
            let width = size_of::<T>();
            let raw = vec![0u8; width + 1];
            let mut dst = vec![initial];
            assert_eq!(
                T::append_native(&raw, &mut dst).unwrap_err(),
                FormatError::DataSizeMismatch {
                    expected: width,
                    actual: width + 1,
                }
            );
            assert_eq!(dst, [initial]);
        }

        check_incomplete(0i16);
        check_incomplete(0i32);
        check_incomplete(0i64);
        check_incomplete(0u16);
        check_incomplete(0u32);
        check_incomplete(0u64);
        check_incomplete(0.0f32);
        check_incomplete(0.0f64);
    }
}
