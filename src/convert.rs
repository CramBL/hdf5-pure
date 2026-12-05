pub use hdf5_pure_format::__private::Narrow;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::slice_range;

#[cfg(test)]
pub(crate) fn nz(value: usize) -> core::num::NonZeroUsize {
    core::num::NonZeroUsize::new(value).expect("a test's element size is non-zero")
}
