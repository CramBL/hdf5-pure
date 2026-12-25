//! Dataset fill value write time policies.

/// The policy for when to write the fill value to dataset storage.
///
/// The fill value write time is stored in a dataset's fill value message. libhdf5 calls
/// this setting `H5D_fill_time_t` and sets it with `H5Pset_fill_time`.
///
/// The policy is defined in "The Data Storage - Fill Value Message" of the [format specification,
/// version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::FillTime;
///
/// assert_eq!(FillTime::default(), FillTime::IfSet);
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum FillTime {
    /// Always writes the fill value when storage space is allocated.
    ///
    /// libhdf5 calls this value `H5D_FILL_TIME_ALLOC`.
    Alloc,
    /// Never writes the fill value to storage.
    ///
    /// libhdf5 calls this value `H5D_FILL_TIME_NEVER`.
    Never,
    /// Writes the fill value when storage space is allocated only if the caller defines a fill value.
    ///
    /// libhdf5 calls this value `H5D_FILL_TIME_IFSET`.
    #[default]
    IfSet,
}

#[cfg(test)]
mod tests {
    use core::hash::{Hash as _, Hasher as _};
    use std::hash::DefaultHasher;

    use super::*;

    #[test]
    fn default_is_if_set() {
        assert_eq!(FillTime::default(), FillTime::IfSet);
    }

    #[test]
    fn hash_matches_equality() {
        for policy in [FillTime::Alloc, FillTime::Never, FillTime::IfSet] {
            let mut left = DefaultHasher::new();
            policy.hash(&mut left);
            let mut right = DefaultHasher::new();
            policy.hash(&mut right);
            assert_eq!(left.finish(), right.finish());
        }
    }
}
