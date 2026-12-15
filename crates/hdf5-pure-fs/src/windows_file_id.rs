//! The identifiers of an open Windows file, and the comparison of two files by them.

/// The usable identifiers of one open file: the 64-bit one, the 128-bit one, or both, each paired
/// with its volume serial number.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowsFileId {
    bits_64: Option<(u32, u64)>,
    bits_128: Option<(u64, [u8; 16])>,
}

impl WindowsFileId {
    /// Returns the identifiers that are usable, or `None` if neither is.
    pub(crate) fn new(bits_64: (u32, u64), bits_128: Option<(u64, [u8; 16])>) -> Option<Self> {
        // "64-bit file ID" and "128-bit file ID" of MS-FSCC: an identifier of all zero or all one
        // bits is to be ignored.
        let id = Self {
            bits_64: Some(bits_64).filter(|(_, index)| !matches!(*index, 0 | u64::MAX)),
            bits_128: bits_128.filter(|(_, id)| *id != [0; 16] && *id != [u8::MAX; 16]),
        };
        (id.bits_64.is_some() || id.bits_128.is_some()).then_some(id)
    }

    /// Returns `true` if both files have equal 128-bit identifiers, or, if either file has none,
    /// equal 64-bit identifiers.
    pub(crate) fn is_same_file(self, other: Self) -> bool {
        // The 128-bit query can succeed through one handle to a file and fail through another.
        match (self.bits_128, other.bits_128) {
            (Some(id), Some(other)) => id == other,
            _ => self.bits_64.is_some() && self.bits_64 == other.bits_64,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::WindowsFileId;

    const NARROW: (u32, u64) = (7, 11);
    const WIDE: (u64, [u8; 16]) = (7, [11; 16]);

    #[rstest]
    #[case::equal_128_bit(NARROW, Some(WIDE), NARROW, Some(WIDE), true)]
    #[case::equal_64_bit_different_128_bit(NARROW, Some(WIDE), NARROW, Some((7, [12; 16])), false)]
    #[case::equal_128_bit_different_volume(NARROW, Some(WIDE), NARROW, Some((8, [11; 16])), false)]
    #[case::equal_128_bit_without_64_bit((7, u64::MAX), Some(WIDE), (7, u64::MAX), Some(WIDE), true)]
    #[case::equal_64_bit(NARROW, None, NARROW, None, true)]
    #[case::different_64_bit(NARROW, None, (7, 12), None, false)]
    #[case::equal_64_bit_different_volume(NARROW, None, (8, 11), None, false)]
    #[case::equal_64_bit_with_one_128_bit(NARROW, Some(WIDE), NARROW, None, true)]
    #[case::different_64_bit_with_one_128_bit(NARROW, Some(WIDE), (7, 12), None, false)]
    #[case::unsupported_128_bit(NARROW, Some((7, [0; 16])), (7, 12), Some((7, [0; 16])), false)]
    #[case::unestablished_64_bit((7, u64::MAX), Some(WIDE), (7, 12), None, false)]
    fn is_same_file_compares_the_widest_identifier_both_files_have(
        #[case] narrow: (u32, u64),
        #[case] wide: Option<(u64, [u8; 16])>,
        #[case] other_narrow: (u32, u64),
        #[case] other_wide: Option<(u64, [u8; 16])>,
        #[case] expected: bool,
    ) {
        let id = WindowsFileId::new(narrow, wide).unwrap();
        let other = WindowsFileId::new(other_narrow, other_wide).unwrap();
        assert_eq!(id.is_same_file(other), expected);
        assert_eq!(other.is_same_file(id), expected);
    }

    #[rstest]
    #[case::unsupported(0, Some([0; 16]))]
    #[case::unestablished(u64::MAX, Some([u8::MAX; 16]))]
    #[case::unsupported_64_bit_without_128_bit(0, None)]
    fn new_returns_none_without_a_usable_identifier(
        #[case] index: u64,
        #[case] id: Option<[u8; 16]>,
    ) {
        assert!(WindowsFileId::new((7, index), id.map(|id| (7, id))).is_none());
    }
}
