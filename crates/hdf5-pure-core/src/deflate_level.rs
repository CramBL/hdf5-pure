use core::fmt;

use crate::FormatError;

/// A Deflate compression level in `0..=9`.
///
/// Numeric conversions from [`u8`] or [`u32`] return [`FormatError::InvalidDeflateLevel`] for
/// values above `9`. [`Ord`] orders levels from `0` to `9`, and [`fmt::Display`] formats the
/// numeric level. libhdf5 sets this level with `H5Pset_deflate`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum DeflateLevel {
    /// Compression level `0`, with zlib framing and no compression.
    Zero,
    /// Compression level `1`, optimized for speed.
    One,
    /// Compression level `2`.
    Two,
    /// Compression level `3`.
    Three,
    /// Compression level `4`.
    Four,
    /// Compression level `5`.
    Five,
    /// Compression level `6`.
    Six,
    /// Compression level `7`.
    Seven,
    /// Compression level `8`.
    Eight,
    /// Compression level `9`, optimized for compressed size.
    Nine,
}

impl DeflateLevel {
    /// Returns the numeric compression level.
    #[must_use]
    pub const fn get(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
            Self::Five => 5,
            Self::Six => 6,
            Self::Seven => 7,
            Self::Eight => 8,
            Self::Nine => 9,
        }
    }
}

impl TryFrom<u8> for DeflateLevel {
    type Error = FormatError;

    /// Converts a numeric compression level in `0..=9`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidDeflateLevel`] if `level` exceeds `9`.
    fn try_from(level: u8) -> Result<Self, FormatError> {
        Self::try_from(u32::from(level))
    }
}

impl TryFrom<u32> for DeflateLevel {
    type Error = FormatError;

    /// Converts a numeric compression level in `0..=9`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidDeflateLevel`] if `level` exceeds `9`.
    fn try_from(level: u32) -> Result<Self, FormatError> {
        Ok(match level {
            0 => Self::Zero,
            1 => Self::One,
            2 => Self::Two,
            3 => Self::Three,
            4 => Self::Four,
            5 => Self::Five,
            6 => Self::Six,
            7 => Self::Seven,
            8 => Self::Eight,
            9 => Self::Nine,
            _ => return Err(FormatError::InvalidDeflateLevel { level }),
        })
    }
}

impl From<DeflateLevel> for u8 {
    fn from(level: DeflateLevel) -> Self {
        level.get()
    }
}

impl fmt::Display for DeflateLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn parses_every_byte() {
        let levels = [
            DeflateLevel::Zero,
            DeflateLevel::One,
            DeflateLevel::Two,
            DeflateLevel::Three,
            DeflateLevel::Four,
            DeflateLevel::Five,
            DeflateLevel::Six,
            DeflateLevel::Seven,
            DeflateLevel::Eight,
            DeflateLevel::Nine,
        ];
        for raw in 0..=u8::MAX {
            if let Some(&level) = levels.get(usize::from(raw)) {
                assert_eq!(DeflateLevel::try_from(raw), Ok(level), "byte {raw}");
                assert_eq!(
                    DeflateLevel::try_from(u32::from(raw)),
                    Ok(level),
                    "byte {raw}"
                );
                assert_eq!(level.get(), raw, "byte {raw}");
            } else {
                assert_eq!(
                    DeflateLevel::try_from(raw),
                    Err(FormatError::InvalidDeflateLevel {
                        level: u32::from(raw)
                    }),
                    "byte {raw}"
                );
            }
        }
    }

    #[rstest]
    #[case::first_unsupported_level(10)]
    #[case::maximum_byte(u32::from(u8::MAX))]
    #[case::first_value_above_byte(256)]
    #[case::wrapping_to_level_six(262)]
    #[case::maximum_u32(u32::MAX)]
    fn rejects_invalid_metadata(#[case] level: u32) {
        assert_eq!(
            DeflateLevel::try_from(level).unwrap_err(),
            FormatError::InvalidDeflateLevel { level }
        );
    }
}
