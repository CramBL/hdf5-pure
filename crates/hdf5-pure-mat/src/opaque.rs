//! Typed `serde` views for decoded MATLAB MCOS opaque value classes.
//!
//! Each struct deserializes from the decoded representation of a MATLAB `datetime`, `duration`,
//! `categorical`, or enumeration variable and exposes both the stored fields and derived helper
//! methods.

use alloc::string::String;
use alloc::vec::Vec;

use serde::Deserialize;

/// Decoded MATLAB `datetime` array.
///
/// MATLAB stores each instant as milliseconds since the Unix epoch (`1970-01-01T00:00:00Z`) in a
/// two-part double-double representation: [`Self::millis_utc`] plus [`Self::sub_ms`]. `NaT`
/// elements appear as `NaN` in `millis_utc`. [`Self::tz`] and [`Self::fmt`] are display metadata
/// and do not shift the stored instants.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MatDatetime {
    /// Milliseconds since `1970-01-01T00:00:00Z` per element in row-major order.
    pub millis_utc: Vec<f64>,
    /// Sub-millisecond double-double residual per element, aligned with [`Self::millis_utc`].
    #[serde(default)]
    pub sub_ms: Vec<f64>,
    /// Time-zone identifier when the MATLAB `datetime` is zoned.
    #[serde(default)]
    pub tz: Option<String>,
    /// MATLAB display format string, if present.
    #[serde(default)]
    pub fmt: Option<String>,
}

impl MatDatetime {
    /// Returns each element's timestamp in nanoseconds since `1970-01-01T00:00:00Z`.
    ///
    /// Computes `(millis_utc + sub_ms) * 1e6` for each element, substituting `0.0` where
    /// [`Self::sub_ms`] has no entry. Read [`Self::millis_utc`] and [`Self::sub_ms`] directly for
    /// lossless sub-millisecond precision. At modern timestamps `sub_ms` is below the `f64` ULP of
    /// `millis_utc` and does not affect the sum.
    #[must_use]
    pub fn nanoseconds(&self) -> Vec<f64> {
        self.millis_utc
            .iter()
            .enumerate()
            .map(|(i, &millis)| {
                let sub = self.sub_ms.get(i).copied().unwrap_or(0.0);
                (millis + sub) * 1e6
            })
            .collect()
    }
}

/// Decoded MATLAB `duration` array.
///
/// Stores each duration in milliseconds in [`Self::millis`]. The optional [`Self::fmt`] field
/// holds the MATLAB display unit and does not change the stored values.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MatDuration {
    /// Length of each element in milliseconds in row-major order.
    pub millis: Vec<f64>,
    /// MATLAB display unit (`s`, `m`, `h`, `d`, or `y`), if present.
    #[serde(default)]
    pub fmt: Option<String>,
}

impl MatDuration {
    /// Returns each element's length in seconds (`millis / 1000.0`).
    #[must_use]
    pub fn seconds(&self) -> Vec<f64> {
        self.millis.iter().map(|&m| m / 1000.0).collect()
    }
}

/// Decoded MATLAB `categorical` array.
///
/// [`Self::codes`] stores one 1-based category index per element (`0` represents `<undefined>`),
/// indexing into [`Self::categories`] at `code - 1`.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct MatCategorical {
    /// One-based category index per element in row-major order (`0` represents `<undefined>`).
    pub codes: Vec<u32>,
    /// Category label pool indexed by `code - 1`.
    pub categories: Vec<String>,
    /// Whether the MATLAB categorical array is ordinal.
    #[serde(default)]
    pub is_ordinal: bool,
    /// Whether the category set is protected against implicit additions.
    #[serde(default)]
    pub is_protected: bool,
}

impl MatCategorical {
    /// Resolves each code in [`Self::codes`] to its category label.
    ///
    /// Returns `None` for `<undefined>` elements (code `0`) and for codes outside
    /// `1..=self.categories.len()`.
    #[must_use]
    pub fn labels(&self) -> Vec<Option<String>> {
        self.codes
            .iter()
            .map(|&code| {
                if code == 0 {
                    None
                } else {
                    usize::try_from(code - 1)
                        .ok()
                        .and_then(|idx| self.categories.get(idx))
                        .cloned()
                }
            })
            .collect()
    }
}

/// Decoded MATLAB enumeration array.
///
/// Stores the MATLAB enumeration class name and the member name of each element in row-major
/// order. Underlying numeric values backing enumeration members are not decoded.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct MatEnum {
    /// Fully qualified MATLAB enumeration class name.
    pub class_name: String,
    /// Enumeration member name of each element in row-major order.
    pub names: Vec<String>,
}

impl MatEnum {
    /// Returns the number of elements in the enumeration array.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Returns `true` if the enumeration array contains zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}
