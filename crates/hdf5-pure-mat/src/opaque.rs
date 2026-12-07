//! Decoded views of MATLAB MCOS opaque value classes.
//!
//! Each type in this module deserializes from the decoded field map of a
//! MATLAB `datetime`, `duration`, `categorical`, or enumeration variable,
//! preserving the raw storage alongside derived helper methods.

use serde::Deserialize;

/// A decoded MATLAB `datetime` array.
///
/// MATLAB stores instants as milliseconds since 1970-01-01 UTC using a
/// two-part double-double sum (`millis_utc + sub_ms`). `NaT` entries appear
/// as `NaN` in [`millis_utc`](Self::millis_utc). [`tz`](Self::tz) and
/// [`fmt`](Self::fmt) are display metadata and do not shift the stored
/// instant.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct MatDatetime {
    /// Milliseconds since 1970-01-01 UTC (high part of the double-double), in
    /// row-major order.
    pub millis_utc: Vec<f64>,
    /// Sub-millisecond residual (low part of the double-double) paired with
    /// each entry of [`millis_utc`](Self::millis_utc).
    #[serde(default)]
    pub sub_ms: Vec<f64>,
    /// Time-zone name for zoned datetimes.
    #[serde(default)]
    pub tz: Option<String>,
    /// Display format string, when present.
    #[serde(default)]
    pub fmt: Option<String>,
}

impl MatDatetime {
    /// Returns each element as nanoseconds since the Unix epoch.
    ///
    /// Computes `(millis_utc + sub_ms) * 1e6` in `f64`, defaulting missing
    /// [`sub_ms`](Self::sub_ms) entries to `0.0`. Read
    /// [`millis_utc`](Self::millis_utc) and [`sub_ms`](Self::sub_ms) directly
    /// when sub-ULP precision is needed.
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

/// A decoded MATLAB `duration` array.
///
/// MATLAB stores durations as milliseconds. [`fmt`](Self::fmt) is display
/// metadata and does not scale [`millis`](Self::millis).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct MatDuration {
    /// Duration values in milliseconds, in row-major order.
    pub millis: Vec<f64>,
    /// Display format string, when present.
    #[serde(default)]
    pub fmt: Option<String>,
}

impl MatDuration {
    /// Returns each duration in seconds (`millis / 1000.0`).
    #[must_use]
    pub fn seconds(&self) -> Vec<f64> {
        self.millis.iter().map(|&m| m / 1000.0).collect()
    }
}

/// A decoded MATLAB `categorical` array.
///
/// Each entry in [`codes`](Self::codes) is a 1-based index into
/// [`categories`](Self::categories), with `0` marking an undefined element.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct MatCategorical {
    /// 1-based category indices (`0` for undefined), in row-major order.
    pub codes: Vec<u32>,
    /// Category label names indexed by `code - 1`.
    pub categories: Vec<String>,
    /// Whether the MATLAB categorical array is ordinal.
    #[serde(default)]
    pub is_ordinal: bool,
    /// Whether the MATLAB categorical array is protected.
    #[serde(default)]
    pub is_protected: bool,
}

impl MatCategorical {
    /// Resolves each code to its category label, or `None` for `0` and
    /// out-of-range codes.
    #[must_use]
    pub fn labels(&self) -> Vec<Option<String>> {
        self.codes
            .iter()
            .map(|&code| {
                if code == 0 {
                    None
                } else {
                    self.categories.get((code - 1) as usize).cloned()
                }
            })
            .collect()
    }
}

/// A decoded MATLAB enumeration array.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[non_exhaustive]
pub struct MatEnum {
    /// MATLAB enumeration class name.
    pub class_name: String,
    /// Member names, one per element in row-major order.
    pub names: Vec<String>,
}

impl MatEnum {
    /// Returns the number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Returns `true` if the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}
