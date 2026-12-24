//! Typed `serde` views for decoded MATLAB `table` and `timetable` variables.
//!
//! [`MatTable`] and [`MatTimetable`] deserialize named columns as [`MatColumn`] variants while
//! preserving column declaration order, row count, and row names or row times.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};

use crate::matrix::Matrix;
use crate::opaque::{MatCategorical, MatDatetime, MatDuration};

/// One column of a decoded [`MatTable`] or [`MatTimetable`].
///
/// Deserializes from a `{ kind, value }` map where `kind` appears before `value` and selects the
/// variant. Unrecognized `kind` tags deserialize as [`MatColumn::Other`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum MatColumn {
    /// A MATLAB `categorical` column.
    Categorical(MatCategorical),
    /// A MATLAB `datetime` column.
    Datetime(MatDatetime),
    /// A MATLAB `duration` column.
    Duration(MatDuration),
    /// A MATLAB `logical` column.
    Logical(Vec<bool>),
    /// A numeric column stored as an `f64` [`Matrix`].
    Numeric(Matrix<f64>),
    /// A column whose MATLAB class is not modeled by the other variants.
    Other,
    /// A MATLAB `string` or `char` text column.
    Text(Vec<String>),
}

impl MatColumn {
    /// Returns the lowercase tag name for this column variant.
    ///
    /// Returns one of `"categorical"`, `"datetime"`, `"duration"`, `"logical"`, `"numeric"`,
    /// `"other"`, or `"text"`.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Categorical(_) => "categorical",
            Self::Datetime(_) => "datetime",
            Self::Duration(_) => "duration",
            Self::Logical(_) => "logical",
            Self::Numeric(_) => "numeric",
            Self::Other => "other",
            Self::Text(_) => "text",
        }
    }

    /// Returns the row-major `f64` slice if this column is [`MatColumn::Numeric`].
    #[must_use]
    pub fn as_f64(&self) -> Option<&[f64]> {
        let Self::Numeric(matrix) = self else {
            return None;
        };
        Some(matrix.data())
    }

    /// Returns the backing [`Matrix`] if this column is [`MatColumn::Numeric`].
    #[must_use]
    pub fn as_matrix(&self) -> Option<&Matrix<f64>> {
        let Self::Numeric(matrix) = self else {
            return None;
        };
        Some(matrix)
    }

    /// Returns the boolean slice if this column is [`MatColumn::Logical`].
    #[must_use]
    pub fn as_bool(&self) -> Option<&[bool]> {
        let Self::Logical(values) = self else {
            return None;
        };
        Some(values)
    }

    /// Returns the string slice if this column is [`MatColumn::Text`].
    #[must_use]
    pub fn as_strings(&self) -> Option<&[String]> {
        let Self::Text(values) = self else {
            return None;
        };
        Some(values)
    }

    /// Returns the [`MatDatetime`] if this column is [`MatColumn::Datetime`].
    #[must_use]
    pub fn as_datetime(&self) -> Option<&MatDatetime> {
        let Self::Datetime(datetime) = self else {
            return None;
        };
        Some(datetime)
    }

    /// Returns the [`MatDuration`] if this column is [`MatColumn::Duration`].
    #[must_use]
    pub fn as_duration(&self) -> Option<&MatDuration> {
        let Self::Duration(duration) = self else {
            return None;
        };
        Some(duration)
    }

    /// Returns the [`MatCategorical`] if this column is [`MatColumn::Categorical`].
    #[must_use]
    pub fn as_categorical(&self) -> Option<&MatCategorical> {
        let Self::Categorical(categorical) = self else {
            return None;
        };
        Some(categorical)
    }
}

impl<'de> Deserialize<'de> for MatColumn {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_struct(MATCOLUMN_SENTINEL, &["kind", "value"], MatColumnVisitor)
    }
}

/// Decoded MATLAB `table` with named columns and optional row names.
///
/// Columns stay in their original declaration order.
#[derive(Clone, Debug, PartialEq)]
pub struct MatTable {
    columns: Vec<(String, MatColumn)>,
    num_rows: usize,
    row_names: Vec<String>,
}

impl MatTable {
    /// Returns the number of rows in the table.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns the number of variable columns in the table.
    #[must_use]
    pub fn num_variables(&self) -> usize {
        self.columns.len()
    }

    /// Returns an iterator over variable column names in declaration order.
    pub fn variable_names(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|(name, _)| name.as_str())
    }

    /// Returns the table's row names, or an empty slice if none were stored.
    #[must_use]
    pub fn row_names(&self) -> &[String] {
        &self.row_names
    }

    /// Returns an iterator over `(name, column)` pairs in declaration order.
    pub fn columns(&self) -> impl Iterator<Item = (&str, &MatColumn)> {
        self.columns
            .iter()
            .map(|(name, column)| (name.as_str(), column))
    }

    /// Returns the column matching `name`, or `None` if absent.
    #[must_use]
    pub fn column(&self, name: &str) -> Option<&MatColumn> {
        self.columns
            .iter()
            .find(|(column_name, _)| column_name == name)
            .map(|(_, column)| column)
    }
}

impl<'de> Deserialize<'de> for MatTable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let parts = deserializer.deserialize_struct(MATTABLE_SENTINEL, &[], TabularVisitor)?;
        Ok(Self {
            columns: parts.columns,
            num_rows: parts.num_rows,
            row_names: parts.meta.row_names,
        })
    }
}

/// Decoded MATLAB `timetable` with named columns and optional row times.
///
/// Columns stay in their original declaration order.
#[derive(Clone, Debug, PartialEq)]
pub struct MatTimetable {
    columns: Vec<(String, MatColumn)>,
    num_rows: usize,
    row_times: Option<MatColumn>,
}

impl MatTimetable {
    /// Returns the number of rows in the timetable.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns the number of variable columns in the timetable.
    #[must_use]
    pub fn num_variables(&self) -> usize {
        self.columns.len()
    }

    /// Returns an iterator over variable column names in declaration order.
    pub fn variable_names(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|(name, _)| name.as_str())
    }

    /// Returns the row-times column, if present.
    #[must_use]
    pub fn row_times(&self) -> Option<&MatColumn> {
        self.row_times.as_ref()
    }

    /// Returns an iterator over `(name, column)` pairs in declaration order.
    pub fn columns(&self) -> impl Iterator<Item = (&str, &MatColumn)> {
        self.columns
            .iter()
            .map(|(name, column)| (name.as_str(), column))
    }

    /// Returns the column matching `name`, or `None` if absent.
    #[must_use]
    pub fn column(&self, name: &str) -> Option<&MatColumn> {
        self.columns
            .iter()
            .find(|(column_name, _)| column_name == name)
            .map(|(_, column)| column)
    }
}

impl<'de> Deserialize<'de> for MatTimetable {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let parts = deserializer.deserialize_struct(MATTABLE_SENTINEL, &[], TabularVisitor)?;
        Ok(Self {
            columns: parts.columns,
            num_rows: parts.num_rows,
            row_times: parts.meta.row_times,
        })
    }
}

struct MatColumnVisitor;

impl<'de> Visitor<'de> for MatColumnVisitor {
    type Value = MatColumn;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a MATLAB table column")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<MatColumn, A::Error> {
        let kind_key: Option<String> = map.next_key()?;
        if kind_key.as_deref() != Some("kind") {
            return Err(de::Error::custom("a table column must start with its kind"));
        }
        let kind: String = map.next_value()?;

        let value_key: Option<String> = map.next_key()?;
        if value_key.as_deref() != Some("value") {
            return Err(de::Error::custom(
                "the kind of a table column must be followed by its value",
            ));
        }
        let column = match kind.as_str() {
            "numeric" => MatColumn::Numeric(map.next_value()?),
            "logical" => MatColumn::Logical(map.next_value()?),
            "text" => MatColumn::Text(map.next_value()?),
            "datetime" => MatColumn::Datetime(map.next_value()?),
            "duration" => MatColumn::Duration(map.next_value()?),
            "categorical" => MatColumn::Categorical(map.next_value()?),
            _ => {
                let _: de::IgnoredAny = map.next_value()?;
                MatColumn::Other
            }
        };
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            let _: de::IgnoredAny = map.next_value()?;
        }
        Ok(column)
    }
}

#[derive(Default, Deserialize)]
struct TabularMeta {
    #[serde(default)]
    row_names: Vec<String>,
    #[serde(default)]
    row_times: Option<MatColumn>,
    #[serde(default)]
    num_rows: Option<f64>,
}

struct TabularParts {
    columns: Vec<(String, MatColumn)>,
    num_rows: usize,
    meta: TabularMeta,
}

struct TabularVisitor;

impl<'de> Visitor<'de> for TabularVisitor {
    type Value = TabularParts;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a MATLAB table or timetable")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<TabularParts, A::Error> {
        let mut columns: Vec<(String, MatColumn)> = Vec::new();
        let mut meta = TabularMeta::default();
        while let Some(key) = map.next_key::<String>()? {
            if key == TABLE_META_KEY {
                meta = map.next_value()?;
            } else {
                columns.push((key, map.next_value()?));
            }
        }
        let num_rows = meta
            .num_rows
            .and_then(rows_from_f64)
            .unwrap_or_else(|| columns.first().map_or(0, |(_, column)| column_len(column)));
        Ok(TabularParts {
            columns,
            num_rows,
            meta,
        })
    }
}

fn rows_from_f64(count: f64) -> Option<usize> {
    if !count.is_finite() || count < 0.0 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the guard above ensures count is finite and non-negative; values above usize::MAX saturate"
    )]
    Some(count as usize)
}

fn column_len(column: &MatColumn) -> usize {
    match column {
        MatColumn::Categorical(categorical) => categorical.codes.len(),
        MatColumn::Datetime(datetime) => datetime.millis_utc.len(),
        MatColumn::Duration(duration) => duration.millis.len(),
        MatColumn::Logical(values) => values.len(),
        MatColumn::Numeric(matrix) => matrix.rows().max(matrix.cols()),
        MatColumn::Other => 0,
        MatColumn::Text(values) => values.len(),
    }
}

/// Reserved `serde` struct name that [`MatColumn`] passes to request `{ kind, value }` column
/// encoding during deserialization.
pub(crate) const MATCOLUMN_SENTINEL: &str = "__hdf5_pure_mat_MatColumn__";
/// Reserved `serde` struct name that [`MatTable`] and [`MatTimetable`] pass to request table
/// metadata alongside column entries during deserialization.
pub(crate) const MATTABLE_SENTINEL: &str = "__hdf5_pure_mat_MatTable__";
/// Reserved map key for table row count, row names, and timetable row times.
pub(crate) const TABLE_META_KEY: &str = "@__hdf5_pure_table_meta__";
