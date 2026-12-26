//! Explicit 2-D matrix wrapper with row-major Rust storage and column-major MAT v7.3
//! serialization.
//!
//! [`Matrix`] stores elements in row-major order and serializes with the reserved struct name from
//! [`MatElement::SENTINEL`] so the MAT v7.3 serializer transposes non-empty matrices to
//! column-major order and writes an HDF5 dataset of shape `[cols, rows]`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeStruct as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::complex::numbers::{
    Complex32, Complex64, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8, ComplexU16,
    ComplexU32, ComplexU64,
};
use crate::value::ComplexTag;

/// Two-dimensional row-major matrix for MAT v7.3 `serde` serialization and deserialization.
///
/// Stores `rows * cols` elements in row-major order. When serialized by [`crate::to_bytes`] or
/// [`crate::to_bytes_with_options`] for an element type implementing [`MatElement`], the
/// serializer transposes non-empty matrices to MATLAB's column-major order and writes an HDF5
/// dataset with shape `[cols, rows]`. For empty real and `bool` matrices, the serializer writes an
/// empty marker following [`EmptyMarkerEncoding`](crate::EmptyMarkerEncoding). For empty complex
/// matrices, it writes a compound dataset of shape `[cols, rows]`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::File;
/// use hdf5_pure_mat::{Matrix, to_bytes};
/// use serde::Serialize;
///
/// #[derive(Serialize)]
/// struct Root {
///     grid: Matrix<i32>,
/// }
///
/// let root = Root {
///     grid: Matrix::from_row_major(2, 3, vec![1, 2, 3, 4, 5, 6]),
/// };
/// let bytes = to_bytes(&root)?;
///
/// let file = File::from_bytes(bytes)?;
/// let dataset = file.dataset("grid")?;
/// assert_eq!(dataset.shape()?, vec![3, 2]);
/// assert_eq!(dataset.read::<i32>()?, vec![1, 4, 2, 5, 3, 6]);
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T> {
    /// Creates a `rows` by `cols` matrix from row-major `data`.
    ///
    /// # Panics
    ///
    /// Panics if `rows * cols` overflows `usize` or if `data.len() != rows * cols`.
    #[must_use]
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<T>) -> Self {
        let total = rows.checked_mul(cols);
        assert!(
            total.is_some(),
            "Matrix::from_row_major: rows * cols overflows usize"
        );
        #[expect(
            clippy::expect_used,
            reason = "the assertion immediately above panics when rows * cols overflows usize"
        )]
        let total = total.expect("checked above");
        assert_eq!(
            data.len(),
            total,
            "Matrix::from_row_major: data length {} does not match {rows}×{cols} = {total}",
            data.len(),
        );
        Self { rows, cols, data }
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the elements as a row-major slice.
    #[must_use]
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Consumes the matrix and returns its row-major element vector.
    #[must_use]
    pub fn into_data(self) -> Vec<T> {
        self.data
    }
}

impl<T: Clone + Default> Matrix<T> {
    /// Creates a `rows` by `cols` matrix filled with [`Default::default`].
    ///
    /// # Panics
    ///
    /// Panics if `rows * cols` overflows `usize`.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let total = rows.checked_mul(cols);
        assert!(
            total.is_some(),
            "Matrix::zeros: rows * cols overflows usize"
        );
        #[expect(
            clippy::expect_used,
            reason = "the assertion immediately above panics when rows * cols overflows usize"
        )]
        let total = total.expect("checked above");
        Self {
            rows,
            cols,
            data: vec![T::default(); total],
        }
    }
}

impl<T: MatElement + Serialize> Serialize for Matrix<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct(T::SENTINEL, 3)?;
        state.serialize_field("rows", &self.rows)?;
        state.serialize_field("cols", &self.cols)?;
        state.serialize_field("data", &self.data)?;
        state.end()
    }
}

impl<'de, T: MatElement + Deserialize<'de>> Deserialize<'de> for Matrix<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MatrixVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for MatrixVisitor<T> {
            type Value = Matrix<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a struct with fields `rows`, `cols` and `data`")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Matrix<T>, A::Error> {
                let mut rows: Option<usize> = None;
                let mut cols: Option<usize> = None;
                let mut data: Option<Vec<T>> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "rows" => rows = Some(map.next_value()?),
                        "cols" => cols = Some(map.next_value()?),
                        "data" => data = Some(map.next_value()?),
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                let rows = rows.ok_or_else(|| de::Error::missing_field("rows"))?;
                let cols = cols.ok_or_else(|| de::Error::missing_field("cols"))?;
                let data = data.ok_or_else(|| de::Error::missing_field("data"))?;
                let total = rows.checked_mul(cols).ok_or_else(|| {
                    de::Error::custom(format!(
                        "Matrix dimensions {rows}×{cols} overflow the address space"
                    ))
                })?;
                if data.len() != total {
                    let count = data.len();
                    let noun = if count == 1 { "value" } else { "values" };
                    return Err(de::Error::custom(format!(
                        "the matrix has {count} {noun}, but {rows}×{cols} needs {total}",
                    )));
                }
                Ok(Matrix { rows, cols, data })
            }
        }

        deserializer.deserialize_struct(
            T::SENTINEL,
            &["rows", "cols", "data"],
            MatrixVisitor(PhantomData),
        )
    }
}

/// Element types supported by [`Matrix`] for MAT v7.3 `serde` serialization and deserialization.
///
/// Implemented for real numeric scalars (`f64`, `f32`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`,
/// `u32`, `u64`), `bool`, and the ten complex scalar types ([`Complex64`], [`Complex32`], and the
/// signed and unsigned integer variants).
///
/// This trait is sealed and cannot be implemented outside this crate.
pub trait MatElement: sealed::Sealed {
    /// Reserved `serde` struct name matched during MAT serialization and deserialization.
    ///
    /// Numeric and `bool` types share one struct name. Each complex type uses its own struct name
    /// so the serializer preserves the component class of an empty complex matrix.
    const SENTINEL: &'static str;
}

mod sealed {
    #[expect(
        unnameable_types,
        reason = "the supertrait that seals `MatElement` has no path outside the crate, so no other crate implements `MatElement`"
    )]
    pub trait Sealed {}
}

macro_rules! impl_mat_element {
    ($($t:ty => $sentinel:ident),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            impl MatElement for $t {
                const SENTINEL: &'static str = $sentinel;
            }
        )*
    };
}

impl_mat_element! {
    f64 => MATRIX_SENTINEL,
    f32 => MATRIX_SENTINEL,
    i8 => MATRIX_SENTINEL,
    i16 => MATRIX_SENTINEL,
    i32 => MATRIX_SENTINEL,
    i64 => MATRIX_SENTINEL,
    u8 => MATRIX_SENTINEL,
    u16 => MATRIX_SENTINEL,
    u32 => MATRIX_SENTINEL,
    u64 => MATRIX_SENTINEL,
    bool => MATRIX_SENTINEL,
    Complex64 => MATRIX_COMPLEX64_SENTINEL,
    Complex32 => MATRIX_COMPLEX32_SENTINEL,
    ComplexI64 => MATRIX_COMPLEX_I64_SENTINEL,
    ComplexI32 => MATRIX_COMPLEX_I32_SENTINEL,
    ComplexI16 => MATRIX_COMPLEX_I16_SENTINEL,
    ComplexI8 => MATRIX_COMPLEX_I8_SENTINEL,
    ComplexU64 => MATRIX_COMPLEX_U64_SENTINEL,
    ComplexU32 => MATRIX_COMPLEX_U32_SENTINEL,
    ComplexU16 => MATRIX_COMPLEX_U16_SENTINEL,
    ComplexU8 => MATRIX_COMPLEX_U8_SENTINEL,
}

macro_rules! matrix_complex_sentinels {
    ($($konst:ident => $tag:ident, $suffix:literal),* $(,)?) => {
        $(
            pub(crate) const $konst: &str =
                concat!("__hdf5_pure_mat_MatrixComplex", $suffix, "__");
        )*

        /// Returns the [`ComplexTag`] for a reserved complex [`Matrix`] struct name, or `None` for
        /// other struct names.
        pub(crate) fn complex_tag_for_matrix_sentinel(sentinel: &str) -> Option<ComplexTag> {
            match sentinel {
                $($konst => Some(ComplexTag::$tag),)*
                _ => None,
            }
        }
    };
}

matrix_complex_sentinels! {
    MATRIX_COMPLEX64_SENTINEL => F64, "64",
    MATRIX_COMPLEX32_SENTINEL => F32, "32",
    MATRIX_COMPLEX_I64_SENTINEL => I64, "I64",
    MATRIX_COMPLEX_I32_SENTINEL => I32, "I32",
    MATRIX_COMPLEX_I16_SENTINEL => I16, "I16",
    MATRIX_COMPLEX_I8_SENTINEL => I8, "I8",
    MATRIX_COMPLEX_U64_SENTINEL => U64, "U64",
    MATRIX_COMPLEX_U32_SENTINEL => U32, "U32",
    MATRIX_COMPLEX_U16_SENTINEL => U16, "U16",
    MATRIX_COMPLEX_U8_SENTINEL => U8, "U8",
}

/// Reserved `serde` struct name shared by real numeric and `bool` [`Matrix`] types.
pub(crate) const MATRIX_SENTINEL: &str = "__hdf5_pure_mat_Matrix__";

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::ToString as _;
    use alloc::vec;

    use serde_json::error::Category as JsonCategory;

    use super::*;

    const WRAPS_TO_FOUR: usize = usize::MAX / 4 + 2;

    #[test]
    #[should_panic(expected = "Matrix::from_row_major: data length 1 does not match 2×3 = 6")]
    fn from_row_major_panics_on_length_mismatch() {
        drop(Matrix::from_row_major(2, 3, vec![1.0_f64]));
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn zeros_panics_when_dimensions_overflow_usize() {
        drop(Matrix::<f64>::zeros(WRAPS_TO_FOUR, 4));
    }

    #[test]
    fn deserialize_rejects_overflowing_dimensions() {
        let json = format!(r#"{{"rows":{WRAPS_TO_FOUR},"cols":4,"data":[1.0,2.0,3.0,4.0]}}"#);
        let err = serde_json::from_str::<Matrix<f64>>(&json).unwrap_err();
        assert_eq!(err.classify(), JsonCategory::Data);
        assert_eq!(err.line(), 1);
        assert_eq!(err.column(), json.len());
        assert_eq!(
            err.to_string(),
            format!(
                "Matrix dimensions {WRAPS_TO_FOUR}×4 overflow the address space at line 1 column {}",
                json.len()
            )
        );
    }

    #[rstest::rstest]
    #[case::empty(
        r#"{"rows":2,"cols":3,"data":[]}"#,
        "the matrix has 0 values, but 2×3 needs 6 at line 1 column 29"
    )]
    #[case::single_value(
        r#"{"rows":2,"cols":3,"data":[1.0]}"#,
        "the matrix has 1 value, but 2×3 needs 6 at line 1 column 32"
    )]
    #[case::multiple_values(
        r#"{"rows":2,"cols":3,"data":[1.0,2.0]}"#,
        "the matrix has 2 values, but 2×3 needs 6 at line 1 column 36"
    )]
    fn deserialize_rejects_data_length_mismatch(#[case] json: &str, #[case] expected: &str) {
        let err = serde_json::from_str::<Matrix<f64>>(json).unwrap_err();
        assert_eq!(err.classify(), JsonCategory::Data);
        assert_eq!(err.line(), 1);
        assert_eq!(err.column(), json.len());
        assert_eq!(err.to_string(), expected);
    }
}
