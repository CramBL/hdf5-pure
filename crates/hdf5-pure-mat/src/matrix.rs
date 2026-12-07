//! Explicit 2-D matrix type with serde support.
//!
//! [`Matrix<T>`] stores elements in row-major order on the Rust side and
//! serializes with a reserved struct name so a MAT serializer can transpose
//! the data into MATLAB's column-major layout and preserve the element class
//! even for empty matrices.

use core::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::complex::{
    Complex32, Complex64, ComplexI8, ComplexI16, ComplexI32, ComplexI64, ComplexU8, ComplexU16,
    ComplexU32, ComplexU64,
};
use crate::value::ComplexTag;

/// Reserved struct name for a numeric or logical [`Matrix<T>`].
pub(crate) const MATRIX_SENTINEL: &str = "__hdf5_pure_mat_Matrix__";

macro_rules! matrix_complex_sentinels {
    ($($konst:ident => $tag:ident, $suffix:literal),* $(,)?) => {
        $(
            #[doc = concat!(
                "Reserved struct name for a complex [`Matrix<T>`] with `",
                stringify!($tag),
                "` components, preserving the class on empty shapes."
            )]
            pub(crate) const $konst: &str =
                concat!("__hdf5_pure_mat_MatrixComplex", $suffix, "__");
        )*

        /// Returns the [`ComplexTag`] for a complex matrix struct name, or `None`
        /// for [`MATRIX_SENTINEL`] and any unrecognized name.
        #[expect(
            dead_code,
            reason = "crate-internal sentinel lookup shared by the MAT serializer and deserializer"
        )]
        pub(crate) fn complex_tag_for_matrix_sentinel(name: &str) -> Option<ComplexTag> {
            match name {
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

mod sealed {
    #[expect(
        unnameable_types,
        reason = "the supertrait that seals `MatElement` has no path outside the crate, so no other crate implements `MatElement`"
    )]
    pub trait Sealed {}
}

/// Element types supported in [`Matrix<T>`] for MAT serialization and
/// deserialization.
///
/// Implemented for real numeric types (`f64`, `f32`, `i8`..`i64`, `u8`..`u64`),
/// `bool`, and every complex type in [`crate::complex`]. This trait is sealed
/// and cannot be implemented outside this crate.
pub trait MatElement: sealed::Sealed {
    /// Reserved struct name emitted when serializing [`Matrix<Self>`].
    const SENTINEL: &'static str;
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

/// A dense 2-D matrix stored in row-major order.
///
/// # Examples
///
/// ```
/// use hdf5_pure_mat::Matrix;
///
/// let m = Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// assert_eq!(m.rows(), 2);
/// assert_eq!(m.cols(), 3);
/// assert_eq!(m.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T> {
    /// Creates a `rows` by `cols` matrix from row-major element data.
    ///
    /// # Panics
    ///
    /// Panics if `rows * cols` overflows `usize` or if `data.len() != rows * cols`.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<T>) -> Self {
        let total = rows
            .checked_mul(cols)
            .expect("Matrix::from_row_major: rows * cols overflows usize");
        assert_eq!(
            data.len(),
            total,
            "Matrix::from_row_major: data length {} does not match {rows}×{cols} = {total}",
            data.len(),
        );
        Self { rows, cols, data }
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the elements as a row-major slice.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Consumes the matrix and returns its row-major vector.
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
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let total = rows
            .checked_mul(cols)
            .expect("Matrix::zeros: rows * cols overflows usize");
        Self {
            rows,
            cols,
            data: vec![T::default(); total],
        }
    }
}

impl<T: MatElement + Serialize> Serialize for Matrix<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut s = serializer.serialize_struct(T::SENTINEL, 3)?;
        s.serialize_field("rows", &self.rows)?;
        s.serialize_field("cols", &self.cols)?;
        s.serialize_field("data", &self.data)?;
        s.end()
    }
}

impl<'de, T: MatElement + Deserialize<'de>> Deserialize<'de> for Matrix<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MatrixVisitor<T>(core::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for MatrixVisitor<T> {
            type Value = Matrix<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Matrix<T> struct with fields rows, cols, data")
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
                            let _: serde::de::IgnoredAny = map.next_value()?;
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
                    return Err(de::Error::custom(format!(
                        "Matrix data length {} does not match {}×{} = {}",
                        data.len(),
                        rows,
                        cols,
                        total
                    )));
                }
                Ok(Matrix { rows, cols, data })
            }
        }

        deserializer.deserialize_struct(
            T::SENTINEL,
            &["rows", "cols", "data"],
            MatrixVisitor(core::marker::PhantomData),
        )
    }
}

#[cfg(test)]
mod tests {
    use serde_json::error::Category as JsonCategory;

    use super::*;

    #[test]
    #[should_panic(expected = "Matrix::from_row_major: data length 1 does not match 2×3 = 6")]
    fn from_row_major_length_mismatch_panics() {
        let _ = Matrix::from_row_major(2, 3, vec![1.0_f64]);
    }

    const WRAPS_TO_FOUR: usize = usize::MAX / 4 + 2;

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn zeros_rejects_a_shape_whose_product_wraps() {
        let _ = Matrix::<f64>::zeros(WRAPS_TO_FOUR, 4);
    }

    #[test]
    fn deserializing_a_shape_whose_product_wraps_is_an_error() {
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

    #[test]
    fn deserializing_a_length_mismatch_is_an_error() {
        let err =
            serde_json::from_str::<Matrix<f64>>(r#"{"rows":2,"cols":3,"data":[1.0]}"#).unwrap_err();
        assert_eq!(err.classify(), JsonCategory::Data);
        assert_eq!(err.line(), 1);
        assert_eq!(err.column(), 32);
        assert_eq!(
            err.to_string(),
            "Matrix data length 1 does not match 2×3 = 6 at line 1 column 32"
        );
    }
}
