//! `serde` [`Deserializer`] implementation for [`MatValue`].
//!
//! Dispatches reserved `serde` struct names for [`crate::Matrix`], the complex scalar types in
//! [`crate::complex`], [`crate::MatColumn`], [`crate::MatTable`], and [`crate::MatTimetable`],
//! and strips internal table metadata when deserializing a MATLAB table into a plain struct or
//! map.

use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::{String, ToString as _};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use serde::de::{
    DeserializeSeed, Deserializer, EnumAccess, Error as _, Expected, IntoDeserializer as _,
    MapAccess, SeqAccess, Unexpected, VariantAccess, Visitor,
};
use serde::forward_to_deserialize_any;

use crate::complex;
use crate::error::MatError;
use crate::matrix::{self, MATRIX_SENTINEL};
use crate::table::{MATCOLUMN_SENTINEL, MATTABLE_SENTINEL, TABLE_META_KEY};
use crate::value::{
    ComplexNum, ComplexVec, Integer, MatValue, NumVec, RemainingElements, ScalarNum,
};

/// `serde` [`Deserializer`] backed by a decoded [`MatValue`].
pub(super) struct MatValueDeserializer {
    value: MatValue,
}

impl MatValueDeserializer {
    pub(super) fn new(value: MatValue) -> Self {
        Self { value }
    }

    fn sequence_len(&self) -> Option<usize> {
        match &self.value {
            MatValue::Vec1D(vec)
            | MatValue::Matrix { rows: 1, vec, .. }
            | MatValue::Matrix { cols: 1, vec, .. } => Some(vec.len()),
            MatValue::ComplexVec1D(pairs)
            | MatValue::ComplexMatrix { rows: 1, pairs, .. }
            | MatValue::ComplexMatrix { cols: 1, pairs, .. } => Some(pairs.len()),
            MatValue::Matrix { rows, .. } | MatValue::ComplexMatrix { rows, .. } => Some(*rows),
            MatValue::Cell(elements) => Some(elements.len()),
            MatValue::StructArray {
                rows,
                cols,
                elements,
            } => Some(if *rows <= 1 || *cols <= 1 {
                elements.len()
            } else {
                *rows
            }),
            MatValue::EmptyStructArray => Some(0),
            MatValue::Scalar(_) | MatValue::ComplexScalar(_) => Some(1),
            MatValue::Opaque { .. } | MatValue::String(_) | MatValue::Struct(_) => None,
        }
    }
}

impl<'de> Deserializer<'de> for MatValueDeserializer {
    type Error = MatError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        dispatch_any(self.value, visitor)
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::Scalar(ScalarNum::Bool(b)) => visitor.visit_bool(b),
            MatValue::Scalar(ScalarNum::U8(x)) => visitor.visit_bool(x != 0),
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::String(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("bool", &other),
        }
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_i8(number)
    }

    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_i16(number)
    }

    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_i32(number)
    }

    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_i64(number)
    }

    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_i128(number)
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_u8(number)
    }

    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_u16(number)
    }

    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_u32(number)
    }

    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_u64(number)
    }

    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let number = convert_to_integer(&self.value, &visitor)?;
        visitor.visit_u128(number)
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        let v = to_f64(self.value, "f32")?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a caller that requests `f32` accepts its precision and range"
        )]
        visitor.visit_f32(v as f32)
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        visitor.visit_f64(to_f64(self.value, "f64")?)
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::String(s) => {
                let mut iter = s.chars();
                let c = iter.next().ok_or_else(|| {
                    MatError::Custom(String::from("expected single char, got empty string"))
                })?;
                if iter.next().is_some() {
                    return Err(MatError::Custom(String::from(
                        "expected single char, got multi-char string",
                    )));
                }
                visitor.visit_char(c)
            }
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("char", &other),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        self.deserialize_string(visitor)
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::String(s) => visitor.visit_string(s),
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("string", &other),
        }
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        self.deserialize_byte_buf(visitor)
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::Vec1D(NumVec::U8(v)) => visitor.visit_byte_buf(v),
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::String(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("bytes", &other),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::EmptyStructArray => visitor.visit_none(),
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::String(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => visitor.visit_some(Self::new(other)),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::EmptyStructArray => visitor.visit_unit(),
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Scalar(_)
            | MatValue::String(_)
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("unit", &other),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, MatError> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, MatError> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::Vec1D(v) => visitor.visit_seq(Vec1DSeq::new(v)),
            MatValue::Matrix { rows, cols, vec } if rows == 1 || cols == 1 => {
                visitor.visit_seq(Vec1DSeq::new(vec))
            }
            MatValue::Matrix { rows, cols, vec } => {
                visitor.visit_seq(MatrixRowsSeq::new(rows, cols, vec))
            }
            MatValue::ComplexVec1D(pairs) => visitor.visit_seq(ComplexPairsSeq::new(pairs)),
            MatValue::ComplexMatrix { rows, cols, pairs } if rows == 1 || cols == 1 => {
                visitor.visit_seq(ComplexPairsSeq::new(pairs))
            }
            MatValue::ComplexMatrix { rows, cols, pairs } => {
                visitor.visit_seq(ComplexMatrixRowsSeq::new(rows, cols, pairs))
            }
            MatValue::Cell(elements) => visitor.visit_seq(CellSeq::new(elements)),
            MatValue::StructArray {
                rows,
                cols,
                elements,
            } => visitor.visit_seq(struct_array_seq(rows, cols, elements)),
            MatValue::EmptyStructArray => visitor.visit_seq(CellSeq::new(Vec::new())),
            MatValue::Scalar(s) => visitor.visit_seq(Vec1DSeq::new(NumVec::from_single(s))),
            MatValue::ComplexScalar(n) => {
                visitor.visit_seq(ComplexPairsSeq::new(ComplexVec::from_single(n)))
            }
            other @ (MatValue::Opaque { .. } | MatValue::String(_) | MatValue::Struct(_)) => {
                mismatch("sequence", &other)
            }
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, MatError> {
        let Some(actual) = self.sequence_len() else {
            return mismatch("sequence", &self.value);
        };
        if actual != len {
            return Err(MatError::invalid_length(actual, &visitor));
        }
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, MatError> {
        let Some(actual) = self.sequence_len() else {
            return mismatch("sequence", &self.value);
        };
        if actual > len {
            return Err(MatError::invalid_length(
                actual,
                &ExpectedTupleStruct {
                    visitor: &visitor,
                    len,
                },
            ));
        }
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::Struct(fields) => visitor.visit_map(StructMap::new(fields)),
            MatValue::Opaque { class_name, fields } => {
                visitor.visit_map(StructMap::new(strip_table_meta(&class_name, fields)))
            }
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Scalar(_)
            | MatValue::String(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("map/struct", &other),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, MatError> {
        if let Some(tag) = complex::complex_tag_for_sentinel(name) {
            let got = self.value.kind();
            let wanted = || {
                MatError::Custom(format!(
                    "expected a complex {} value, got {got}",
                    tag.class().as_str()
                ))
            };
            return match self.value {
                MatValue::ComplexScalar(n) if n.tag() == tag => {
                    visitor.visit_map(ComplexStructMap::new(n))
                }
                MatValue::Scalar(s) => match ComplexNum::from_real(tag, s) {
                    Some(n) => visitor.visit_map(ComplexStructMap::new(n)),
                    None => Err(wanted()),
                },
                MatValue::Cell(_)
                | MatValue::ComplexMatrix { .. }
                | MatValue::ComplexScalar(_)
                | MatValue::ComplexVec1D(_)
                | MatValue::EmptyStructArray
                | MatValue::Matrix { .. }
                | MatValue::Opaque { .. }
                | MatValue::String(_)
                | MatValue::Struct(_)
                | MatValue::StructArray { .. }
                | MatValue::Vec1D(_) => Err(wanted()),
            };
        }
        match name {
            _ if name == MATRIX_SENTINEL
                || matrix::complex_tag_for_matrix_sentinel(name).is_some() =>
            {
                match self.value {
                    MatValue::Matrix { rows, cols, vec } => {
                        visitor.visit_map(MatrixStructMap::numeric(rows, cols, vec))
                    }
                    MatValue::Vec1D(v) => {
                        let len = v.len();
                        visitor.visit_map(MatrixStructMap::numeric(1, len, v))
                    }
                    MatValue::Scalar(s) => {
                        visitor.visit_map(MatrixStructMap::numeric(1, 1, NumVec::from_single(s)))
                    }
                    MatValue::ComplexMatrix { rows, cols, pairs } => {
                        visitor.visit_map(MatrixStructMap::complex(rows, cols, pairs))
                    }
                    MatValue::ComplexVec1D(pairs) => {
                        let len = pairs.len();
                        visitor.visit_map(MatrixStructMap::complex(1, len, pairs))
                    }
                    MatValue::ComplexScalar(n) => visitor.visit_map(MatrixStructMap::complex(
                        1,
                        1,
                        ComplexVec::from_single(n),
                    )),
                    other @ (MatValue::Cell(_)
                    | MatValue::EmptyStructArray
                    | MatValue::Opaque { .. }
                    | MatValue::String(_)
                    | MatValue::Struct(_)
                    | MatValue::StructArray { .. }) => mismatch("matrix", &other),
                }
            }
            MATCOLUMN_SENTINEL => {
                let (kind, payload) = classify_column(self.value);
                let fields = vec![
                    (String::from("kind"), MatValue::String(String::from(kind))),
                    (String::from("value"), payload),
                ];
                visitor.visit_map(StructMap::new(fields))
            }
            MATTABLE_SENTINEL => match self.value {
                MatValue::Opaque { fields, .. } | MatValue::Struct(fields) => {
                    visitor.visit_map(StructMap::new(fields))
                }
                other @ (MatValue::Cell(_)
                | MatValue::ComplexMatrix { .. }
                | MatValue::ComplexScalar(_)
                | MatValue::ComplexVec1D(_)
                | MatValue::EmptyStructArray
                | MatValue::Matrix { .. }
                | MatValue::Scalar(_)
                | MatValue::String(_)
                | MatValue::StructArray { .. }
                | MatValue::Vec1D(_)) => mismatch("table", &other),
            },
            _ => self.deserialize_map(visitor),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::String(s) => visitor.visit_enum(UnitVariantAccess::Name(s)),
            MatValue::Scalar(s) => match variant_index(&s) {
                Some(i) => visitor.visit_enum(UnitVariantAccess::Index(i)),
                None => Err(invalid_number(&s, &visitor)),
            },
            MatValue::Struct(_) => Err(MatError::UnsupportedType("struct enum variant")),
            MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_) => Err(MatError::UnsupportedType("non-unit enum variant")),
        }
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.value {
            MatValue::String(s) => visitor.visit_string(s),
            MatValue::Scalar(s) => match variant_index(&s) {
                Some(i) => visitor.visit_u64(i),
                None => Err(invalid_number(&s, &visitor)),
            },
            other @ (MatValue::Cell(_)
            | MatValue::ComplexMatrix { .. }
            | MatValue::ComplexScalar(_)
            | MatValue::ComplexVec1D(_)
            | MatValue::EmptyStructArray
            | MatValue::Matrix { .. }
            | MatValue::Opaque { .. }
            | MatValue::Struct(_)
            | MatValue::StructArray { .. }
            | MatValue::Vec1D(_)) => mismatch("identifier", &other),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        drop(self.value);
        visitor.visit_unit()
    }
}

fn dispatch_any<'de, V: Visitor<'de>>(value: MatValue, visitor: V) -> Result<V::Value, MatError> {
    match value {
        MatValue::Scalar(s) => match s {
            ScalarNum::Bool(b) => visitor.visit_bool(b),
            ScalarNum::F64(x) => visitor.visit_f64(x),
            ScalarNum::F32(x) => visitor.visit_f32(x),
            ScalarNum::I64(x) => visitor.visit_i64(x),
            ScalarNum::I32(x) => visitor.visit_i32(x),
            ScalarNum::I16(x) => visitor.visit_i16(x),
            ScalarNum::I8(x) => visitor.visit_i8(x),
            ScalarNum::U64(x) => visitor.visit_u64(x),
            ScalarNum::U32(x) => visitor.visit_u32(x),
            ScalarNum::U16(x) => visitor.visit_u16(x),
            ScalarNum::U8(x) => visitor.visit_u8(x),
        },
        MatValue::String(s) => visitor.visit_string(s),
        MatValue::Vec1D(v) => visitor.visit_seq(Vec1DSeq::new(v)),
        MatValue::Matrix { rows, cols, vec } if rows == 1 || cols == 1 => {
            visitor.visit_seq(Vec1DSeq::new(vec))
        }
        MatValue::Matrix { rows, cols, vec } => {
            visitor.visit_seq(MatrixRowsSeq::new(rows, cols, vec))
        }
        MatValue::ComplexScalar(n) => visitor.visit_map(ComplexStructMap::new(n)),
        MatValue::ComplexVec1D(pairs) => visitor.visit_seq(ComplexPairsSeq::new(pairs)),
        MatValue::ComplexMatrix { rows, cols, pairs } if rows == 1 || cols == 1 => {
            visitor.visit_seq(ComplexPairsSeq::new(pairs))
        }
        MatValue::ComplexMatrix { rows, cols, pairs } => {
            visitor.visit_seq(ComplexMatrixRowsSeq::new(rows, cols, pairs))
        }
        MatValue::Struct(fields) => visitor.visit_map(StructMap::new(fields)),
        MatValue::Cell(elements) => visitor.visit_seq(CellSeq::new(elements)),
        MatValue::StructArray {
            rows,
            cols,
            elements,
        } => visitor.visit_seq(struct_array_seq(rows, cols, elements)),
        MatValue::EmptyStructArray => visitor.visit_none(),
        MatValue::Opaque { class_name, fields } => {
            visitor.visit_map(StructMap::new(strip_table_meta(&class_name, fields)))
        }
    }
}

fn strip_table_meta(
    class_name: &str,
    mut fields: Vec<(String, MatValue)>,
) -> Vec<(String, MatValue)> {
    if class_name != "table" && class_name != "timetable" {
        return fields;
    }
    fields.retain(|(name, _)| name != TABLE_META_KEY);
    fields
}

fn mismatch<T>(expected: &'static str, got: &MatValue) -> Result<T, MatError> {
    Err(unexpected_kind(&expected, got))
}

fn unexpected_kind(expected: &dyn fmt::Display, got: &MatValue) -> MatError {
    MatError::Custom(format!("expected {expected}, got {}", got.kind()))
}

fn classify_column(value: MatValue) -> (&'static str, MatValue) {
    let kind = match &value {
        MatValue::Opaque { class_name, .. } => match class_name.as_str() {
            "datetime" => "datetime",
            "duration" => "duration",
            "categorical" => "categorical",
            _ => "other",
        },
        MatValue::Scalar(ScalarNum::Bool(_))
        | MatValue::Vec1D(NumVec::Bool(_))
        | MatValue::Matrix {
            vec: NumVec::Bool(_),
            ..
        } => "logical",
        MatValue::Scalar(_) | MatValue::Vec1D(_) | MatValue::Matrix { .. } => "numeric",
        MatValue::String(_) => "text",
        MatValue::Cell(elems) if elems.iter().all(|e| matches!(e, MatValue::String(_))) => "text",
        MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Struct(_)
        | MatValue::StructArray { .. } => "other",
    };
    let payload = match (kind, value) {
        ("text", MatValue::String(s)) => MatValue::Cell(vec![MatValue::String(s)]),
        (_, other) => other,
    };
    (kind, payload)
}

fn convert_to_integer<'de, T: Integer>(
    value: &MatValue,
    visitor: &impl Visitor<'de>,
) -> Result<T, MatError> {
    let expected: &dyn Expected = visitor;
    let MatValue::Scalar(number) = value else {
        return Err(unexpected_kind(&expected, value));
    };
    number
        .to_integer()
        .ok_or_else(|| invalid_number(number, expected))
}

#[cold]
fn invalid_number(number: &ScalarNum, expected: &dyn Expected) -> MatError {
    MatError::invalid_value(Unexpected::Other(&number.to_string()), expected)
}

fn to_f64(v: MatValue, expected: &'static str) -> Result<f64, MatError> {
    match v {
        MatValue::Scalar(ScalarNum::F64(x)) => Ok(x),
        MatValue::Scalar(ScalarNum::F32(x)) => Ok(f64::from(x)),
        #[expect(
            clippy::cast_precision_loss,
            reason = "a caller that requests floating-point deserialization accepts f64 precision"
        )]
        MatValue::Scalar(ScalarNum::I64(x)) => Ok(x as f64),
        MatValue::Scalar(ScalarNum::I32(x)) => Ok(f64::from(x)),
        MatValue::Scalar(ScalarNum::I16(x)) => Ok(f64::from(x)),
        MatValue::Scalar(ScalarNum::I8(x)) => Ok(f64::from(x)),
        #[expect(
            clippy::cast_precision_loss,
            reason = "a caller that requests floating-point deserialization accepts f64 precision"
        )]
        MatValue::Scalar(ScalarNum::U64(x)) => Ok(x as f64),
        MatValue::Scalar(ScalarNum::U32(x)) => Ok(f64::from(x)),
        MatValue::Scalar(ScalarNum::U16(x)) => Ok(f64::from(x)),
        MatValue::Scalar(ScalarNum::U8(x)) => Ok(f64::from(x)),
        MatValue::Scalar(ScalarNum::Bool(b)) => Ok(if b { 1.0 } else { 0.0 }),
        other @ (MatValue::Cell(_)
        | MatValue::ComplexMatrix { .. }
        | MatValue::ComplexScalar(_)
        | MatValue::ComplexVec1D(_)
        | MatValue::EmptyStructArray
        | MatValue::Matrix { .. }
        | MatValue::Opaque { .. }
        | MatValue::String(_)
        | MatValue::Struct(_)
        | MatValue::StructArray { .. }
        | MatValue::Vec1D(_)) => mismatch(expected, &other),
    }
}

fn struct_array_seq(rows: usize, cols: usize, elements: Vec<Vec<(String, MatValue)>>) -> CellSeq {
    if rows <= 1 || cols <= 1 {
        return CellSeq::new(elements.into_iter().map(MatValue::Struct).collect());
    }
    let mut rows_vec: Vec<MatValue> = Vec::with_capacity(rows);
    let mut it = elements.into_iter();
    for _ in 0..rows {
        let row: Vec<Vec<(String, MatValue)>> = it.by_ref().take(cols).collect();
        rows_vec.push(MatValue::StructArray {
            rows: 1,
            cols,
            elements: row,
        });
    }
    CellSeq::new(rows_vec)
}

fn variant_index(number: &ScalarNum) -> Option<u64> {
    if matches!(number, ScalarNum::Bool(_)) {
        return None;
    }
    number.to_integer()
}

struct ExpectedTupleStruct<'a, V> {
    visitor: &'a V,
    len: usize,
}

impl<'de, V: Visitor<'de>> Expected for ExpectedTupleStruct<'_, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.visitor.expecting(f)?;
        if self.len == 1 {
            f.write_str(" with 1 element")
        } else {
            write!(f, " with {} elements", self.len)
        }
    }
}

struct Vec1DSeq {
    vec: NumVec,
    cursor: usize,
}

impl Vec1DSeq {
    fn new(vec: NumVec) -> Self {
        Self { vec, cursor: 0 }
    }
}

impl<'de> SeqAccess<'de> for Vec1DSeq {
    type Error = MatError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MatError> {
        match self.vec.get(self.cursor) {
            Some(scalar) => {
                self.cursor += 1;
                seed.deserialize(MatValueDeserializer::new(MatValue::Scalar(scalar)))
                    .map(Some)
            }
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.vec.len() - self.cursor)
    }
}

struct CellSeq {
    items: VecDeque<MatValue>,
}

impl CellSeq {
    fn new(elements: Vec<MatValue>) -> Self {
        Self {
            items: elements.into(),
        }
    }
}

impl<'de> SeqAccess<'de> for CellSeq {
    type Error = MatError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MatError> {
        match self.items.pop_front() {
            Some(v) => seed.deserialize(MatValueDeserializer::new(v)).map(Some),
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.items.len())
    }
}

struct MatrixRowsSeq {
    rows_remaining: usize,
    cols: usize,
    row_major: RemainingElements<NumVec>,
}

impl MatrixRowsSeq {
    fn new(rows: usize, cols: usize, row_major: NumVec) -> Self {
        Self {
            rows_remaining: rows,
            cols,
            row_major: RemainingElements::new(row_major),
        }
    }
}

impl<'de> SeqAccess<'de> for MatrixRowsSeq {
    type Error = MatError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MatError> {
        if self.rows_remaining == 0 {
            return Ok(None);
        }
        self.rows_remaining -= 1;
        let row = self.row_major.split_off_front(self.cols);
        seed.deserialize(MatValueDeserializer::new(MatValue::Vec1D(row)))
            .map(Some)
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.rows_remaining)
    }
}

struct ComplexPairsSeq {
    pairs: ComplexVec,
    next: usize,
}

impl ComplexPairsSeq {
    fn new(pairs: ComplexVec) -> Self {
        Self { pairs, next: 0 }
    }
}

impl<'de> SeqAccess<'de> for ComplexPairsSeq {
    type Error = MatError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MatError> {
        match self.pairs.get(self.next) {
            Some(n) => {
                self.next += 1;
                seed.deserialize(MatValueDeserializer::new(MatValue::ComplexScalar(n)))
                    .map(Some)
            }
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.pairs.len() - self.next)
    }
}

struct ComplexMatrixRowsSeq {
    rows_remaining: usize,
    cols: usize,
    row_major: RemainingElements<ComplexVec>,
}

impl ComplexMatrixRowsSeq {
    fn new(rows: usize, cols: usize, row_major: ComplexVec) -> Self {
        Self {
            rows_remaining: rows,
            cols,
            row_major: RemainingElements::new(row_major),
        }
    }
}

impl<'de> SeqAccess<'de> for ComplexMatrixRowsSeq {
    type Error = MatError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, MatError> {
        if self.rows_remaining == 0 {
            return Ok(None);
        }
        self.rows_remaining -= 1;
        let row = self.row_major.split_off_front(self.cols);
        seed.deserialize(MatValueDeserializer::new(MatValue::ComplexVec1D(row)))
            .map(Some)
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.rows_remaining)
    }
}

struct StructMap {
    fields: VecDeque<(String, MatValue)>,
    pending_value: Option<MatValue>,
}

impl StructMap {
    fn new(fields: Vec<(String, MatValue)>) -> Self {
        Self {
            fields: fields.into_iter().collect(),
            pending_value: None,
        }
    }
}

impl<'de> MapAccess<'de> for StructMap {
    type Error = MatError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, MatError> {
        match self.fields.pop_front() {
            Some((k, v)) => {
                self.pending_value = Some(v);
                seed.deserialize(StringDeserializer(Cow::Owned(k)))
                    .map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, MatError> {
        let v = self.pending_value.take().ok_or_else(|| {
            MatError::Custom(String::from("a map value was requested before its key"))
        })?;
        seed.deserialize(MatValueDeserializer::new(v))
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.fields.len())
    }
}

struct StringDeserializer(Cow<'static, str>);

impl<'de> Deserializer<'de> for StringDeserializer {
    type Error = MatError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        match self.0 {
            Cow::Borrowed(s) => visitor.visit_str(s),
            Cow::Owned(s) => visitor.visit_string(s),
        }
    }

    forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

struct MatrixStructMap {
    state: MatrixState,
    rows: usize,
    cols: usize,
    data: Option<MatrixData>,
}

impl MatrixStructMap {
    fn numeric(rows: usize, cols: usize, vec: NumVec) -> Self {
        Self {
            state: MatrixState::NeedRowsKey,
            rows,
            cols,
            data: Some(MatrixData::Numeric(vec)),
        }
    }

    fn complex(rows: usize, cols: usize, pairs: ComplexVec) -> Self {
        Self {
            state: MatrixState::NeedRowsKey,
            rows,
            cols,
            data: Some(MatrixData::Complex(pairs)),
        }
    }
}

impl<'de> MapAccess<'de> for MatrixStructMap {
    type Error = MatError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, MatError> {
        let (key, next_state) = match self.state {
            MatrixState::NeedRowsKey => ("rows", MatrixState::NeedRowsValue),
            MatrixState::NeedColsKey => ("cols", MatrixState::NeedColsValue),
            MatrixState::NeedDataKey => ("data", MatrixState::NeedDataValue),
            MatrixState::Done => return Ok(None),
            MatrixState::NeedRowsValue
            | MatrixState::NeedColsValue
            | MatrixState::NeedDataValue => {
                return Err(MatError::Custom(String::from("matrix map state desync")));
            }
        };
        self.state = next_state;
        seed.deserialize(StringDeserializer(Cow::Borrowed(key)))
            .map(Some)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, MatError> {
        match self.state {
            MatrixState::NeedRowsValue => {
                self.state = MatrixState::NeedColsKey;
                seed.deserialize((self.rows as u64).into_deserializer())
            }
            MatrixState::NeedColsValue => {
                self.state = MatrixState::NeedDataKey;
                seed.deserialize((self.cols as u64).into_deserializer())
            }
            MatrixState::NeedDataValue => {
                self.state = MatrixState::Done;
                let data = self.data.take().ok_or_else(|| {
                    MatError::Custom(String::from("matrix map data already consumed"))
                })?;
                let value = match data {
                    MatrixData::Numeric(v) => MatValue::Vec1D(v),
                    MatrixData::Complex(pairs) => MatValue::ComplexVec1D(pairs),
                };
                seed.deserialize(MatValueDeserializer::new(value))
            }
            MatrixState::NeedRowsKey
            | MatrixState::NeedColsKey
            | MatrixState::NeedDataKey
            | MatrixState::Done => Err(MatError::Custom(String::from(
                "matrix map value before key",
            ))),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(match self.state {
            MatrixState::NeedRowsKey | MatrixState::NeedRowsValue => 3,
            MatrixState::NeedColsKey | MatrixState::NeedColsValue => 2,
            MatrixState::NeedDataKey | MatrixState::NeedDataValue => 1,
            MatrixState::Done => 0,
        })
    }
}

enum MatrixData {
    Complex(ComplexVec),
    Numeric(NumVec),
}

enum MatrixState {
    Done,
    NeedColsKey,
    NeedColsValue,
    NeedDataKey,
    NeedDataValue,
    NeedRowsKey,
    NeedRowsValue,
}

struct ComplexStructMap {
    state: ComplexState,
    re: ScalarNum,
    im: ScalarNum,
}

impl ComplexStructMap {
    fn new(n: ComplexNum) -> Self {
        let (re, im) = n.components();
        Self {
            state: ComplexState::NeedRealKey,
            re,
            im,
        }
    }
}

impl<'de> MapAccess<'de> for ComplexStructMap {
    type Error = MatError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, MatError> {
        let (key, next) = match self.state {
            ComplexState::NeedRealKey => ("real", ComplexState::NeedRealValue),
            ComplexState::NeedImagKey => ("imag", ComplexState::NeedImagValue),
            ComplexState::Done => return Ok(None),
            ComplexState::NeedRealValue | ComplexState::NeedImagValue => {
                return Err(MatError::Custom(String::from("complex map state desync")));
            }
        };
        self.state = next;
        seed.deserialize(StringDeserializer(Cow::Borrowed(key)))
            .map(Some)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, MatError> {
        let component = match self.state {
            ComplexState::NeedRealValue => {
                self.state = ComplexState::NeedImagKey;
                self.re
            }
            ComplexState::NeedImagValue => {
                self.state = ComplexState::Done;
                self.im
            }
            ComplexState::NeedRealKey | ComplexState::NeedImagKey | ComplexState::Done => {
                return Err(MatError::Custom(String::from(
                    "complex map value before key",
                )));
            }
        };
        seed.deserialize(MatValueDeserializer::new(MatValue::Scalar(component)))
    }

    fn size_hint(&self) -> Option<usize> {
        Some(match self.state {
            ComplexState::NeedRealKey | ComplexState::NeedRealValue => 2,
            ComplexState::NeedImagKey | ComplexState::NeedImagValue => 1,
            ComplexState::Done => 0,
        })
    }
}

enum ComplexState {
    Done,
    NeedImagKey,
    NeedImagValue,
    NeedRealKey,
    NeedRealValue,
}

enum UnitVariantAccess {
    Index(u64),
    Name(String),
}

impl<'de> EnumAccess<'de> for UnitVariantAccess {
    type Error = MatError;
    type Variant = UnitVariantOnly;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, UnitVariantOnly), MatError> {
        let value = match self {
            Self::Name(s) => seed.deserialize(StringDeserializer(Cow::Owned(s)))?,
            Self::Index(i) => seed.deserialize(VariantIndexDe(i))?,
        };
        Ok((value, UnitVariantOnly))
    }
}

struct VariantIndexDe(u64);

impl<'de> Deserializer<'de> for VariantIndexDe {
    type Error = MatError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, MatError> {
        visitor.visit_u64(self.0)
    }

    forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes
        byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

struct UnitVariantOnly;

impl<'de> VariantAccess<'de> for UnitVariantOnly {
    type Error = MatError;

    fn unit_variant(self) -> Result<(), MatError> {
        Ok(())
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, _seed: T) -> Result<T::Value, MatError> {
        Err(MatError::UnsupportedType("newtype enum variant"))
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        _visitor: V,
    ) -> Result<V::Value, MatError> {
        Err(MatError::UnsupportedType("tuple enum variant"))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, MatError> {
        Err(MatError::UnsupportedType("struct enum variant"))
    }
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::fmt::Debug;

    use rstest::rstest;
    use serde::Deserialize;
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::Complex64;

    fn opaque(class_name: &str, fields: Vec<(String, MatValue)>) -> MatValue {
        MatValue::Opaque {
            class_name: String::from(class_name),
            fields,
        }
    }

    #[test]
    fn reserved_meta_key_is_preserved_for_non_tabular_opaque() {
        let value = opaque(
            "containers.Map",
            vec![
                (
                    String::from(TABLE_META_KEY),
                    MatValue::Scalar(ScalarNum::F64(1.0)),
                ),
                (String::from("other"), MatValue::Scalar(ScalarNum::F64(2.0))),
            ],
        );
        let map: BTreeMap<String, f64> =
            Deserialize::deserialize(MatValueDeserializer::new(value)).unwrap();
        assert_eq!(map.get(TABLE_META_KEY), Some(&1.0));
        assert_eq!(map.get("other"), Some(&2.0));
    }

    #[test]
    fn reserved_meta_key_is_stripped_for_tabular_opaque() {
        let value = opaque(
            "table",
            vec![
                (String::from(TABLE_META_KEY), MatValue::Struct(Vec::new())),
                (String::from("Var1"), MatValue::Scalar(ScalarNum::F64(3.0))),
            ],
        );
        let map: BTreeMap<String, f64> =
            Deserialize::deserialize(MatValueDeserializer::new(value)).unwrap();
        assert!(!map.contains_key(TABLE_META_KEY));
        assert_eq!(map.get("Var1"), Some(&3.0));
    }

    #[rstest]
    #[case::zero(0.0, Some(0))]
    #[case::negative_zero(-0.0, Some(0))]
    #[case::whole_small(42.0, Some(42))]
    #[case::two_pow_52(4_503_599_627_370_496.0, Some(1 << 52))]
    #[case::max_f64_below_two_pow_64(18_446_744_073_709_549_568.0, Some(0xffff_ffff_ffff_f800))]
    #[case::fractional(1.5, None)]
    #[case::just_below_two_pow_52(4_503_599_627_370_495.5, None)]
    #[case::min_positive(f64::MIN_POSITIVE, None)]
    #[case::negative(-1.0, None)]
    #[case::two_pow_64(18_446_744_073_709_551_616.0, None)]
    #[case::nan(f64::NAN, None)]
    #[case::infinity(f64::INFINITY, None)]
    fn variant_index_validates_whole_non_negative_f64_values(
        #[case] input: f64,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(variant_index(&ScalarNum::F64(input)), expected);
    }

    #[rstest]
    #[case::shorter_array(
        deserialize_error::<[i32; 2]>,
        "invalid length 3, expected an array of length 2"
    )]
    #[case::longer_array(
        deserialize_error::<[i32; 4]>,
        "invalid length 3, expected an array of length 4"
    )]
    #[case::shorter_tuple(
        deserialize_error::<(i32, i32)>,
        "invalid length 3, expected a tuple of size 2"
    )]
    #[case::shorter_tuple_struct(
        deserialize_error::<Pair>,
        "invalid length 3, expected tuple struct Pair with 2 elements"
    )]
    fn numeric_vector_rejects_mismatched_fixed_sequence_lengths(
        #[case] decode: fn(MatValue) -> MatError,
        #[case] expected: &str,
    ) {
        let value = MatValue::Vec1D(NumVec::I32(vec![1, 2, 3]));
        assert_custom_error(decode(value), expected);
    }

    #[test]
    fn numeric_vector_deserializes_into_matching_array() {
        let value = MatValue::Vec1D(NumVec::I32(vec![1, 2, 3]));
        let decoded: [i32; 3] = Deserialize::deserialize(MatValueDeserializer::new(value)).unwrap();
        assert_eq!(decoded, [1, 2, 3]);
    }

    #[rstest]
    #[case::shorter_array(
        deserialize_error::<[Complex64; 2]>,
        "invalid length 3, expected an array of length 2"
    )]
    #[case::longer_array(
        deserialize_error::<[Complex64; 4]>,
        "invalid length 3, expected an array of length 4"
    )]
    #[case::shorter_tuple(
        deserialize_error::<(Complex64, Complex64)>,
        "invalid length 3, expected a tuple of size 2"
    )]
    fn complex_vector_rejects_mismatched_fixed_sequence_lengths(
        #[case] decode: fn(MatValue) -> MatError,
        #[case] expected: &str,
    ) {
        let value =
            MatValue::ComplexVec1D(ComplexVec::F64(vec![(1.0, -1.0), (2.0, -2.0), (3.0, -3.0)]));
        assert_custom_error(decode(value), expected);
    }

    #[test]
    fn complex_vector_deserializes_into_matching_array() {
        let value = MatValue::ComplexVec1D(ComplexVec::F64(vec![(1.0, -1.0), (2.0, -2.0)]));
        let decoded: [Complex64; 2] =
            Deserialize::deserialize(MatValueDeserializer::new(value)).unwrap();
        assert_eq!(
            decoded,
            [Complex64::new(1.0, -1.0), Complex64::new(2.0, -2.0)]
        );
    }

    #[test]
    fn zero_row_struct_array_accepts_empty_array_and_rejects_single_element_array() {
        let empty = MatValue::StructArray {
            rows: 0,
            cols: 3,
            elements: Vec::new(),
        };
        let decoded: [i32; 0] =
            Deserialize::deserialize(MatValueDeserializer::new(empty.clone())).unwrap();
        assert_eq!(decoded, [0_i32; 0]);
        assert_custom_error(
            <[i32; 1]>::deserialize(MatValueDeserializer::new(empty)).unwrap_err(),
            "invalid length 0, expected an array of length 1",
        );
    }

    #[rstest]
    #[case::opaque_array(
        opaque("datetime", Vec::new()),
        deserialize_error::<[i32; 2]>,
        "expected sequence, got opaque object"
    )]
    #[case::opaque_tuple_struct(
        opaque("datetime", Vec::new()),
        deserialize_error::<Pair>,
        "expected sequence, got opaque object"
    )]
    #[case::string_array(
        MatValue::String(String::from("ab")),
        deserialize_error::<[i32; 2]>,
        "expected sequence, got string"
    )]
    #[case::string_tuple_struct(
        MatValue::String(String::from("ab")),
        deserialize_error::<Pair>,
        "expected sequence, got string"
    )]
    #[case::struct_array(
        MatValue::Struct(Vec::new()),
        deserialize_error::<[i32; 2]>,
        "expected sequence, got struct"
    )]
    #[case::struct_tuple_struct(
        MatValue::Struct(Vec::new()),
        deserialize_error::<Pair>,
        "expected sequence, got struct"
    )]
    fn opaque_string_and_struct_values_reject_fixed_sequence_targets(
        #[case] value: MatValue,
        #[case] decode: fn(MatValue) -> MatError,
        #[case] expected: &str,
    ) {
        assert_custom_error(decode(value), expected);
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Pair(i32, i32);

    fn deserialize_error<T: Debug + DeserializeOwned>(value: MatValue) -> MatError {
        T::deserialize(MatValueDeserializer::new(value)).unwrap_err()
    }

    fn assert_custom_error(error: MatError, expected: &str) {
        let MatError::Custom(message) = error else {
            panic!("expected Custom, got {error:?}");
        };
        assert_eq!(message, expected);
    }
}
