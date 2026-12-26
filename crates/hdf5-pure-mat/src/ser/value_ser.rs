//! `serde::Serializer` implementation that lowers Rust values into the [`Value`] tree.
//!
//! [`ValueSerializer`] lowers homogeneous scalar sequences to 1-D vectors, rectangular homogeneous
//! sequences of vectors to 2-D row-major matrices, and heterogeneous or ragged sequences to cell
//! arrays. It recognizes reserved struct names from [`crate::matrix`] and [`crate::complex`] for
//! matrices, complex scalars, and bulk complex slices.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::iter;
use core::mem;

use serde::ser::{
    Impossible, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeTuple,
    SerializeTupleStruct, Serializer,
};

use super::value::{Leaf, Value};
use crate::complex;
use crate::error::MatError;
use crate::matrix::{self, MATRIX_SENTINEL};
use crate::options::{EmptySequencePolicy, NullPolicy, Options, UnitVariantEncoding};
use crate::value::{ComplexNum, ComplexTag, ComplexVec, NumVec, ScalarNum, ScalarTag};

pub(crate) fn to_value<T: Serialize + ?Sized>(
    value: &T,
    options: &Options,
) -> Result<Value, MatError> {
    value.serialize(ValueSerializer::new(options))
}

pub(super) fn null_value(opts: &Options) -> Result<Value, MatError> {
    match opts.null_policy() {
        NullPolicy::EmptyStructArray => Ok(Value::Leaf(Leaf::EmptyStructArray)),
        NullPolicy::Omit => Ok(Value::Omit),
        NullPolicy::Error => Err(MatError::UnsupportedType(
            "null value, which the options reject",
        )),
    }
}

/// `serde::Serializer` that converts any supported Rust value into a [`Value`].
#[derive(Clone, Copy)]
pub(crate) struct ValueSerializer<'a> {
    opts: &'a Options,
}

impl<'a> ValueSerializer<'a> {
    pub(crate) fn new(opts: &'a Options) -> Self {
        Self { opts }
    }
}

impl<'a> Serializer for ValueSerializer<'a> {
    type Ok = Value;
    type Error = MatError;

    type SerializeSeq = SeqSer<'a>;
    type SerializeTuple = SeqSer<'a>;
    type SerializeTupleStruct = SeqSer<'a>;
    type SerializeTupleVariant = Impossible<Value, MatError>;
    type SerializeMap = MapSer<'a>;
    type SerializeStruct = StructSer<'a>;
    type SerializeStructVariant = Impossible<Value, MatError>;

    fn serialize_bool(self, v: bool) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::Bool(v))))
    }

    fn serialize_i8(self, v: i8) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::I8(v))))
    }

    fn serialize_i16(self, v: i16) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::I16(v))))
    }

    fn serialize_i32(self, v: i32) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::I32(v))))
    }

    fn serialize_i64(self, v: i64) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::I64(v))))
    }

    fn serialize_i128(self, _v: i128) -> Result<Value, MatError> {
        Err(MatError::UnsupportedType(
            "i128 (MATLAB has no 128-bit integer)",
        ))
    }

    fn serialize_u8(self, v: u8) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::U8(v))))
    }

    fn serialize_u16(self, v: u16) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::U16(v))))
    }

    fn serialize_u32(self, v: u32) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::U32(v))))
    }

    fn serialize_u64(self, v: u64) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::U64(v))))
    }

    fn serialize_u128(self, _v: u128) -> Result<Value, MatError> {
        Err(MatError::UnsupportedType("u128"))
    }

    fn serialize_f32(self, v: f32) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::F32(v))))
    }

    fn serialize_f64(self, v: f64) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Scalar(ScalarNum::F64(v))))
    }

    fn serialize_char(self, v: char) -> Result<Value, MatError> {
        let mut buf = [0u8; 4];
        Ok(Value::Leaf(Leaf::String(String::from(
            v.encode_utf8(&mut buf),
        ))))
    }

    fn serialize_str(self, v: &str) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::String(String::from(v))))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::Vec1D(NumVec::U8(v.to_vec()))))
    }

    fn serialize_none(self) -> Result<Value, MatError> {
        null_value(self.opts)
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Value, MatError> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Value, MatError> {
        null_value(self.opts)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, MatError> {
        null_value(self.opts)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        idx: u32,
        variant: &'static str,
    ) -> Result<Value, MatError> {
        match self.opts.unit_variant_encoding() {
            UnitVariantEncoding::Name => Ok(Value::Leaf(Leaf::String(String::from(variant)))),
            UnitVariantEncoding::Index => Ok(Value::Leaf(Leaf::Scalar(ScalarNum::U32(idx)))),
        }
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<Value, MatError> {
        if let Some(tag) = complex::complex_tag_for_array_sentinel(name) {
            return value.serialize(ComplexArraySer { tag });
        }
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Value, MatError> {
        Err(MatError::UnsupportedType("newtype enum variant"))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<SeqSer<'a>, MatError> {
        Ok(SeqSer::new(len, self.opts))
    }

    fn serialize_tuple(self, len: usize) -> Result<SeqSer<'a>, MatError> {
        Ok(SeqSer::new(Some(len), self.opts))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<SeqSer<'a>, MatError> {
        Ok(SeqSer::new(Some(len), self.opts))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, MatError> {
        Err(MatError::UnsupportedType("tuple enum variant"))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<MapSer<'a>, MatError> {
        Ok(MapSer::new(self.opts))
    }

    fn serialize_struct(self, name: &'static str, len: usize) -> Result<StructSer<'a>, MatError> {
        let kind = if let Some(tag) = complex::complex_tag_for_sentinel(name) {
            StructKind::Complex(tag, ComplexFields::default())
        } else if let Some(tag) = matrix::complex_tag_for_matrix_sentinel(name) {
            StructKind::Matrix(MatrixFields::default(), MatrixKind::Complex(tag))
        } else {
            match name {
                MATRIX_SENTINEL => StructKind::Matrix(MatrixFields::default(), MatrixKind::Numeric),
                _ => StructKind::Plain(PlainStructFields::with_capacity(len)),
            }
        };
        Ok(StructSer {
            opts: self.opts,
            kind,
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, MatError> {
        Err(MatError::UnsupportedType("struct enum variant"))
    }
}

struct ComplexArraySer {
    tag: ComplexTag,
}

impl ComplexArraySer {
    fn wrong_payload() -> MatError {
        MatError::Custom(String::from("complex array sentinel payload must be bytes"))
    }
}

macro_rules! reject_payload {
    ($($method:ident($ty:ty)),* $(,)?) => {
        $(fn $method(self, _v: $ty) -> Result<Value, MatError> {
            Err(Self::wrong_payload())
        })*
    };
}

impl Serializer for ComplexArraySer {
    type Ok = Value;
    type Error = MatError;

    type SerializeSeq = Impossible<Value, MatError>;
    type SerializeTuple = Impossible<Value, MatError>;
    type SerializeTupleStruct = Impossible<Value, MatError>;
    type SerializeTupleVariant = Impossible<Value, MatError>;
    type SerializeMap = Impossible<Value, MatError>;
    type SerializeStruct = Impossible<Value, MatError>;
    type SerializeStructVariant = Impossible<Value, MatError>;

    fn serialize_bytes(self, v: &[u8]) -> Result<Value, MatError> {
        Ok(Value::Leaf(Leaf::ComplexVec1D(
            ComplexVec::from_native_bytes(self.tag, v)?,
        )))
    }

    reject_payload! {
        serialize_bool(bool),
        serialize_i8(i8), serialize_i16(i16), serialize_i32(i32), serialize_i64(i64),
        serialize_u8(u8), serialize_u16(u16), serialize_u32(u32), serialize_u64(u64),
        serialize_f32(f32), serialize_f64(f64),
        serialize_char(char), serialize_str(&str),
        serialize_unit_struct(&'static str),
    }

    fn serialize_none(self) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, _v: &T) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_unit(self) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
    ) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _v: &T,
    ) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _v: &T,
    ) -> Result<Value, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, MatError> {
        Err(Self::wrong_payload())
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _idx: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, MatError> {
        Err(Self::wrong_payload())
    }
}

pub(crate) struct SeqSer<'a> {
    accum: SeqAccum,
    opts: &'a Options,
}

impl<'a> SeqSer<'a> {
    fn new(len: Option<usize>, opts: &'a Options) -> Self {
        Self {
            accum: SeqAccum::Empty {
                cap: len.unwrap_or(0),
            },
            opts,
        }
    }

    fn push<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), MatError> {
        let value = v.serialize(ValueSerializer::new(self.opts))?;
        let accum = mem::replace(&mut self.accum, SeqAccum::Empty { cap: 0 });
        self.accum = accum.pushed(value)?;
        Ok(())
    }

    fn finish(self) -> Result<Value, MatError> {
        self.accum.finish(self.opts)
    }
}

impl SerializeSeq for SeqSer<'_> {
    type Ok = Value;
    type Error = MatError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        self.push(value)
    }

    fn end(self) -> Result<Value, MatError> {
        self.finish()
    }
}

impl SerializeTuple for SeqSer<'_> {
    type Ok = Value;
    type Error = MatError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        self.push(value)
    }

    fn end(self) -> Result<Value, MatError> {
        self.finish()
    }
}

impl SerializeTupleStruct for SeqSer<'_> {
    type Ok = Value;
    type Error = MatError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        self.push(value)
    }

    fn end(self) -> Result<Value, MatError> {
        self.finish()
    }
}

enum SeqAccum {
    ComplexRows {
        tag: ComplexTag,
        cols: usize,
        rows: Vec<ComplexVec>,
    },
    ComplexScalars(ComplexVec),
    Empty {
        cap: usize,
    },
    Mixed(Vec<Value>),
    Rows {
        tag: ScalarTag,
        cols: usize,
        rows: Vec<NumVec>,
    },
    Scalars(NumVec),
}

impl SeqAccum {
    fn started(cap: usize, value: Value) -> Result<Self, MatError> {
        Ok(match value {
            Value::Leaf(Leaf::ComplexScalar(c)) => {
                let mut packed = ComplexVec::with_capacity_for_tag(c.tag(), cap);
                packed.push(c)?;
                Self::ComplexScalars(packed)
            }
            Value::Leaf(Leaf::ComplexVec1D(v)) => {
                let (tag, cols) = (v.tag(), v.len());
                let mut rows = Vec::with_capacity(cap);
                rows.push(v);
                Self::ComplexRows { tag, cols, rows }
            }
            Value::Leaf(Leaf::Scalar(s)) => {
                let mut packed = NumVec::with_capacity_for_tag(s.tag(), cap);
                packed.push(s)?;
                Self::Scalars(packed)
            }
            Value::Leaf(Leaf::Vec1D(v)) => {
                let (tag, cols) = (v.tag(), v.len());
                let mut rows = Vec::with_capacity(cap);
                rows.push(v);
                Self::Rows { tag, cols, rows }
            }
            other @ (Value::Cell(_)
            | Value::Leaf(
                Leaf::ComplexMatrix { .. }
                | Leaf::EmptyStructArray
                | Leaf::Matrix { .. }
                | Leaf::String(_),
            )
            | Value::Omit
            | Value::Struct(_)) => {
                let mut values = Vec::with_capacity(cap);
                values.push(other);
                Self::Mixed(values)
            }
        })
    }

    fn pushed(self, value: Value) -> Result<Self, MatError> {
        Ok(match self {
            Self::ComplexRows {
                tag,
                cols,
                mut rows,
            } => match value {
                Value::Leaf(Leaf::ComplexVec1D(v)) if v.tag() == tag && v.len() == cols => {
                    rows.push(v);
                    Self::ComplexRows { tag, cols, rows }
                }
                other @ (Value::Cell(_)
                | Value::Leaf(
                    Leaf::ComplexMatrix { .. }
                    | Leaf::ComplexScalar(_)
                    | Leaf::ComplexVec1D(_)
                    | Leaf::EmptyStructArray
                    | Leaf::Matrix { .. }
                    | Leaf::Scalar(_)
                    | Leaf::String(_)
                    | Leaf::Vec1D(_),
                )
                | Value::Omit
                | Value::Struct(_)) => Self::Mixed(
                    rows.into_iter()
                        .map(|v| Value::Leaf(Leaf::ComplexVec1D(v)))
                        .chain(iter::once(other))
                        .collect(),
                ),
            },
            Self::ComplexScalars(mut packed) => match value {
                Value::Leaf(Leaf::ComplexScalar(c)) if c.tag() == packed.tag() => {
                    packed.push(c)?;
                    Self::ComplexScalars(packed)
                }
                other @ (Value::Cell(_)
                | Value::Leaf(
                    Leaf::ComplexMatrix { .. }
                    | Leaf::ComplexScalar(_)
                    | Leaf::ComplexVec1D(_)
                    | Leaf::EmptyStructArray
                    | Leaf::Matrix { .. }
                    | Leaf::Scalar(_)
                    | Leaf::String(_)
                    | Leaf::Vec1D(_),
                )
                | Value::Omit
                | Value::Struct(_)) => Self::Mixed(
                    packed
                        .into_pairs()
                        .map(|c| Value::Leaf(Leaf::ComplexScalar(c)))
                        .chain(iter::once(other))
                        .collect(),
                ),
            },
            Self::Empty { cap } => Self::started(cap, value)?,
            Self::Mixed(mut values) => {
                values.push(value);
                Self::Mixed(values)
            }
            Self::Rows {
                tag,
                cols,
                mut rows,
            } => match value {
                Value::Leaf(Leaf::Vec1D(v)) if v.tag() == tag && v.len() == cols => {
                    rows.push(v);
                    Self::Rows { tag, cols, rows }
                }
                other @ (Value::Cell(_)
                | Value::Leaf(
                    Leaf::ComplexMatrix { .. }
                    | Leaf::ComplexScalar(_)
                    | Leaf::ComplexVec1D(_)
                    | Leaf::EmptyStructArray
                    | Leaf::Matrix { .. }
                    | Leaf::Scalar(_)
                    | Leaf::String(_)
                    | Leaf::Vec1D(_),
                )
                | Value::Omit
                | Value::Struct(_)) => Self::Mixed(
                    rows.into_iter()
                        .map(|v| Value::Leaf(Leaf::Vec1D(v)))
                        .chain(iter::once(other))
                        .collect(),
                ),
            },
            Self::Scalars(mut packed) => match value {
                Value::Leaf(Leaf::Scalar(s)) if s.tag() == packed.tag() => {
                    packed.push(s)?;
                    Self::Scalars(packed)
                }
                other @ (Value::Cell(_)
                | Value::Leaf(
                    Leaf::ComplexMatrix { .. }
                    | Leaf::ComplexScalar(_)
                    | Leaf::ComplexVec1D(_)
                    | Leaf::EmptyStructArray
                    | Leaf::Matrix { .. }
                    | Leaf::Scalar(_)
                    | Leaf::String(_)
                    | Leaf::Vec1D(_),
                )
                | Value::Omit
                | Value::Struct(_)) => Self::Mixed(
                    packed
                        .into_scalars()
                        .map(|s| Value::Leaf(Leaf::Scalar(s)))
                        .chain(iter::once(other))
                        .collect(),
                ),
            },
        })
    }

    fn finish(self, opts: &Options) -> Result<Value, MatError> {
        Ok(match self {
            Self::ComplexRows { tag, cols, rows } => {
                let count = rows.len();
                let total = count.checked_mul(cols).ok_or_else(|| {
                    MatError::Custom(format!(
                        "Matrix dimensions {count}x{cols} overflow the address space"
                    ))
                })?;
                let mut pairs = ComplexVec::with_capacity_for_tag(tag, total);
                for row in rows {
                    pairs.extend(row)?;
                }
                Value::Leaf(Leaf::ComplexMatrix {
                    rows: count,
                    cols,
                    pairs,
                })
            }
            Self::ComplexScalars(packed) => Value::Leaf(Leaf::ComplexVec1D(packed)),
            Self::Empty { .. } => match opts.empty_sequence_policy() {
                EmptySequencePolicy::DoubleArray => {
                    Value::Leaf(Leaf::Vec1D(NumVec::F64(Vec::new())))
                }
                EmptySequencePolicy::Cell => Value::Cell(Vec::new()),
            },
            Self::Mixed(values) => Value::Cell(values.into_iter().map(cell_element).collect()),
            Self::Rows { tag, cols, rows } => {
                let count = rows.len();
                let total = count.checked_mul(cols).ok_or_else(|| {
                    MatError::Custom(format!(
                        "Matrix dimensions {count}x{cols} overflow the address space"
                    ))
                })?;
                let mut vec = NumVec::with_capacity_for_tag(tag, total);
                for row in rows {
                    vec.extend(row)?;
                }
                Value::Leaf(Leaf::Matrix {
                    rows: count,
                    cols,
                    vec,
                })
            }
            Self::Scalars(packed) => Value::Leaf(Leaf::Vec1D(packed)),
        })
    }
}

fn cell_element(value: Value) -> Value {
    match value {
        Value::Omit => Value::Leaf(Leaf::EmptyStructArray),
        other @ (Value::Cell(_) | Value::Leaf(_) | Value::Struct(_)) => other,
    }
}

pub(crate) struct MapSer<'a> {
    fields: Vec<(String, Value)>,
    pending_key: Option<String>,
    opts: &'a Options,
}

impl<'a> MapSer<'a> {
    fn new(opts: &'a Options) -> Self {
        Self {
            fields: Vec::new(),
            pending_key: None,
            opts,
        }
    }
}

impl SerializeMap for MapSer<'_> {
    type Ok = Value;
    type Error = MatError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), MatError> {
        let key_val = key.serialize(ValueSerializer::new(self.opts))?;
        let key_str = match key_val {
            Value::Leaf(Leaf::String(s)) => s,
            other @ (Value::Cell(_)
            | Value::Leaf(
                Leaf::ComplexMatrix { .. }
                | Leaf::ComplexScalar(_)
                | Leaf::ComplexVec1D(_)
                | Leaf::EmptyStructArray
                | Leaf::Matrix { .. }
                | Leaf::Scalar(_)
                | Leaf::Vec1D(_),
            )
            | Value::Omit
            | Value::Struct(_)) => {
                return Err(MatError::UnsupportedType(match other.kind() {
                    "struct" => "map with non-string keys (struct as key)",
                    _ => "map with non-string keys",
                }));
            }
        };
        self.pending_key = Some(key_str);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), MatError> {
        let key = self.pending_key.take().ok_or_else(|| {
            MatError::Custom(String::from("a map value was written before its key"))
        })?;
        let val = value.serialize(ValueSerializer::new(self.opts))?;
        if !matches!(val, Value::Omit) {
            self.fields.push((key, val));
        }
        Ok(())
    }

    fn end(self) -> Result<Value, MatError> {
        Ok(Value::Struct(self.fields))
    }
}

pub(crate) struct StructSer<'a> {
    opts: &'a Options,
    kind: StructKind,
}

pub(crate) enum StructKind {
    Complex(ComplexTag, ComplexFields),
    Matrix(MatrixFields, MatrixKind),
    Plain(PlainStructFields),
}

#[derive(Clone, Copy)]
pub(crate) enum MatrixKind {
    Complex(ComplexTag),
    Numeric,
}

#[derive(Default)]
pub(crate) struct MatrixFields {
    rows: Option<usize>,
    cols: Option<usize>,
    data: Option<Value>,
}

#[derive(Default)]
pub(crate) struct ComplexFields {
    real: Option<ScalarNum>,
    imag: Option<ScalarNum>,
}

#[derive(Default)]
pub(crate) struct PlainStructFields {
    fields: Vec<(String, Value)>,
}

impl PlainStructFields {
    fn with_capacity(n: usize) -> Self {
        Self {
            fields: Vec::with_capacity(n),
        }
    }
}

impl SerializeStruct for StructSer<'_> {
    type Ok = Value;
    type Error = MatError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), MatError> {
        let vs = ValueSerializer::new(self.opts);
        match &mut self.kind {
            StructKind::Matrix(fields, _) => match key {
                "rows" => {
                    let v = value.serialize(vs)?;
                    fields.rows = Some(expect_usize(v, "matrix rows")?);
                }
                "cols" => {
                    let v = value.serialize(vs)?;
                    fields.cols = Some(expect_usize(v, "matrix cols")?);
                }
                "data" => {
                    let pinned = self
                        .opts
                        .with_empty_sequence_policy(EmptySequencePolicy::DoubleArray);
                    let v = value.serialize(ValueSerializer::new(&pinned))?;
                    fields.data = Some(v);
                }
                other => {
                    return Err(MatError::Custom(format!(
                        "unexpected field {other:?} in a matrix"
                    )));
                }
            },
            StructKind::Complex(tag, fields) => match key {
                "real" => fields.real = Some(expect_component(value.serialize(vs)?)?),
                "imag" => fields.imag = Some(expect_component(value.serialize(vs)?)?),
                other => {
                    return Err(MatError::Custom(format!(
                        "unexpected field {other:?} in a complex {} value",
                        tag.class().as_str()
                    )));
                }
            },
            StructKind::Plain(ps) => {
                let v = value.serialize(vs)?;
                ps.fields.push((String::from(key), v));
            }
        }
        Ok(())
    }

    fn end(self) -> Result<Value, MatError> {
        match self.kind {
            StructKind::Plain(ps) => Ok(Value::Struct(ps.fields)),
            StructKind::Matrix(fields, kind) => matrix_from_fields(fields, kind),
            StructKind::Complex(tag, fields) => {
                let re = fields
                    .real
                    .ok_or_else(|| MatError::MissingField(String::from("real")))?;
                let im = fields
                    .imag
                    .ok_or_else(|| MatError::MissingField(String::from("imag")))?;
                let n = ComplexNum::from_components(tag, re, im).ok_or_else(|| {
                    MatError::Custom(format!(
                        "complex {} fields must both be {}",
                        tag.class().as_str(),
                        tag.class().as_str()
                    ))
                })?;
                Ok(Value::Leaf(Leaf::ComplexScalar(n)))
            }
        }
    }
}

fn matrix_from_fields(fields: MatrixFields, kind: MatrixKind) -> Result<Value, MatError> {
    let rows = fields
        .rows
        .ok_or_else(|| MatError::MissingField(String::from("rows")))?;
    let cols = fields
        .cols
        .ok_or_else(|| MatError::MissingField(String::from("cols")))?;
    let data = fields
        .data
        .ok_or_else(|| MatError::MissingField(String::from("data")))?;
    let total = rows.checked_mul(cols).ok_or_else(|| {
        MatError::Custom(format!(
            "Matrix dimensions {rows}x{cols} overflow the address space"
        ))
    })?;
    let length_check = |actual: usize| -> Result<(), MatError> {
        if actual != total {
            let noun = if actual == 1 { "value" } else { "values" };
            return Err(MatError::Custom(format!(
                "the matrix has {actual} {noun}, but {rows}x{cols} needs {total}"
            )));
        }
        Ok(())
    };
    match (kind, data) {
        (MatrixKind::Numeric, Value::Leaf(Leaf::Vec1D(vec))) => {
            length_check(vec.len())?;
            Ok(Value::Leaf(Leaf::Matrix { rows, cols, vec }))
        }
        (MatrixKind::Complex(tag), Value::Leaf(Leaf::ComplexVec1D(pairs)))
            if pairs.tag() == tag =>
        {
            length_check(pairs.len())?;
            Ok(Value::Leaf(Leaf::ComplexMatrix { rows, cols, pairs }))
        }
        (MatrixKind::Complex(tag), Value::Leaf(Leaf::Vec1D(vec))) if vec.is_empty() => {
            length_check(0)?;
            Ok(Value::Leaf(Leaf::ComplexMatrix {
                rows,
                cols,
                pairs: ComplexVec::empty_with_tag(tag),
            }))
        }
        (_, other) => Err(MatError::Custom(format!(
            "matrix data must be a vector of its element type, got {}",
            other.kind()
        ))),
    }
}

fn expect_usize(v: Value, field: &str) -> Result<usize, MatError> {
    let converted = match v {
        Value::Leaf(Leaf::Scalar(ScalarNum::U64(x))) => usize::try_from(x).ok(),
        Value::Leaf(Leaf::Scalar(ScalarNum::U32(x))) => usize::try_from(x).ok(),
        Value::Leaf(Leaf::Scalar(ScalarNum::I64(x))) if x >= 0 => usize::try_from(x).ok(),
        Value::Leaf(Leaf::Scalar(ScalarNum::I32(x))) if x >= 0 => usize::try_from(x).ok(),
        Value::Leaf(Leaf::Scalar(ScalarNum::U16(x))) => Some(usize::from(x)),
        Value::Leaf(Leaf::Scalar(ScalarNum::U8(x))) => Some(usize::from(x)),
        other @ (Value::Cell(_)
        | Value::Leaf(
            Leaf::ComplexMatrix { .. }
            | Leaf::ComplexScalar(_)
            | Leaf::ComplexVec1D(_)
            | Leaf::EmptyStructArray
            | Leaf::Matrix { .. }
            | Leaf::Scalar(_)
            | Leaf::String(_)
            | Leaf::Vec1D(_),
        )
        | Value::Omit
        | Value::Struct(_)) => {
            return Err(MatError::Custom(format!(
                "{field} must be an unsigned integer, got {}",
                other.kind()
            )));
        }
    };
    converted.ok_or_else(|| MatError::Custom(format!("{field} value is out of range for usize")))
}

fn expect_component(v: Value) -> Result<ScalarNum, MatError> {
    match v {
        Value::Leaf(Leaf::Scalar(s)) => Ok(s),
        other @ (Value::Cell(_)
        | Value::Leaf(
            Leaf::ComplexMatrix { .. }
            | Leaf::ComplexScalar(_)
            | Leaf::ComplexVec1D(_)
            | Leaf::EmptyStructArray
            | Leaf::Matrix { .. }
            | Leaf::String(_)
            | Leaf::Vec1D(_),
        )
        | Value::Omit
        | Value::Struct(_)) => Err(MatError::Custom(format!(
            "a complex field must be a numeric scalar, got {}",
            other.kind()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::complex::numbers::Complex64;

    #[test]
    fn scalars_of_one_class_become_a_vector() {
        assert_eq!(
            to_value(&vec![1u8, 2, 3], &Options::default()).unwrap(),
            Value::Leaf(Leaf::Vec1D(NumVec::U8(vec![1, 2, 3]))),
        );
    }

    #[test]
    fn scalars_of_two_classes_become_a_cell_array() {
        assert_eq!(
            to_value(&(1u8, 2u16), &Options::default()).unwrap(),
            Value::Cell(vec![
                Value::Leaf(Leaf::Scalar(ScalarNum::U8(1))),
                Value::Leaf(Leaf::Scalar(ScalarNum::U16(2))),
            ]),
        );
    }

    #[test]
    fn rows_of_one_class_and_length_become_a_matrix() {
        assert_eq!(
            to_value(&vec![vec![1u8, 2], vec![3, 4]], &Options::default()).unwrap(),
            Value::Leaf(Leaf::Matrix {
                rows: 2,
                cols: 2,
                vec: NumVec::U8(vec![1, 2, 3, 4]),
            }),
        );
    }

    #[test]
    fn ragged_rows_become_a_cell_array() {
        assert_eq!(
            to_value(&vec![vec![1u8, 2], vec![3]], &Options::default()).unwrap(),
            Value::Cell(vec![
                Value::Leaf(Leaf::Vec1D(NumVec::U8(vec![1, 2]))),
                Value::Leaf(Leaf::Vec1D(NumVec::U8(vec![3]))),
            ]),
        );
    }

    #[test]
    fn scalar_after_row_converts_sequence_to_cell_array() {
        assert_eq!(
            to_value(&(vec![1u8, 2], 3u8), &Options::default()).unwrap(),
            Value::Cell(vec![
                Value::Leaf(Leaf::Vec1D(NumVec::U8(vec![1, 2]))),
                Value::Leaf(Leaf::Scalar(ScalarNum::U8(3))),
            ]),
        );
    }

    #[test]
    fn complex_rows_of_one_class_and_length_become_a_complex_matrix() {
        assert_eq!(
            to_value(
                &vec![
                    vec![Complex64::new(1.0, 2.0)],
                    vec![Complex64::new(3.0, 4.0)],
                ],
                &Options::default(),
            )
            .unwrap(),
            Value::Leaf(Leaf::ComplexMatrix {
                rows: 2,
                cols: 1,
                pairs: ComplexVec::F64(vec![(1.0, 2.0), (3.0, 4.0)]),
            }),
        );
    }

    #[test]
    fn omitted_sequence_element_becomes_empty_struct_array() {
        let opts = Options::default().with_null_policy(NullPolicy::Omit);
        assert_eq!(
            to_value(&(Some(1.0f64), None::<f64>), &opts).unwrap(),
            Value::Cell(vec![
                Value::Leaf(Leaf::Scalar(ScalarNum::F64(1.0))),
                Value::Leaf(Leaf::EmptyStructArray),
            ]),
        );
    }

    #[rstest::rstest]
    #[case::empty(vec![], "the matrix has 0 values, but 2x3 needs 6")]
    #[case::single_value(vec![1.0], "the matrix has 1 value, but 2x3 needs 6")]
    #[case::multiple_values(vec![1.0, 2.0], "the matrix has 2 values, but 2x3 needs 6")]
    fn matrix_serialization_reports_singular_and_plural_value_counts(
        #[case] data: Vec<f64>,
        #[case] expected: &str,
    ) {
        struct BadMatrix<'a> {
            data: &'a [f64],
        }

        impl Serialize for BadMatrix<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut state = serializer.serialize_struct(MATRIX_SENTINEL, 3)?;
                state.serialize_field("rows", &2usize)?;
                state.serialize_field("cols", &3usize)?;
                state.serialize_field("data", self.data)?;
                state.end()
            }
        }

        let err = to_value(&BadMatrix { data: &data }, &Options::default()).unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(message, expected);
    }
}
