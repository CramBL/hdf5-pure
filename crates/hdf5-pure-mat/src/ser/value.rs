//! Intermediate value tree produced by the serde serializer.

use crate::value::{ComplexNum, ComplexVec, NumVec, ScalarNum};

#[derive(Debug, PartialEq)]
pub(super) enum Value {
    Cell(Vec<Value>),
    Leaf(Leaf),
    Omit,
    Struct(Vec<(String, Value)>),
}

impl Value {
    pub(super) fn kind(&self) -> &'static str {
        match self {
            Value::Cell(_) => "cell array",
            Value::Leaf(leaf) => leaf.kind(),
            Value::Omit => "none",
            Value::Struct(_) => "struct",
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum Leaf {
    ComplexMatrix {
        rows: usize,
        cols: usize,
        pairs: ComplexVec,
    },
    ComplexScalar(ComplexNum),
    ComplexVec1D(ComplexVec),
    EmptyStructArray,
    Matrix {
        rows: usize,
        cols: usize,
        vec: NumVec,
    },
    Scalar(ScalarNum),
    String(String),
    Vec1D(NumVec),
}

impl Leaf {
    fn kind(&self) -> &'static str {
        match self {
            Leaf::ComplexMatrix { .. } => "complex matrix",
            Leaf::ComplexScalar(_) => "complex scalar",
            Leaf::ComplexVec1D(_) => "complex vector",
            Leaf::EmptyStructArray => "empty struct array",
            Leaf::Matrix { .. } => "2-D matrix",
            Leaf::Scalar(_) => "scalar",
            Leaf::String(_) => "string",
            Leaf::Vec1D(_) => "1-D vector",
        }
    }
}
