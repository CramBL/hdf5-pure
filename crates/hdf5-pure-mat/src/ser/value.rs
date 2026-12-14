//! Intermediate value tree produced by `serde` serialization before MAT v7.3 emission.

use alloc::string::String;
use alloc::vec::Vec;

use crate::value::{ComplexNum, ComplexVec, NumVec, ScalarNum};

/// Node in the serialized MAT value tree.
#[derive(Debug, PartialEq)]
pub(crate) enum Value {
    Cell(Vec<Value>),
    Leaf(Leaf),
    Omit,
    Struct(Vec<(String, Value)>),
}

impl Value {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Cell(_) => "cell array",
            Self::Leaf(leaf) => leaf.kind(),
            Self::Omit => "none",
            Self::Struct(_) => "struct",
        }
    }
}

/// Leaf dataset value produced by [`crate::ser::value_ser::ValueSerializer`].
#[derive(Debug, PartialEq)]
pub(crate) enum Leaf {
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
            Self::ComplexMatrix { .. } => "complex matrix",
            Self::ComplexScalar(_) => "complex scalar",
            Self::ComplexVec1D(_) => "complex vector",
            Self::EmptyStructArray => "empty struct array",
            Self::Matrix { .. } => "2-D matrix",
            Self::Scalar(_) => "scalar",
            Self::String(_) => "string",
            Self::Vec1D(_) => "1-D vector",
        }
    }
}
