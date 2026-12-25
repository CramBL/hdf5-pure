//! Simplified [`DType`] summary and [`Datatype`] classification.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::DISPLAY_MAX_MEMBERS;
use hdf5_pure_core::__private::Dims;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::NumericKind;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::VariableLengthType;

/// Simplified datatype enum for the high-level API.
///
/// `DType` maps a parsed [`Datatype`] onto a coarser enum and implements
/// [`Display`](core::fmt::Display). Use [`Datatype`] and [`Datatype::numeric_kind`] instead.
///
/// | Variant | Meaning |
/// |---|---|
/// | [`F32`](Self::F32) / [`F64`](Self::F64) | standard IEEE 754 binary32 or binary64 float |
/// | [`I8`](Self::I8) / [`I16`](Self::I16) / [`I32`](Self::I32) / [`I64`](Self::I64) | standard signed integers |
/// | [`U8`](Self::U8) / [`U16`](Self::U16) / [`U32`](Self::U32) / [`U64`](Self::U64) | standard unsigned integers |
/// | [`String`](Self::String) | fixed-length string |
/// | [`VariableLengthString`](Self::VariableLengthString) | variable-length string |
/// | [`ObjectReference`](Self::ObjectReference) | HDF5 object reference (8-byte address) |
/// | [`Compound`](Self::Compound) | compound with classified fields |
/// | [`Enum`](Self::Enum) | enumeration with member names |
/// | [`Array`](Self::Array) | fixed-size array of a base type |
/// | [`Other`](Self::Other) | anything not classified above, storing the retained [`Datatype`] |
///
/// [`DType::Other`] stores the retained [`Datatype`] for native complex types, non-standard
/// numeric layouts, and other datatypes without a dedicated variant.
#[deprecated(note = "use `Datatype` and `Datatype::numeric_kind()` instead")]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum DType {
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    String,
    /// A compound's member name bytes and simplified field types, in declaration order.
    Compound(Vec<(DatatypeMemberName, Self)>),
    /// An enumeration's member name bytes, in declaration order.
    Enum(Vec<DatatypeMemberName>),
    Array(Box<Self>, Vec<u32>),
    VariableLengthString,
    /// HDF5 object reference (8-byte address).
    ObjectReference,
    /// A datatype outside the simplified variants.
    ///
    /// Retains the complete [`Datatype`] at the top level and inside compound
    /// fields or arrays. Native complex datatypes use this variant.
    Other(Box<Datatype>),
}

#[expect(
    deprecated,
    reason = "implements Display for deprecated DType for compatibility"
)]
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F64 => write!(f, "f64"),
            Self::I8 => write!(f, "i8"),
            Self::I16 => write!(f, "i16"),
            Self::I32 => write!(f, "i32"),
            Self::I64 => write!(f, "i64"),
            Self::U8 => write!(f, "u8"),
            Self::U16 => write!(f, "u16"),
            Self::U32 => write!(f, "u32"),
            Self::U64 => write!(f, "u64"),
            Self::String => write!(f, "string"),
            Self::VariableLengthString => write!(f, "vlen_string"),
            Self::ObjectReference => write!(f, "object_ref"),
            Self::Compound(fields) => {
                write!(f, "compound{{")?;
                for (i, (name, dt)) in fields.iter().take(DISPLAY_MAX_MEMBERS).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}: {dt}")?;
                }
                core_private::write_elided(f, fields.len().saturating_sub(DISPLAY_MAX_MEMBERS))?;
                write!(f, "}}")
            }
            Self::Enum(names) => {
                write!(f, "enum[")?;
                for (i, name) in names.iter().take(DISPLAY_MAX_MEMBERS).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}")?;
                }
                core_private::write_elided(f, names.len().saturating_sub(DISPLAY_MAX_MEMBERS))?;
                write!(f, "]")
            }
            Self::Array(base, dims) => write!(f, "array<{base}, {}>", Dims(dims)),
            Self::Other(dt) => write!(f, "other({dt})"),
        }
    }
}

/// Classifies a parsed [`Datatype`] into its simplified [`DType`] summary.
///
/// Standard numeric datatypes are classified through [`Datatype::numeric_kind`]. Datatypes
/// without a dedicated variant, including complex types and non-standard numeric layouts, are
/// retained in [`DType::Other`].
#[expect(
    deprecated,
    reason = "implements deprecated DType classification for compatibility"
)]
pub(crate) fn classify_datatype(dt: &Datatype) -> DType {
    if let Some(kind) = dt.numeric_kind() {
        return match kind {
            NumericKind::F32 => DType::F32,
            NumericKind::F64 => DType::F64,
            NumericKind::I8 => DType::I8,
            NumericKind::I16 => DType::I16,
            NumericKind::I32 => DType::I32,
            NumericKind::I64 => DType::I64,
            NumericKind::U8 => DType::U8,
            NumericKind::U16 => DType::U16,
            NumericKind::U32 => DType::U32,
            NumericKind::U64 => DType::U64,
        };
    }
    match dt {
        Datatype::String(_) => DType::String,
        Datatype::VariableLength(VariableLengthType::String(_)) => DType::VariableLengthString,
        Datatype::Compound(compound) => {
            let fields = compound
                .members()
                .iter()
                .map(|m| (m.name().clone(), classify_datatype(m.datatype())))
                .collect();
            DType::Compound(fields)
        }
        Datatype::Enumeration(datatype) => {
            let names = datatype
                .members()
                .iter()
                .map(|m| m.name().clone())
                .collect();
            DType::Enum(names)
        }
        Datatype::Array(array) => DType::Array(
            Box::new(classify_datatype(array.base_type())),
            array.dimensions().to_vec(),
        ),
        Datatype::Reference(reference) if reference.kind() == ReferenceKind::Object => {
            DType::ObjectReference
        }
        Datatype::FixedPoint(_)
        | Datatype::FloatingPoint(_)
        | Datatype::Time(_)
        | Datatype::BitField(_)
        | Datatype::Opaque(_)
        | Datatype::Reference(_)
        | Datatype::VariableLength(_)
        | Datatype::Complex(_)
        | _ => DType::Other(Box::new(dt.clone())),
    }
}
