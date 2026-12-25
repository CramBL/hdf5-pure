//! ZFP scalar types for dataset filter contexts.

use hdf5_pure_core::Datatype;
#[cfg(feature = "zfp")]
use hdf5_pure_filter::__private::ZfpElementType;

/// Returns the ZFP scalar type for a supported fixed-point or floating-point datatype.
///
/// Returns `None` for datatypes other than 32-bit and 64-bit floats or signed integers.
#[cfg(feature = "zfp")]
pub fn zfp_element_type_from_datatype(dt: &Datatype) -> Option<ZfpElementType> {
    match dt {
        Datatype::FloatingPoint(numeric) => match numeric.size().get() {
            4 => Some(ZfpElementType::F32),
            8 => Some(ZfpElementType::F64),
            _ => None,
        },
        Datatype::FixedPoint(numeric) if numeric.layout().signed() => match numeric.size().get() {
            4 => Some(ZfpElementType::I32),
            8 => Some(ZfpElementType::I64),
            _ => None,
        },
        Datatype::FixedPoint(_)
        | Datatype::Time(_)
        | Datatype::String { .. }
        | Datatype::BitField(_)
        | Datatype::Opaque { .. }
        | Datatype::Compound { .. }
        | Datatype::Reference { .. }
        | Datatype::Enumeration(_)
        | Datatype::VariableLength(_)
        | Datatype::Array { .. }
        | Datatype::Complex(_)
        | _ => None,
    }
}

/// Returns `None` when the `zfp` feature is disabled.
#[cfg(not(feature = "zfp"))]
pub fn zfp_element_type_from_datatype(_: &Datatype) -> Option<core::convert::Infallible> {
    None
}
