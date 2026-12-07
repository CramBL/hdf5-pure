//! Dataset datatype and fill-value helpers for the Scale-Offset filter.

use hdf5_pure_core::{Datatype, DatatypeByteOrder, FormatError};
use hdf5_pure_filter::__private::{
    FillAvailability, ScaleOffsetByteOrder, ScaleOffsetFill, ScaleOffsetType,
};

use crate::fill_value::FillPattern;

/// Extracts scalar facts from a datatype supported by the Scale-Offset filter.
///
/// Returns [`None`] for byte orders other than little or big endian, integer sizes outside
/// 1, 2, 4, or 8 bytes, floating-point sizes other than 4 or 8 bytes, and other datatype classes.
pub fn scale_offset_type_from_datatype(dt: &Datatype) -> Option<ScaleOffsetType> {
    match dt {
        Datatype::FixedPoint(numeric) => {
            if !matches!(numeric.size().get(), 1 | 2 | 4 | 8) {
                return None;
            }
            let order = scale_offset_byte_order(numeric.byte_order())?;
            Some(ScaleOffsetType::integer(numeric.layout().signed(), order))
        }
        Datatype::FloatingPoint(numeric) => {
            if !matches!(numeric.size().get(), 4 | 8) {
                return None;
            }
            let order = scale_offset_byte_order(numeric.byte_order())?;
            Some(ScaleOffsetType::floating(order))
        }
        Datatype::Time(_)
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

fn scale_offset_byte_order(byte_order: DatatypeByteOrder) -> Option<ScaleOffsetByteOrder> {
    match byte_order {
        DatatypeByteOrder::LittleEndian => Some(ScaleOffsetByteOrder::LittleEndian),
        DatatypeByteOrder::BigEndian => Some(ScaleOffsetByteOrder::BigEndian),
        DatatypeByteOrder::Vax => None,
    }
}

/// Builds a [`ScaleOffsetFill`] from `availability` and `fill`.
///
/// Returns [`ScaleOffsetFill::Undefined`] when `availability` is [`FillAvailability::Undefined`]
/// without inspecting `fill`.
///
/// # Errors
///
/// Returns [`FormatError::UnreadableFillValue`] if `availability` is [`FillAvailability::Defined`]
/// and `fill` is [`FillPattern::UNKNOWN`].
pub fn scale_offset_fill_with_value(
    availability: FillAvailability,
    fill: FillPattern<'_>,
) -> Result<ScaleOffsetFill<'_>, FormatError> {
    match availability {
        FillAvailability::Defined => Ok(ScaleOffsetFill::Defined(fill.element()?)),
        FillAvailability::Undefined => Ok(ScaleOffsetFill::Undefined),
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::{FixedPointType, FloatingPointLayout, FloatingPointType};

    use super::*;

    #[test]
    fn scale_offset_type_from_datatype_classes() {
        let i32_ty = Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        );
        let so = scale_offset_type_from_datatype(&i32_ty).unwrap();
        assert_eq!(
            so,
            ScaleOffsetType::integer(true, ScaleOffsetByteOrder::LittleEndian)
        );

        let f64_ty = Datatype::FloatingPoint(
            FloatingPointType::from_layout(
                8,
                DatatypeByteOrder::BigEndian,
                FloatingPointLayout::IEEE754_BINARY64,
            )
            .unwrap(),
        );
        let so = scale_offset_type_from_datatype(&f64_ty).unwrap();
        assert_eq!(
            so,
            ScaleOffsetType::floating(ScaleOffsetByteOrder::BigEndian)
        );
    }

    #[test]
    fn scale_offset_fill_defers_unknown_pattern_until_fill_is_defined() {
        assert_eq!(
            scale_offset_fill_with_value(FillAvailability::Undefined, FillPattern::UNKNOWN)
                .unwrap(),
            ScaleOffsetFill::Undefined
        );
        assert_eq!(
            scale_offset_fill_with_value(FillAvailability::Defined, FillPattern::UNKNOWN)
                .unwrap_err(),
            FormatError::UnreadableFillValue
        );
    }
}
