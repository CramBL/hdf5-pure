use alloc::boxed::Box;
use alloc::vec;

use hdf5_pure_core::{Datatype, DatatypeByteOrder, FixedPointType, FormatError};

#[test]
fn chunk_context_from_datatype_rejects_zero_width_array_and_accepts_fixed_point() {
    let degenerate = Datatype::Array {
        base_type: Box::new(Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )),
        dimensions: vec![0],
    };
    assert_eq!(
        super::chunk_context_from_datatype(&[4], &degenerate).unwrap_err(),
        FormatError::ZeroSizedDatatype { class: 10 }
    );

    let ordinary = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    let ctx = super::chunk_context_from_datatype(&[4], &ordinary).unwrap();
    assert_eq!(ctx.element_size.get(), 4);
}
