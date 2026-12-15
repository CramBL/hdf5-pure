use hdf5_pure_core::{Datatype, DatatypeByteOrder, FixedPointType, OffsetWidth};

#[test]
fn chunk_context_from_datatype_accepts_fixed_point() {
    let ordinary = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    let ctx = super::chunk_context_from_datatype(&[4], &ordinary, OffsetWidth::Eight).unwrap();
    assert_eq!(ctx.element_size.get(), 4);
}
