use alloc::vec;

use hdf5_pure_core::{ArrayType, Datatype, DatatypeByteOrder, FixedPointType, OffsetWidth};

#[test]
fn stored_size_matches_fixed_point_size() {
    let dt = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    assert_eq!(
        dt.stored_size(OffsetWidth::Eight).unwrap(),
        dt.fixed_size().unwrap()
    );
}

#[test]
fn fixed_size_includes_array_dimensions() {
    let dt = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    assert_eq!(dt.fixed_size().unwrap().get(), 4);

    let dt = Datatype::Array(
        ArrayType::new(
            Datatype::FixedPoint(
                FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
            ),
            vec![3, 4],
        )
        .unwrap(),
    );
    assert_eq!(dt.fixed_size().unwrap().get(), 48);
}
