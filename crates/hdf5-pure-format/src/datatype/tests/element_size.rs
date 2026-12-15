use alloc::vec;

use hdf5_pure_core::{ArrayType, Datatype, DatatypeByteOrder, FixedPointType};

#[test]
fn element_size_matches_fixed_point_size() {
    let dt = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    assert_eq!(dt.element_size().unwrap().get(), dt.type_size());
}

#[test]
fn type_size_includes_array_dimensions() {
    let dt = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    assert_eq!(dt.type_size(), 4);

    let dt = Datatype::Array(
        ArrayType::new(
            Datatype::FixedPoint(
                FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
            ),
            vec![3, 4],
        )
        .unwrap(),
    );
    assert_eq!(dt.type_size(), 48);
}
