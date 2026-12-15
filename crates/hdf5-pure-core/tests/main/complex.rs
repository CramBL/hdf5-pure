use hdf5_pure_core::{
    ComplexType, Datatype, DatatypeByteOrder, FloatingPointType, FormatError, OffsetWidth,
};
use rstest::rstest;

#[rstest]
#[case::binary32(
    FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian),
    8,
    "complex<f32>"
)]
#[case::binary64_be(
    FloatingPointType::ieee754_binary64(DatatypeByteOrder::BigEndian),
    16,
    "complex<f64 be>"
)]
fn native_complex_preserves_component_and_element_size(
    #[case] component: FloatingPointType,
    #[case] size: u32,
    #[case] display: &str,
) {
    let complex = ComplexType::new(component).unwrap();
    assert_eq!(complex.component(), component);
    assert_eq!(complex.size().get(), size);
    let datatype = Datatype::Complex(complex);
    assert_eq!(datatype.fixed_size().unwrap().get(), size);
    assert_eq!(
        datatype.stored_size(OffsetWidth::Eight).unwrap().get(),
        size
    );
    assert_eq!(datatype.to_string(), display);
}

#[test]
fn native_complex_rejects_element_size_overflow() {
    let component = FloatingPointType::from_layout(
        0x8000_0000,
        DatatypeByteOrder::LittleEndian,
        FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian).layout(),
    )
    .unwrap();
    assert_eq!(
        ComplexType::new(component).unwrap_err(),
        FormatError::ComplexSizeOverflow {
            component_size: 0x8000_0000
        }
    );
}

#[test]
fn native_complex_accepts_largest_component_size() {
    let component = FloatingPointType::from_layout(
        u32::MAX / 2,
        DatatypeByteOrder::LittleEndian,
        FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian).layout(),
    )
    .unwrap();
    let complex = ComplexType::new(component).unwrap();
    assert_eq!(complex.component(), component);
    assert_eq!(complex.size().get(), u32::MAX - 1);
}

#[test]
fn complex_f32_and_f64_constructors_evaluate_in_const_context() {
    const COMPLEX_F32: ComplexType = ComplexType::f32();
    const COMPLEX_F64: ComplexType = ComplexType::f64();

    assert_eq!(
        COMPLEX_F32,
        ComplexType::new(FloatingPointType::f32()).unwrap()
    );
    assert_eq!(COMPLEX_F32.component(), FloatingPointType::f32());
    assert_eq!(COMPLEX_F32.size().get(), 8);

    assert_eq!(
        COMPLEX_F64,
        ComplexType::new(FloatingPointType::f64()).unwrap()
    );
    assert_eq!(COMPLEX_F64.component(), FloatingPointType::f64());
    assert_eq!(COMPLEX_F64.size().get(), 16);
}
