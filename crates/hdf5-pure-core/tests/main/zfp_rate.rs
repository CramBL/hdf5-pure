use core::cmp::Ordering;

use hdf5_pure_core::ZfpRate;
use rstest::rstest;

#[rstest]
#[case::subnormal(f64::from_bits(1))]
#[case::fractional(0.5)]
#[case::sixteen(16.0)]
#[case::maximum(64.0)]
fn zfp_rate_converts_to_f64_and_displays(#[case] raw: f64) {
    let rate = ZfpRate::try_from(raw).unwrap();
    assert_eq!(f64::from(rate), raw);
    assert_eq!(rate.to_string(), raw.to_string());
}

#[test]
fn zfp_rate_orders_by_numeric_value_and_implements_eq() {
    fn assert_eq_bound<T: Eq>() {}
    assert_eq_bound::<ZfpRate>();

    let low = ZfpRate::try_from(4.0).unwrap();
    let mid = ZfpRate::try_from(16.5).unwrap();
    let high = ZfpRate::MAX;

    assert_eq!(low.partial_cmp(&low), Some(Ordering::Equal));
    assert_eq!(low.partial_cmp(&mid), Some(Ordering::Less));
    assert_eq!(high.partial_cmp(&mid), Some(Ordering::Greater));
    assert!(low < mid);
    assert!(mid < high);
}
