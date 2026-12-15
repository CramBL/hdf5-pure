use hdf5_pure_core::DeflateLevel;
use rstest::rstest;

#[rstest]
#[case::zero(DeflateLevel::Zero, 0, "0")]
#[case::one(DeflateLevel::One, 1, "1")]
#[case::two(DeflateLevel::Two, 2, "2")]
#[case::three(DeflateLevel::Three, 3, "3")]
#[case::four(DeflateLevel::Four, 4, "4")]
#[case::five(DeflateLevel::Five, 5, "5")]
#[case::six(DeflateLevel::Six, 6, "6")]
#[case::seven(DeflateLevel::Seven, 7, "7")]
#[case::eight(DeflateLevel::Eight, 8, "8")]
#[case::nine(DeflateLevel::Nine, 9, "9")]
fn deflate_level_converts_to_u8_and_displays(
    #[case] level: DeflateLevel,
    #[case] raw: u8,
    #[case] expected_display: &str,
) {
    assert_eq!(u8::from(level), raw);
    assert_eq!(level.to_string(), expected_display);
}

#[test]
fn deflate_level_orders_from_zero_to_nine() {
    let mut levels = [
        DeflateLevel::Nine,
        DeflateLevel::Zero,
        DeflateLevel::Six,
        DeflateLevel::Three,
        DeflateLevel::One,
        DeflateLevel::Eight,
        DeflateLevel::Two,
        DeflateLevel::Seven,
        DeflateLevel::Four,
        DeflateLevel::Five,
    ];
    levels.sort();
    assert_eq!(
        levels,
        [
            DeflateLevel::Zero,
            DeflateLevel::One,
            DeflateLevel::Two,
            DeflateLevel::Three,
            DeflateLevel::Four,
            DeflateLevel::Five,
            DeflateLevel::Six,
            DeflateLevel::Seven,
            DeflateLevel::Eight,
            DeflateLevel::Nine,
        ]
    );
}
