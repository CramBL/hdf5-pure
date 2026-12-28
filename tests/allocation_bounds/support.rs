pub(super) fn assert_f64_bytes(bytes: &[u8], values: impl Iterator<Item = f64>) {
    let expected: Vec<_> = values.flat_map(f64::to_le_bytes).collect();
    assert_eq!(bytes, expected);
}
