use hdf5_pure_filter::__private::{self as filter, Error as FilterError};
use rstest::rstest;

use crate::error::FormatError;

#[rstest]
#[case::deflate(FilterError::DeflateSizeExceeded { limit: 16, required: 17 }, "deflate: output exceeds expected chunk size of 16 bytes (possible decompression bomb)")]
#[case::lzf(FilterError::LzfSizeExceeded { limit: 16, required: 17 }, "lzf: output exceeds expected chunk size")]
fn output_size_limits_preserve_legacy_filter_errors(
    #[case] error: FilterError,
    #[case] expected: &str,
) {
    assert_eq!(
        FormatError::from(error),
        FormatError::FilterError(expected.into())
    );
}

#[test]
fn a_failed_filter_decode_preserves_the_public_error() {
    let lzf = filter::decompress_lzf(&[0x1f], None).unwrap_err();
    let err = FormatError::from(lzf);
    let FormatError::FilterError(reason) = err else {
        panic!("expected FilterError, got {err:?}");
    };
    assert_eq!(reason, "lzf: truncated literal run");
}
