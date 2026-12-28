use core::fmt::Debug;

use hdf5_pure_core::FormatError;
use hdf5_pure_format::__private::{DecodeFrame, DecodePrefix, Encode};
use test_util::conformance::FrameSpec;

#[track_caller]
pub(crate) fn assert_encode_contract<T>(value: &T) -> Vec<u8>
where
    T: Encode,
    T::Error: Into<FormatError>,
{
    let expected_len = value.encoded_len();
    let encoded = value.to_bytes().unwrap();
    assert_eq!(encoded.len(), expected_len);

    let mut exact = vec![0x5a; expected_len];
    assert_eq!(
        value.encode_into(&mut exact).map_err(Into::into),
        Ok(expected_len)
    );
    assert_eq!(exact, encoded);

    let mut padded = vec![0x5a; expected_len + 4];
    assert_eq!(
        value.encode_into(&mut padded).map_err(Into::into),
        Ok(expected_len)
    );
    assert_eq!(&padded[..expected_len], encoded.as_slice());
    assert_eq!(&padded[expected_len..], &[0x5a; 4]);

    for available in 0..expected_len {
        let mut short = vec![0xa5; available];
        let err: FormatError = value.encode_into(&mut short).unwrap_err().into();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: expected_len,
                available,
            }
        );
        assert_eq!(short, vec![0xa5; available]);
    }

    encoded
}

#[track_caller]
pub(crate) fn assert_decode_prefix_roundtrip<T, C>(
    frame: &[u8],
    context: C,
    extra: &[u8],
    expected: &T,
) where
    T: for<'input> DecodePrefix<'input, Context = C> + Debug + PartialEq,
    for<'input> <T as DecodePrefix<'input>>::Error: Debug,
{
    FrameSpec::new(frame).check_trailing_bytes(extra, |extended| {
        let (decoded, consumed) = T::decode_prefix(extended, context).unwrap().into_parts();
        assert_eq!(decoded, *expected);
        assert_eq!(consumed, frame.len());
    });
}

#[track_caller]
pub(crate) fn assert_decode_frame_roundtrip<T, C>(
    frame: &[u8],
    context: C,
    extra: &[u8],
    expected: &T,
) where
    C: Clone,
    T: for<'input> DecodeFrame<'input, Context = C> + Debug + PartialEq,
    for<'input> <T as DecodeFrame<'input>>::Error: Debug + Into<FormatError>,
{
    assert_eq!(T::decode_frame(frame, context.clone()).unwrap(), *expected);
    FrameSpec::new(frame).check_trailing_bytes(extra, |extended| {
        let err: FormatError = T::decode_frame(extended, context).unwrap_err().into();
        assert_eq!(
            err,
            FormatError::TrailingMetadataBytes {
                consumed: frame.len(),
                frame_len: extended.len(),
            }
        );
    });
}

#[track_caller]
pub(crate) fn assert_decode_prefix_truncated<T, C, E>(
    frame: &FrameSpec<'_>,
    context: C,
    assert_error: impl FnMut(usize, E),
) where
    C: Clone,
    T: for<'input> DecodePrefix<'input, Context = C, Error = E> + Debug,
{
    frame.check_truncated_prefixes(
        |prefix| T::decode_prefix(prefix, context.clone()),
        assert_error,
    );
}

#[track_caller]
pub(crate) fn assert_decode_frame_truncated<T, C, E>(
    frame: &FrameSpec<'_>,
    context: C,
    assert_error: impl FnMut(usize, E),
) where
    C: Clone,
    T: for<'input> DecodeFrame<'input, Context = C, Error = E> + Debug,
{
    frame.check_truncated_prefixes(
        |prefix| T::decode_frame(prefix, context.clone()),
        assert_error,
    );
}
