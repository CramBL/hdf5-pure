use rstest::rstest;

use super::{BorrowedBody, ObjectHeaderVersion, TypedBody};
use crate::codec::{DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::link::LinkMessageView;

#[rstest]
#[case::exact_object(BorrowedBody::exact_object(BODY))]
#[case::version_1_record(BorrowedBody::object_header_record(BODY, ObjectHeaderVersion::One))]
#[case::version_2_record(BorrowedBody::object_header_record(BODY, ObjectHeaderVersion::Two))]
fn a_decoder_that_reports_more_bytes_than_the_body_holds_is_an_internal_error(
    #[case] body: BorrowedBody<'static>,
) {
    let err = body.decode::<Overclaim>(()).unwrap_err();
    assert_eq!(
        err,
        FormatError::Internal("metadata decoder consumed 5 bytes from a 2-byte frame".into())
    );
}

#[test]
fn a_projection_is_not_a_frame_of_its_typed_message() {
    // The `_` marker is ambiguous, and fails to compile, if `TypedBody` implements `DecodeFrame`.
    trait AmbiguousIfFrame<'a, Marker> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfFrame<'_, ()> for T {}
    struct Frame;
    impl<'a, T: DecodeFrame<'a>> AmbiguousIfFrame<'a, Frame> for T {}

    <LinkMessageView<'static> as AmbiguousIfFrame<'static, Frame>>::check();
    <TypedBody<'static, LinkMessageView<'static>> as AmbiguousIfFrame<'static, _>>::check();
}

#[derive(Debug)]
struct Overclaim;

impl DecodePrefix<'_> for Overclaim {
    type Context = ();
    type Error = FormatError;

    fn decode_prefix(_input: &[u8], (): ()) -> Result<Parsed<Self>, FormatError> {
        Ok(Parsed::from_prefix(Self, b"other"))
    }
}

impl Sealed for Overclaim {}

const BODY: &[u8] = b"ab";
