use alloc::vec::Vec;

use rstest::rstest;

use crate::error::Error;
use crate::pipeline::buffer::{FilterBuffer, InitializedBuffer};

use super::super::{self as scaleoffset, ORDER_BE, ORDER_LE, PARM_SCALEFACTOR};
use super::support;

#[rstest]
#[case::one_byte(1, ORDER_LE)]
#[case::two_bytes(2, ORDER_BE)]
#[case::four_bytes(4, ORDER_LE)]
#[case::eight_bytes(8, ORDER_BE)]
fn full_width_modes_keep_storage_and_preserve_input_length(
    #[case] size: u32,
    #[case] order: u32,
    #[values(false, true)] owned: bool,
) {
    let raw = [1, 2, 3];
    let mut cd = support::int_filter(size, false, order, 1);
    cd[PARM_SCALEFACTOR] = size * 8;
    let input = view_input(&raw, owned);
    let pointer = input.as_slice().as_ptr();
    let mut spare = InitializedBuffer::from_vec(Vec::with_capacity(64));
    let spare_pointer = spare.as_ptr();
    let encoded = scaleoffset::compress(input, &cd, &mut spare).unwrap();
    assert_eq!(encoded.as_slice(), raw);
    assert_eq!(encoded.as_slice().as_ptr(), pointer);
    let decoded = scaleoffset::decompress(encoded, &cd, Some(8), &mut spare).unwrap();
    assert_eq!(decoded.as_slice(), raw);
    assert_eq!(decoded.as_slice().as_ptr(), pointer);
    assert_eq!(spare.as_ptr(), spare_pointer);
    assert_eq!(spare.initialized_len(), 0);
    let output = decoded.into_owned();
    assert_eq!(output, raw);
    if owned {
        assert_eq!(output.as_ptr(), pointer.wrapping_sub(2));
    } else {
        assert_ne!(output.as_ptr(), raw.as_ptr());
    }
}

#[rstest]
#[case::integer_one_byte(support::int_filter(1, false, ORDER_LE, 8), 8)]
#[case::integer_two_bytes(support::int_filter(2, true, ORDER_BE, 4), 16)]
#[case::integer_four_bytes(support::int_filter(4, false, ORDER_LE, 2), 32)]
#[case::integer_eight_bytes(support::int_filter(8, true, ORDER_BE, 1), 64)]
#[case::float_four_bytes(support::float_filter(4, 0, ORDER_LE, 2), 32)]
#[case::float_eight_bytes(support::float_filter(8, 0, ORDER_BE, 1), 64)]
fn raw_payload_views_retain_storage_and_exclude_headers_and_trailing_bytes(
    #[case] cd: Vec<u32>,
    #[case] bits: u8,
    #[values(false, true)] owned: bool,
) {
    let raw = [
        bits, 0, 0, 0, 8, 99, 99, 99, 99, 99, 99, 99, 99, 88, 88, 88, 88, 88, 88, 88, 88, 1, 2, 3,
        4, 5, 6, 7, 8, 77, 66,
    ];
    let input = view_input(&raw, owned);
    let pointer = input.as_slice().as_ptr();
    let mut spare = InitializedBuffer::from_vec(Vec::with_capacity(64));
    let spare_pointer = spare.as_ptr();
    let output = scaleoffset::decompress(input, &cd, Some(8), &mut spare).unwrap();
    assert_eq!(output.as_slice(), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(output.as_slice().as_ptr(), pointer.wrapping_add(21));
    assert_eq!(spare.as_ptr(), spare_pointer);
    assert_eq!(spare.initialized_len(), 0);
    let bytes = output.into_owned();
    assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7, 8]);
    if owned {
        assert_eq!(bytes.as_ptr(), pointer.wrapping_sub(2));
    }
}

#[rstest]
#[case::short_header(&[8, 0, 0, 0], "scaleoffset: chunk shorter than header")]
#[case::width_before_minval(&[9, 0, 0, 0, 8], "scaleoffset: minimum bit width exceeds the datatype size")]
#[case::short_minval(&[8, 0, 0, 0, 8], "scaleoffset: chunk too short for the minimum value")]
#[case::short_raw_header(&[8, 0, 0, 0, 0], "scaleoffset: chunk too short for raw payload")]
#[case::short_raw_payload(&[8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7], "scaleoffset: chunk too short for raw payload")]
fn raw_payload_views_preserve_header_error_order(
    #[case] input: &[u8],
    #[case] expected: &str,
    #[values(false, true)] owned: bool,
) {
    let cd = support::int_filter(1, false, ORDER_LE, 2);
    let mut spare = InitializedBuffer::from_vec(Vec::with_capacity(64));
    let pointer = spare.as_ptr();
    let error = scaleoffset::decompress(view_input(input, owned), &cd, Some(2), &mut spare)
        .err()
        .unwrap();
    assert_eq!(error, Error::ScaleOffset(expected.into()));
    assert_eq!(spare.as_ptr(), pointer);
    assert_eq!(spare.initialized_len(), 0);
    let valid = [
        8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 8,
    ];
    let output =
        scaleoffset::decompress(view_input(&valid, owned), &cd, Some(2), &mut spare).unwrap();
    assert_eq!(output.as_slice(), [7, 8]);
    assert_eq!(spare.as_ptr(), pointer);
    assert_eq!(spare.initialized_len(), 0);
}

#[rstest]
#[case::full_width(8)]
#[case::above_full_width(9)]
fn full_width_decode_checks_the_declared_size_before_the_width(#[case] bits: u32) {
    let mut cd = support::int_filter(1, false, ORDER_LE, 2);
    cd[PARM_SCALEFACTOR] = bits;
    assert_eq!(
        support::decompress(&[], &cd, Some(1)).unwrap_err(),
        Error::ScaleOffset(
            "scaleoffset: chunk declares 2 decoded bytes, more than the 1 the chunk can hold"
                .into()
        )
    );
}

#[test]
fn raw_payload_size_cannot_overflow_the_header_end() {
    let cd = support::int_filter(1, false, ORDER_LE, u32::MAX);
    let input = [
        8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(
        support::decompress(&input, &cd, None).unwrap_err(),
        Error::ScaleOffset("scaleoffset: chunk too short for raw payload".into())
    );
}

fn view_input(input: &[u8], owned: bool) -> FilterBuffer<'_> {
    if owned {
        let mut bytes = Vec::with_capacity(input.len() + 4);
        bytes.extend_from_slice(&[55, 44]);
        bytes.extend_from_slice(input);
        bytes.extend_from_slice(&[33, 22]);
        FilterBuffer::borrowed(&[])
            .replace(&mut InitializedBuffer::default(), bytes)
            .narrow(2..input.len() + 2)
            .unwrap()
    } else {
        FilterBuffer::borrowed(input)
    }
}
