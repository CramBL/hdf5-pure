use alloc::vec::Vec;

use crate::error::Error;
use crate::pipeline::buffer::{FilterBuffer, InitializedBuffer};

use super::super::{self as scaleoffset, ScaleOffset, ScaleOffsetFill, ScaleOffsetType};

pub(super) fn compress(input: &[u8], cd: &[u32]) -> Result<Vec<u8>, Error> {
    scaleoffset::compress(
        FilterBuffer::borrowed(input),
        cd,
        &mut InitializedBuffer::default(),
    )
    .map(FilterBuffer::into_owned)
}

pub(super) fn decompress(
    input: &[u8],
    cd: &[u32],
    max_output: Option<usize>,
) -> Result<Vec<u8>, Error> {
    scaleoffset::decompress(
        FilterBuffer::borrowed(input),
        cd,
        max_output,
        &mut InitializedBuffer::default(),
    )
    .map(FilterBuffer::into_owned)
}

pub(super) fn int_filter(size: u32, signed: bool, order: u32, nelmts: u32) -> Vec<u32> {
    let ty = ScaleOffsetType {
        class: scaleoffset::CLS_INTEGER,
        sign: if signed {
            scaleoffset::SGN_2
        } else {
            scaleoffset::SGN_NONE
        },
        order,
    };
    scaleoffset::build_cd_values(
        ScaleOffset::Integer(0),
        ty,
        size,
        nelmts,
        ScaleOffsetFill::Undefined,
    )
    .unwrap()
}

pub(super) fn float_filter(size: u32, decimals: i32, order: u32, nelmts: u32) -> Vec<u32> {
    let ty = ScaleOffsetType {
        class: scaleoffset::CLS_FLOAT,
        sign: scaleoffset::SGN_NONE,
        order,
    };
    scaleoffset::build_cd_values(
        ScaleOffset::FloatDScale(decimals),
        ty,
        size,
        nelmts,
        ScaleOffsetFill::Undefined,
    )
    .unwrap()
}
