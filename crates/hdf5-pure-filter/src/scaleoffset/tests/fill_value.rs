use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

use super::super::{
    self as scaleoffset, CLS_INTEGER, FILL_DEFINED, HEADER_LEN, ORDER_BE, ORDER_LE, PARM_CLASS,
    PARM_FILAVAIL, PARM_FILVAL, PARM_NELMTS, PARM_ORDER, PARM_SCALEFACTOR, PARM_SCALETYPE,
    PARM_SIGN, PARM_SIZE, SGN_2, SGN_NONE, SO_INT, ScaleOffset, ScaleOffsetFill, ScaleOffsetType,
    TOTAL_NPARMS,
};
use super::support;

// In `H5Z__scaleoffset_precompress_i` (`H5Zscaleoffset.c`, HDF5 2.2.0), the hand-expanded
// `signed char` branch assigns `*minval` on its fill-undefined full-precision return, while
// the fill-defined branch and the `H5Z_scaleoffset_check_{1,2}` macros leave it 0 for all
// other types and fill modes. Every fixture uses a nonzero minimum so the two cases differ.
#[test]
fn the_fill_undefined_fallback_carries_the_signed_char_minimum() {
    let minval_of = |raw: &[u8], size: u32, signed: bool| {
        let nelmts = raw.len() as u32 / size;
        let f = support::int_filter(size, signed, ORDER_LE, nelmts);
        let out = support::compress(raw, &f).unwrap();
        // The fixtures all spread past the point where packing can pay, so
        // each must have taken the full-precision fallback.
        assert_eq!(
            u32::from_le_bytes(out[..4].try_into().unwrap()),
            size * 8,
            "the fixture must reach the full-precision fallback"
        );
        u64::from_le_bytes(out[5..13].try_into().unwrap())
    };

    let i8_raw: Vec<u8> = [-128i8, 126, -128, 126, -1, -2, -3, -4]
        .iter()
        .map(|&v| v as u8)
        .collect();
    assert_eq!(minval_of(&i8_raw, 1, true), (-128i64) as u64);

    // Unsigned 1-byte values take the macro path, which leaves `minval` at 0. A separate fixture
    // is needed because the signed bytes read as unsigned span 126..=255 and reach the other
    // full-precision return.
    let u8_raw: Vec<u8> = vec![1, 255, 1, 255, 2, 3, 4, 5];
    assert_eq!(minval_of(&u8_raw, 1, false), 0);

    let i16_raw: Vec<u8> = [-32768i16, 32766, -32768, 32766, -1, -2, -3, -4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        minval_of(&i16_raw, 2, true),
        0,
        "signed, but two bytes wide"
    );

    // And the fill-defined half of the same 1-byte signed chunk, which the
    // crosscheck pins against the C library: the hand-expanded branch
    // assigns nothing there either.
    let mut defined = support::int_filter(1, true, ORDER_LE, i8_raw.len() as u32);
    defined[PARM_FILAVAIL] = FILL_DEFINED;
    let out = support::compress(&i8_raw, &defined).unwrap();
    assert_eq!(u64::from_le_bytes(out[5..13].try_into().unwrap()), 0);
}

// Matches `H5Z__scaleoffset_set_parms_fillval` across all element widths and byte orders,
// including `u64` values that span two `cd_values` entries, using `scaleoffset::read_fill_bits`.
#[test]
fn a_fill_value_round_trips_through_the_filter_parameters() {
    for (size, bits) in [
        (1u32, 0xA5u64),
        (2, 0xBEEF),
        (4, 0xDEAD_BEEF),
        (8, 0x0123_4567_89AB_CDEF),
    ] {
        for order in [ORDER_LE, ORDER_BE] {
            let ty = ScaleOffsetType {
                class: CLS_INTEGER,
                sign: SGN_NONE,
                order,
            };
            // The fill value as the dataset stores it: `size` bytes in the
            // dataset's own byte order.
            let mut bytes = Vec::new();
            scaleoffset::write_value(&mut bytes, bits, size as usize, order);
            let cd = scaleoffset::build_cd_values(
                ScaleOffset::Integer(0),
                ty,
                size,
                4,
                ScaleOffsetFill::Defined(Some(&bytes)),
            )
            .unwrap();

            assert_eq!(cd[PARM_FILAVAIL], FILL_DEFINED);
            assert_eq!(
                scaleoffset::read_fill_bits(&cd, size as usize).unwrap(),
                bits,
                "size {size}, order {order}"
            );
            // Entries past the value stay zero, as the reference leaves them.
            let used = (size as usize).div_ceil(4);
            assert!(cd[PARM_FILVAL + used..].iter().all(|&e| e == 0));
        }
    }

    // The library default is a defined fill value of zero, not an absent one.
    let ty = ScaleOffsetType {
        class: CLS_INTEGER,
        sign: SGN_NONE,
        order: ORDER_LE,
    };
    let cd = scaleoffset::build_cd_values(
        ScaleOffset::Integer(0),
        ty,
        4,
        4,
        ScaleOffsetFill::Defined(None),
    )
    .unwrap();
    assert_eq!(cd[PARM_FILAVAIL], FILL_DEFINED);
    assert_eq!(scaleoffset::read_fill_bits(&cd, 4).unwrap(), 0);

    // A datatype wider than the filter's own limit is rejected before
    // running the fill value off the end of the parameter array.
    for width in [0u32, 9, 16] {
        assert_eq!(
            scaleoffset::build_cd_values(
                ScaleOffset::Integer(0),
                ty,
                width,
                4,
                ScaleOffsetFill::Defined(Some(&vec![0u8; width as usize]))
            )
            .unwrap_err(),
            Error::ScaleOffset(format!("scaleoffset: unsupported datatype size {width}"))
        );
    }

    // A fill value that is not one element wide is rejected before
    // truncated or padded into a different value.
    for bad in [vec![1u8], vec![1u8; 8]] {
        assert_eq!(
            scaleoffset::build_cd_values(
                ScaleOffset::Integer(0),
                ty,
                4,
                4,
                ScaleOffsetFill::Defined(Some(&bad))
            )
            .unwrap_err(),
            Error::ScaleOffset(format!(
                "scaleoffset: fill value is {} bytes for a 4-byte datatype",
                bad.len()
            ))
        );
    }
}

#[test]
fn minbits_zero_with_fill_defined_reads_as_the_fill_value() {
    let nelmts = 5u32;
    let size = 4u32;
    let mut cd = vec![0u32; TOTAL_NPARMS];
    cd[PARM_SCALETYPE] = SO_INT;
    cd[PARM_SCALEFACTOR] = 0;
    cd[PARM_NELMTS] = nelmts;
    cd[PARM_CLASS] = CLS_INTEGER;
    cd[PARM_SIZE] = size;
    cd[PARM_SIGN] = SGN_NONE;
    cd[PARM_ORDER] = ORDER_LE;
    cd[PARM_FILAVAIL] = FILL_DEFINED;
    cd[PARM_FILVAL] = 99;
    let f = cd;
    // 21-byte header (minbits=0, minval=7) + 1-byte trailing pad.
    let mut chunk = Vec::with_capacity(HEADER_LEN + 1);
    chunk.extend_from_slice(&0u32.to_le_bytes());
    chunk.push(8);
    chunk.extend_from_slice(&7u64.to_le_bytes());
    chunk.extend_from_slice(&[0u8; HEADER_LEN - 13]);
    chunk.push(0);
    let out = support::decompress(&chunk, &f, None).unwrap();
    let got: Vec<u32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        got,
        vec![99u32; nelmts as usize],
        "minbits==0 with FILL_DEFINED reads as the fill value, not minval"
    );
}

#[test]
fn fill_defined_sentinel_emits_filval_not_minval() {
    let nelmts = 4u32;
    let size = 4u32;
    let mut cd = vec![0u32; TOTAL_NPARMS];
    cd[PARM_SCALETYPE] = SO_INT;
    cd[PARM_SCALEFACTOR] = 0;
    cd[PARM_NELMTS] = nelmts;
    cd[PARM_CLASS] = CLS_INTEGER;
    cd[PARM_SIZE] = size;
    cd[PARM_SIGN] = SGN_NONE;
    cd[PARM_ORDER] = ORDER_LE;
    cd[PARM_FILAVAIL] = FILL_DEFINED;
    cd[PARM_FILVAL] = 999;
    let f = cd;
    // minbits = 3 → reserved fill code = 7. Offsets [0, 1, 7, 2] decode to
    // [minval+0, minval+1, `filval`, minval+2] = [10, 11, 999, 12].
    let mut chunk = Vec::new();
    chunk.extend_from_slice(&3u32.to_le_bytes());
    chunk.push(8);
    chunk.extend_from_slice(&10u64.to_le_bytes());
    chunk.extend_from_slice(&[0u8; HEADER_LEN - 13]);
    chunk.extend_from_slice(&scaleoffset::pack_offsets(&[0, 1, 7, 2], 3, 4).unwrap());
    let out = support::decompress(&chunk, &f, None).unwrap();
    let got: Vec<u32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(got, vec![10u32, 11, 999, 12]);
}

// `cd_values` stores the fill value as little-endian 32-bit words independent of the
// dataset's byte order, matching libhdf5 on little-endian hosts. When the encoder recognizes
// `0x0BAD`, `[3, 4, 5]` fit in 2 bits.
#[test]
fn a_big_endian_fill_value_is_recognized() {
    let fill = 0x0BADu64;
    let values: Vec<u16> = vec![0x0BAD, 3, 4, 0x0BAD, 5];
    for order in [ORDER_LE, ORDER_BE] {
        let raw: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                if order == ORDER_LE {
                    v.to_le_bytes()
                } else {
                    v.to_be_bytes()
                }
            })
            .collect();
        let f = int_filter_with_fill(2, false, order, values.len() as u32, fill);
        let packed = support::compress(&raw, &f).unwrap();

        assert_eq!(
            u32::from_le_bytes(packed[..4].try_into().unwrap()),
            2,
            "order {order}: the fill value must be recognized, not packed"
        );
        assert_eq!(
            support::decompress(&packed, &f, None).unwrap(),
            raw,
            "order {order}: round trip"
        );
    }
}

#[test]
fn compress_round_trips_with_a_defined_fill_value() {
    let fill = 0xDEAD_u32;
    for (label, values) in [
        ("mixed", vec![10u32, fill, 11, 12, fill, 10]),
        ("all fill", vec![fill; 6]),
        ("no fill", vec![10u32, 11, 12, 13, 14, 15]),
        // min = 10, max = 13: a span of 4 needs 2 bits, whose all-ones
        // code is the offset 13 would otherwise take.
        ("sentinel collision", vec![10u32, 11, 12, 13, fill, 13]),
    ] {
        for order in [ORDER_LE, ORDER_BE] {
            let f = int_filter_with_fill(4, false, order, values.len() as u32, u64::from(fill));
            let raw: Vec<u8> = values
                .iter()
                .flat_map(|v| {
                    let le = v.to_le_bytes();
                    if order == ORDER_LE {
                        le.to_vec()
                    } else {
                        le.iter().rev().copied().collect()
                    }
                })
                .collect();
            let packed = support::compress(&raw, &f).unwrap();
            let out = support::decompress(&packed, &f, None).unwrap();
            assert_eq!(out, raw, "{label}, order {order}");
        }
    }
}

#[test]
fn float_compress_round_trips_with_a_defined_fill_value() {
    let decimals = 3;
    for size in [4u32, 8] {
        for order in [ORDER_LE, ORDER_BE] {
            for (label, values) in [
                ("mixed", vec![1.5f64, -999.0, 2.25, -999.0, 3.125]),
                ("all fill", vec![-999.0f64; 5]),
                ("no fill", vec![1.5f64, 2.25, 3.125, 4.0, 5.5]),
                // Scaled by 10^3 this spans 1024 values, a power of two where the largest offset
                // would collide with the all-ones fill code unless `minbits` is widened by 1.
                (
                    "sentinel collision",
                    vec![0.0f64, 1.023, 0.5, -999.0, 1.023],
                ),
            ] {
                let fill_bits = if size == 4 {
                    u64::from((-999.0f32).to_bits())
                } else {
                    (-999.0f64).to_bits()
                };
                let n = values.len() as u32;
                let f = float_filter_with_fill(size, decimals, order, n, fill_bits);
                let raw: Vec<u8> = values
                    .iter()
                    .flat_map(|v| {
                        let le = if size == 4 {
                            (*v as f32).to_bits().to_le_bytes().to_vec()
                        } else {
                            v.to_bits().to_le_bytes().to_vec()
                        };
                        if order == ORDER_LE {
                            le
                        } else {
                            le.iter().rev().copied().collect()
                        }
                    })
                    .collect();
                let packed = support::compress(&raw, &f).unwrap();
                let out = support::decompress(&packed, &f, None).unwrap();

                let got: Vec<f64> = out
                    .chunks_exact(size as usize)
                    .map(|c| {
                        let mut b = c.to_vec();
                        if order == ORDER_BE {
                            b.reverse();
                        }
                        if size == 4 {
                            f64::from(f32::from_bits(u32::from_le_bytes(b.try_into().unwrap())))
                        } else {
                            f64::from_bits(u64::from_le_bytes(b.try_into().unwrap()))
                        }
                    })
                    .collect();
                let tol = 0.501 * 10f64.powi(-decimals);
                assert_eq!(
                    got.len(),
                    values.len(),
                    "{label}, size {size}, order {order}"
                );
                for (g, v) in got.iter().zip(values.iter()) {
                    assert!(
                        (g - v).abs() <= tol,
                        "{label}, size {size}, order {order}: got {g}, want {v}"
                    );
                }
            }
        }
    }
}

// `precompress_integer` writes the chunk minimum on its second full-precision return, where
// the spread stays within `width_max - 2` and `ceil_log2` reaches the element width.
#[test]
fn the_second_full_precision_return_carries_the_chunk_minimum() {
    // u8 with min = 1 and max = 128: spread 127 stays within the guard (<= 253), and with a
    // defined fill value `ceil_log2(127 + 2) = 8` reaches full width.
    let values: Vec<u8> = vec![9, 1, 128, 9, 1, 128, 2, 3];
    let f = int_filter_with_fill(1, false, ORDER_LE, values.len() as u32, 9);
    let packed = support::compress(&values, &f).unwrap();
    assert_eq!(
        u32::from_le_bytes(packed[..4].try_into().unwrap()),
        8,
        "the fixture must reach the full width"
    );
    assert_eq!(
        u64::from_le_bytes(packed[5..13].try_into().unwrap()),
        1,
        "the second full-precision return carries the chunk minimum, not zero"
    );
    // Stored raw after the header, never packed at the full width.
    assert_eq!(&packed[HEADER_LEN..], &values[..]);
}

// Sweeps spans 1..=40 so `span + 1` crosses powers of two, where reserving one code point
// changes `minbits`.
#[test]
fn a_defined_fill_value_reserves_exactly_one_code_point() {
    let fill = 0xDEAD_u32;
    for span in 1..=40u32 {
        // `span` distinct values, 0..span, plus one fill element.
        let mut values: Vec<u32> = (0..span).collect();
        values.push(fill);
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n = values.len() as u32;

        let minbits_of = |f: &[u32]| {
            let packed = support::compress(&raw, f).unwrap();
            u32::from_le_bytes(packed[..4].try_into().unwrap())
        };

        // Without a defined fill value, `fill` would widen the span, so use a separate buffer.
        let plain: Vec<u8> = (0..span).flat_map(|v| v.to_le_bytes()).collect();
        let packed =
            support::compress(&plain, &support::int_filter(4, false, ORDER_LE, span)).unwrap();
        let plain_minbits = u32::from_le_bytes(packed[..4].try_into().unwrap());
        assert_eq!(
            plain_minbits,
            scaleoffset::ceil_log2(u64::from(span)),
            "span {span}"
        );

        assert_eq!(
            minbits_of(&int_filter_with_fill(
                4,
                false,
                ORDER_LE,
                n,
                u64::from(fill)
            )),
            scaleoffset::ceil_log2(u64::from(span) + 1),
            "span {span}: a defined fill value must reserve one code point, \
             no more and no less"
        );
    }
}

/// Builds integer filter parameters with a defined fill value through
/// [`scaleoffset::build_cd_values`].
fn int_filter_with_fill(size: u32, signed: bool, order: u32, nelmts: u32, fill: u64) -> Vec<u32> {
    // Through the writer: a test
    // helper that laid them out itself would agree with a writer that laid
    // them out wrongly.
    let mut bytes = Vec::new();
    scaleoffset::write_value(&mut bytes, fill, size as usize, order);
    scaleoffset::build_cd_values(
        ScaleOffset::Integer(0),
        ScaleOffsetType {
            class: CLS_INTEGER,
            sign: if signed { SGN_2 } else { SGN_NONE },
            order,
        },
        size,
        nelmts,
        ScaleOffsetFill::Defined(Some(&bytes)),
    )
    .unwrap()
}

/// Builds float filter parameters with a defined fill value.
fn float_filter_with_fill(
    size: u32,
    decimals: i32,
    order: u32,
    nelmts: u32,
    fill: u64,
) -> Vec<u32> {
    let mut f = support::float_filter(size, decimals, order, nelmts);
    f[PARM_FILAVAIL] = FILL_DEFINED;
    for (k, entry) in fill
        .to_le_bytes()
        .chunks(4)
        .take((size as usize).div_ceil(4))
        .enumerate()
    {
        let mut w = [0u8; 4];
        w[..entry.len()].copy_from_slice(entry);
        f[PARM_FILVAL + k] = u32::from_le_bytes(w);
    }
    f
}
