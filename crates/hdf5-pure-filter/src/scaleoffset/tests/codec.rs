use alloc::format;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

use super::super::{
    self as scaleoffset, CLS_FLOAT, CLS_INTEGER, FILL_DEFINED, FillAvailability, HEADER_LEN,
    ORDER_BE, ORDER_LE, PARM_CLASS, PARM_FILAVAIL, PARM_NELMTS, PARM_ORDER, PARM_SCALEFACTOR,
    PARM_SCALETYPE, PARM_SIZE, SGN_2, SGN_NONE, SO_FLOAT_ESCALE, SO_INT, ScaleOffset,
    ScaleOffsetByteOrder, ScaleOffsetFill, ScaleOffsetType, TOTAL_NPARMS,
};
use super::support;

#[test]
fn scale_offset_mode_returns_modes_and_rejects_invalid_parameters() {
    // Lossless integer is recovered (the only mode repack will re-emit).
    let f = support::int_filter(4, true, ORDER_LE, 16);
    assert_eq!(
        scaleoffset::scale_offset_mode(&f),
        Some((ScaleOffset::Integer(0), FillAvailability::Undefined))
    );

    // Lossy float D-scale is recognized as such. Repack rejects it upstream.
    let f = support::float_filter(8, 3, ORDER_LE, 16);
    assert_eq!(
        scaleoffset::scale_offset_mode(&f),
        Some((ScaleOffset::FloatDScale(3), FillAvailability::Undefined))
    );

    // A defined fill value is recovered as one, so repack re-applies the
    // availability recorded by the source.
    let mut fill_defined = support::int_filter(4, true, ORDER_LE, 16);
    fill_defined[PARM_FILAVAIL] = FILL_DEFINED;
    assert_eq!(
        scaleoffset::scale_offset_mode(&fill_defined),
        Some((ScaleOffset::Integer(0), FillAvailability::Defined))
    );

    // Neither availability: a value the reference never writes, so what it
    // would mean is undefined and re-applying it would be a guess.
    let mut bad = support::int_filter(4, true, ORDER_LE, 16);
    bad[PARM_FILAVAIL] = 2;
    assert_eq!(scaleoffset::scale_offset_mode(&bad), None);

    // Too-short parameter arrays -> None, never a panic.
    assert_eq!(scaleoffset::scale_offset_mode(&[]), None);
    assert_eq!(scaleoffset::scale_offset_mode(&[SO_INT, 0]), None);
}

// C `llround`/`lroundf` rounds half away from zero, disagreeing with `floor(x + 0.5)` at the
// largest float below 0.5.
#[test]
fn rounding_is_llround_and_not_the_rounded_sum() {
    // The half-way cases themselves round away from zero, in both signs and
    // at every magnitude where a half is representable.
    for (x, want) in [
        (0.5f64, 1i64),
        (-0.5, -1),
        (1.5, 2),
        (-1.5, -2),
        (2.5, 3),
        (-2.5, -3),
        (0.0, 0),
        (0.4, 0),
        (-0.4, 0),
        (7.0, 7),
    ] {
        assert_eq!(scaleoffset::round_half_away_f64(x), want, "f64 round({x})");
    }

    // The largest double below one half: the sum `x + 0.5` rounds up to
    // exactly 1.0, where rounding `x` itself gives 0.
    let below_half = 0.499_999_999_999_999_94f64;
    assert!(below_half < 0.5 && below_half + 0.5 == 1.0);
    assert_eq!(scaleoffset::round_half_away_f64(below_half), 0);
    assert_eq!(scaleoffset::round_half_away_f64(-below_half), 0);

    // The `f32` counterpart, where the sum rounds to exactly 1.0.
    let below_half_f32 = 0.499_999_97f32;
    assert!(below_half_f32 < 0.5 && below_half_f32 + 0.5 == 1.0);
    assert_eq!(scaleoffset::round_half_away_f32(below_half_f32), 0);
    assert_eq!(scaleoffset::round_half_away_f32(-below_half_f32), 0);
    assert_eq!(scaleoffset::round_half_away_f32(0.5), 1);
    assert_eq!(scaleoffset::round_half_away_f32(-2.5), -3);

    // Past the point where consecutive floats are more than 1 apart every
    // value is already an integer, and beyond the integer range the cast
    // saturates on overflow (C leaves it undefined).
    assert_eq!(scaleoffset::round_half_away_f64(1e300), i64::MAX);
    assert_eq!(scaleoffset::round_half_away_f64(-1e300), i64::MIN);
    assert_eq!(scaleoffset::round_half_away_f32(1e30), i64::MAX);
    assert_eq!(scaleoffset::round_half_away_f64(f64::NAN), 0);
    assert_eq!(scaleoffset::round_half_away_f32(f32::NAN), 0);
    // Either side of the constant that separates the two branches.
    let integral = (1u64 << 52) as f64;
    assert_eq!(scaleoffset::round_half_away_f64(integral), 1 << 52);
    assert_eq!(
        scaleoffset::round_half_away_f64(integral - 1.0),
        (1 << 52) - 1
    );
    assert_eq!(scaleoffset::round_half_away_f64(-integral), -(1 << 52));
}

#[test]
fn ceil_log2_matches_reference() {
    assert_eq!(scaleoffset::ceil_log2(0), 1);
    assert_eq!(scaleoffset::ceil_log2(1), 0);
    assert_eq!(scaleoffset::ceil_log2(2), 1);
    assert_eq!(scaleoffset::ceil_log2(3), 2);
    assert_eq!(scaleoffset::ceil_log2(4), 2);
    assert_eq!(scaleoffset::ceil_log2(5), 3);
    assert_eq!(scaleoffset::ceil_log2(255), 8);
    assert_eq!(scaleoffset::ceil_log2(256), 8);
    assert_eq!(scaleoffset::ceil_log2(257), 9);
}

#[test]
fn integer_unsigned_roundtrip_le_and_be() {
    let vals = [100u32, 105, 101, 110, 100, 128];
    roundtrip_u32(&vals, ORDER_LE);
    roundtrip_u32(&vals, ORDER_BE);
}

#[test]
fn integer_signed_roundtrip_with_negatives() {
    let vals: [i16; 6] = [-100, -50, -100, 0, 27, -99];
    for &order in &[ORDER_LE, ORDER_BE] {
        let mut raw = Vec::new();
        for &v in &vals {
            if order == ORDER_LE {
                raw.extend_from_slice(&v.to_le_bytes());
            } else {
                raw.extend_from_slice(&v.to_be_bytes());
            }
        }
        let f = support::int_filter(2, true, order, vals.len() as u32);
        let comp = support::compress(&raw, &f).unwrap();
        let dec = support::decompress(&comp, &f, None).unwrap();
        assert_eq!(dec, raw, "order {order}");
    }
}

#[test]
fn integer_all_equal_uses_minbits_zero() {
    let vals = [7u32; 5];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let f = support::int_filter(4, false, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    // minbits == 0 -> 21-byte header + 1 trailing byte.
    assert_eq!(comp.len(), HEADER_LEN + 1);
    assert_eq!(u32::from_le_bytes([comp[0], comp[1], comp[2], comp[3]]), 0);
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}

#[test]
fn integer_full_range_uses_raw_path() {
    // 0 and u32::MAX force the full-precision (raw) path.
    let vals = [0u32, u32::MAX, 123];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let f = support::int_filter(4, false, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    assert_eq!(comp.len(), HEADER_LEN + raw.len());
    assert_eq!(u32::from_le_bytes([comp[0], comp[1], comp[2], comp[3]]), 32);
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}

#[test]
fn integer_u8_roundtrip() {
    let raw = vec![10u8, 11, 12, 250, 10, 200];
    let f = support::int_filter(1, false, ORDER_LE, raw.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}

#[test]
fn integer_i64_roundtrip() {
    let vals: [i64; 4] = [-1_000_000, 5, -999_999, 42];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let f = support::int_filter(8, true, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}

#[test]
fn float_dscale_roundtrip_within_tolerance() {
    let vals = [1.234f64, 1.235, 1.250, 1.111, 1.234, 1.999];
    let decimals = 3;
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let f = support::float_filter(8, decimals, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec.len(), raw.len());
    let got: Vec<f64> = dec
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(got.len(), vals.len());
    let tol = 0.5 * 10f64.powi(-decimals);
    for (g, v) in got.iter().zip(vals.iter()) {
        assert!((g - v).abs() <= tol, "got {g}, want {v}");
    }
}

#[test]
fn float32_dscale_roundtrip_be() {
    let vals = [10.25f32, 10.50, 10.75, 10.00, 10.25];
    let decimals = 2;
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    let f = support::float_filter(4, decimals, ORDER_BE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec.len(), raw.len());
    let got: Vec<f32> = dec
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_be_bytes(*c))
        .collect();
    assert_eq!(got.len(), vals.len());
    let tol = 0.5 * 10f32.powi(-decimals);
    for (g, v) in got.iter().zip(vals.iter()) {
        assert!((g - v).abs() <= tol, "got {g}, want {v}");
    }
}

#[test]
fn decompress_rejects_chunk_shorter_than_packed_header() {
    let f = support::int_filter(4, false, ORDER_LE, 4);
    let mut bad = Vec::new();
    bad.extend_from_slice(&3u32.to_le_bytes()); // minbits = 3
    bad.push(8); // minval size
    bad.extend_from_slice(&0u64.to_le_bytes()); // minval (bytes 5..13)
    // Only 13 bytes total: shorter than the 21-byte header.
    assert_eq!(
        support::decompress(&bad, &f, None).unwrap_err(),
        Error::ScaleOffset("scaleoffset: chunk too short for packed payload".to_string())
    );
}

#[test]
fn header_byte_layout() {
    // Four u32 values with min=5 and max=9: span 5, minbits 3.
    let vals = [5u32, 9, 6, 5];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let f = support::int_filter(4, false, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    assert_eq!(u32::from_le_bytes([comp[0], comp[1], comp[2], comp[3]]), 3);
    assert_eq!(comp[4], 8); // sizeof(minval)
    let minval = u64::from_le_bytes(comp[5..13].try_into().unwrap());
    assert_eq!(minval, 5);
    assert_eq!(&comp[13..21], &[0u8; 8]); // padding
}

// A zero-bit chunk expands from its header alone, so the output bound comes from the pipeline.
#[test]
fn decompress_rejects_declared_size_above_output_cap() {
    // A 21-byte header declaring 2^28 elements of 8 bytes.
    let mut chunk = vec![0u8; HEADER_LEN];
    chunk[4] = 8; // sizeof(minval), minbits stays 0

    let huge = support::int_filter(8, true, ORDER_LE, 1 << 28);
    assert_eq!(
        support::decompress(&chunk, &huge, Some(4096)).unwrap_err(),
        Error::ScaleOffset(
            "scaleoffset: chunk declares 2147483648 decoded bytes, more than the \
             4096 the chunk can hold"
                .to_string()
        )
    );

    let fits = support::int_filter(8, true, ORDER_LE, 512);
    assert_eq!(
        support::decompress(&chunk, &fits, Some(4096))
            .unwrap()
            .len(),
        4096
    );
    assert_eq!(
        support::decompress(&chunk, &fits, None).unwrap().len(),
        4096
    );
}

#[test]
fn build_cd_values_rejects_mismatched_mode() {
    let int_ty = ScaleOffsetType {
        class: CLS_INTEGER,
        sign: SGN_2,
        order: ORDER_LE,
    };
    assert_eq!(
        scaleoffset::build_cd_values(
            ScaleOffset::FloatDScale(2),
            int_ty,
            4,
            10,
            ScaleOffsetFill::Undefined
        )
        .unwrap_err(),
        Error::ScaleOffset(
            "scaleoffset: float D-scale mode requires a floating-point dataset".to_string()
        )
    );
    let float_ty = ScaleOffsetType {
        class: CLS_FLOAT,
        sign: SGN_NONE,
        order: ORDER_LE,
    };
    assert_eq!(
        scaleoffset::build_cd_values(
            ScaleOffset::Integer(0),
            float_ty,
            8,
            10,
            ScaleOffsetFill::Undefined
        )
        .unwrap_err(),
        Error::ScaleOffset("scaleoffset: integer mode requires an integer dataset".to_string())
    );
}

// Compressing and decompressing pass a full-width integer chunk through without a header and
// reject a width above the datatype width.
#[test]
fn a_full_width_scale_factor_passes_the_chunk_through_both_ways() {
    let raw: Vec<u8> = (0..40u8).collect();

    for size in [1u32, 2, 4, 8] {
        let bits = size * 8;
        let nelmts = raw.len() as u32 / size;

        let mut f = support::int_filter(size, false, ORDER_LE, nelmts);
        f[PARM_SCALEFACTOR] = bits;
        assert_eq!(
            support::compress(&raw, &f).unwrap(),
            raw,
            "size {size}: compress"
        );
        assert_eq!(
            support::decompress(&raw, &f, None).unwrap(),
            raw,
            "size {size}: decompress"
        );

        // One bit past the datatype is not a width at all.
        f[PARM_SCALEFACTOR] = bits + 1;
        let expected = Error::ScaleOffset(format!(
            "scaleoffset: requested minimum bit width {} exceeds the {bits}-bit datatype",
            bits + 1
        ));
        assert_eq!(
            support::compress(&raw, &f).unwrap_err(),
            expected,
            "size {size}: compress"
        );
        assert_eq!(
            support::decompress(&raw, &f, None).unwrap_err(),
            expected,
            "size {size}: decompress"
        );
    }
}

// libhdf5 validates class and scale type before the full-width pass-through.
#[test]
fn a_pass_through_width_does_not_skip_the_class_check() {
    let raw = vec![0u8; 32];
    // Float class with the integer scale type at the pass-through width.
    let mut f = support::float_filter(4, 0, ORDER_LE, 8);
    f[PARM_SCALETYPE] = SO_INT;
    f[PARM_SCALEFACTOR] = 32;
    assert_eq!(
        support::compress(&raw, &f).unwrap_err(),
        Error::ScaleOffset("scaleoffset: float class requires D-scale scale type".to_string())
    );

    // Integer class with float E-scale at the pass-through width.
    let mut f = support::int_filter(4, false, ORDER_LE, 8);
    f[PARM_SCALETYPE] = SO_FLOAT_ESCALE;
    f[PARM_SCALEFACTOR] = 32;
    assert_eq!(
        support::compress(&raw, &f).unwrap_err(),
        Error::ScaleOffset("scaleoffset: integer class requires integer scale type".to_string())
    );
}

// libhdf5 also rejects float E-scale before reading the payload.
#[test]
fn decompress_rejects_escale() {
    let mut cd = vec![0u32; TOTAL_NPARMS];
    cd[PARM_SCALETYPE] = SO_FLOAT_ESCALE;
    cd[PARM_NELMTS] = 4;
    cd[PARM_CLASS] = CLS_FLOAT;
    cd[PARM_SIZE] = 4;
    cd[PARM_ORDER] = ORDER_LE;
    let f = cd;
    let chunk = vec![0u8; HEADER_LEN + 4];
    assert_eq!(
        support::decompress(&chunk, &f, None).unwrap_err(),
        Error::ScaleOffset("scaleoffset: float E-scale method is not supported".to_string())
    );
}

#[test]
fn decompress_rejects_oversized_minbits_header() {
    let f = support::int_filter(4, false, ORDER_LE, 4);
    // size=4 → full_bits=32. Set minbits=33.
    let mut bad = Vec::new();
    bad.extend_from_slice(&33u32.to_le_bytes());
    bad.push(8);
    bad.extend_from_slice(&0u64.to_le_bytes());
    bad.extend_from_slice(&[0u8; HEADER_LEN - 13]);
    bad.extend_from_slice(&[0u8; 16]); // dummy payload
    assert_eq!(
        support::decompress(&bad, &f, None).unwrap_err(),
        Error::ScaleOffset("scaleoffset: minbits exceeds datatype size".to_string())
    );
}

#[test]
fn integer_i8_roundtrip_with_negatives() {
    let vals: [i8; 6] = [-100, -50, 0, 27, -99, 100];
    let raw: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    let f = support::int_filter(1, true, ORDER_LE, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}

// Exercises `precompress_integer` and `precompress_float` with `nelmts == 1`, where `span` is
// 1 and `minbits` is 0.
#[test]
fn single_element_chunk_roundtrip() {
    let raw = 42u32.to_le_bytes().to_vec();
    let f = support::int_filter(4, false, ORDER_LE, 1);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);

    let raw = 3.14f64.to_le_bytes().to_vec();
    let f = support::float_filter(8, 3, ORDER_LE, 1);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    let got = f64::from_le_bytes(dec.as_slice().try_into().unwrap());
    assert!((got - 3.14).abs() <= 0.5e-3);
}

#[test]
fn an_integer_chunk_round_trips_and_a_zero_element_size_is_rejected() {
    let scalar = ScaleOffsetType::integer(false, ScaleOffsetByteOrder::LittleEndian);
    let cd = scaleoffset::build_cd_values(
        ScaleOffset::Integer(0),
        scalar,
        1,
        3,
        ScaleOffsetFill::Undefined,
    )
    .unwrap();
    assert_eq!(
        cd,
        [2, 0, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        scaleoffset::scale_offset_mode(&cd),
        Some((ScaleOffset::Integer(0), FillAvailability::Undefined))
    );

    let encoded = support::compress(&[4, 5, 6], &cd).unwrap();
    let mut expected = vec![2, 0, 0, 0, 8];
    expected.extend_from_slice(&4u64.to_le_bytes());
    expected.extend_from_slice(&[0; 8]);
    expected.push(0x18);
    assert_eq!(encoded, expected);
    assert_eq!(
        support::decompress(&encoded, &cd, Some(3)).unwrap(),
        [4, 5, 6]
    );

    assert_eq!(
        scaleoffset::build_cd_values(
            ScaleOffset::Integer(0),
            scalar,
            0,
            3,
            ScaleOffsetFill::Undefined,
        )
        .unwrap_err(),
        Error::ScaleOffset("scaleoffset: unsupported datatype size 0".into())
    );
}

fn roundtrip_u32(vals: &[u32], order: u32) {
    let mut raw = Vec::new();
    for &v in vals {
        if order == ORDER_LE {
            raw.extend_from_slice(&v.to_le_bytes());
        } else {
            raw.extend_from_slice(&v.to_be_bytes());
        }
    }
    let f = support::int_filter(4, false, order, vals.len() as u32);
    let comp = support::compress(&raw, &f).unwrap();
    let dec = support::decompress(&comp, &f, None).unwrap();
    assert_eq!(dec, raw);
}
