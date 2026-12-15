//! H5Z-ZFP client-data header parsing for fixed-rate parameters.

use hdf5_pure_core::ZfpRate;

/// Parses a fixed-rate [`ZfpRate`] from H5Z-ZFP client data.
///
/// Reads the ZFP header bit stream without heap allocation. Returns `None` if `cd_values` is
/// truncated, the magic bytes differ, the header selects a non-rate mode, or the decoded rate is
/// outside the valid [`ZfpRate`] range.
pub fn parse_zfp_rate_parameters(cd_values: &[u32]) -> Option<ZfpRate> {
    zfp_rate_from_cd_values(cd_values).and_then(|rate| ZfpRate::try_from(rate).ok())
}

/// Reads the fixed-rate bit budget in bits per value from H5Z-ZFP client data.
///
/// Checks the magic bytes and accepts only short or long fixed-rate mode words, returning the
/// raw rate so the codec validates it against [`ZfpRate`] separately. Returns `None` if
/// required words are missing, the magic bytes differ, or the mode word is not fixed-rate.
pub(crate) fn zfp_rate_from_cd_values(cd_values: &[u32]) -> Option<f64> {
    if cd_values.len() < 4 {
        return None;
    }
    let words = &cd_values[1..];
    if read_bits_u32(words, 0, 8)? != u64::from(b'z')
        || read_bits_u32(words, 8, 8)? != u64::from(b'f')
        || read_bits_u32(words, 16, 8)? != u64::from(b'p')
    {
        return None;
    }
    let meta = read_bits_u32(words, 32, 52)?;
    let rank = ((meta >> 2) & 0x3) + 1;
    let mode_short = read_bits_u32(words, 84, 12)?;
    let maxbits = if mode_short < SHORT_RATE_LIMIT {
        mode_short + 1
    } else if mode_short == LONG_MODE_MARKER {
        let rest = read_bits_u32(words, 96, 52)?;
        let mode = mode_short | (rest << 12);
        let minbits_enc = (mode >> 12) & 0x7FFF;
        let maxbits_enc = (mode >> 27) & 0x7FFF;
        let maxprec_enc = (mode >> 42) & 0x7F;
        let minexp_enc = (mode >> 49) & 0x7FFF;
        if minbits_enc != maxbits_enc
            || maxprec_enc != ZFP_MAX_PREC_ENCODED
            || minexp_enc != ZFP_MIN_EXP_ENCODED
        {
            return None;
        }
        maxbits_enc + 1
    } else {
        return None;
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rank is in 1..=4, which fits u32"
    )]
    let block_values = 4u64.pow(rank as u32);
    Some(maxbits as f64 / block_values as f64)
}

/// Reads `n_bits` (at most 64) starting at `bit_pos` from an LSB-first `u32` bit stream.
///
/// Returns `None` if `bit_pos` plus `n_bits` extends past `words`.
fn read_bits_u32(words: &[u32], bit_pos: u32, n_bits: u32) -> Option<u64> {
    debug_assert!(n_bits <= 64);
    let mut out: u64 = 0;
    let mut remaining = n_bits;
    let mut pos = bit_pos;
    let mut written: u32 = 0;
    while remaining > 0 {
        let word_idx = (pos / 32) as usize;
        let word = *words.get(word_idx)?;
        let bit_off = pos % 32;
        let avail = 32 - bit_off;
        let take = remaining.min(avail);
        let mask = if take == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << take) - 1
        };
        let slice = (u64::from(word) >> bit_off) & mask;
        out |= slice << written;
        written += take;
        remaining -= take;
        pos += take;
    }
    Some(out)
}

// LLNL/zfp `zfp_stream_mode` (`src/zfp.c`, release 1.0.1): short mode codes
// 0..=2047 encode fixed-rate `maxbits - 1`. Codes 2048..=4094 encode
// fixed-precision and fixed-accuracy modes. Code 0xFFF introduces the 64-bit
// long mode word.
const SHORT_RATE_LIMIT: u64 = 2048;
const LONG_MODE_MARKER: u64 = 0xFFF;
const ZFP_MAX_PREC_ENCODED: u64 = 63;
const ZFP_MIN_EXP_ENCODED: u64 = 15421;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::ZfpRate;
    use rstest::rstest;

    use super::{LONG_MODE_MARKER, ZFP_MAX_PREC_ENCODED, ZFP_MIN_EXP_ENCODED};

    fn encode_cd_values(rank: u64, mode_bits: u64, is_long_mode: bool) -> Vec<u32> {
        let mut bits = Vec::new();
        let mut push_bits = |value: u64, count: u32| {
            for shift in 0..count {
                bits.push(((value >> shift) & 1) as u8);
            }
        };
        push_bits(u64::from(b'z'), 8);
        push_bits(u64::from(b'f'), 8);
        push_bits(u64::from(b'p'), 8);
        push_bits(5, 8);
        let meta = 2 | ((rank - 1) << 2);
        push_bits(meta, 52);
        if is_long_mode {
            push_bits(mode_bits, 64);
        } else {
            push_bits(mode_bits, 12);
        }
        let mut cd = vec![0x1010_5111];
        for chunk in bits.chunks(32) {
            let mut word = 0u32;
            for (index, &bit) in chunk.iter().enumerate() {
                word |= u32::from(bit) << index;
            }
            cd.push(word);
        }
        cd
    }

    fn long_mode_word(minbits: u64, maxbits: u64, maxprec_enc: u64, minexp_enc: u64) -> u64 {
        let mut mode = 0u64;
        mode = (mode << 15) | minexp_enc;
        mode = (mode << 7) | maxprec_enc;
        mode = (mode << 15) | (maxbits - 1);
        mode = (mode << 15) | (minbits - 1);
        (mode << 12) | LONG_MODE_MARKER
    }

    #[test]
    fn parses_short_rate_mode() {
        let cd = [0x1010_5111, 0x0570_667a, 0x0000_00f2, 0x03f0_0000];
        assert_eq!(
            super::parse_zfp_rate_parameters(&cd),
            Some(ZfpRate::try_from(16.0).unwrap())
        );
    }

    #[test]
    fn parses_long_rate_mode() {
        let mode = long_mode_word(4096, 4096, ZFP_MAX_PREC_ENCODED, ZFP_MIN_EXP_ENCODED);
        let cd = encode_cd_values(4, mode, true);
        assert_eq!(
            super::parse_zfp_rate_parameters(&cd),
            Some(ZfpRate::try_from(16.0).unwrap())
        );
    }

    #[rstest]
    #[case::short_precision(encode_cd_values(1, 2048 + 15, false))]
    #[case::short_accuracy(encode_cd_values(1, 2048 + 128 + 10, false))]
    #[case::long_reversible(encode_cd_values(
        1,
        long_mode_word(64, 64, ZFP_MAX_PREC_ENCODED, ZFP_MIN_EXP_ENCODED - 1),
        true
    ))]
    #[case::long_expert_mismatched_bounds(encode_cd_values(
        1,
        long_mode_word(32, 64, ZFP_MAX_PREC_ENCODED, ZFP_MIN_EXP_ENCODED),
        true
    ))]
    #[case::long_expert_precision(encode_cd_values(
        1,
        long_mode_word(64, 64, 15, ZFP_MIN_EXP_ENCODED),
        true
    ))]
    #[case::rate_above_maximum(encode_cd_values(1, 511, false))]
    #[case::truncated_words(vec![0x1010_5111, 0x0570_667a])]
    #[case::truncated_long_mode(encode_cd_values(1, LONG_MODE_MARKER, false))]
    #[case::wrong_magic(vec![0x1010_5111, 0x0570_667b, 0x0000_00f2, 0x03f0_0000])]
    fn returns_none_for_non_rate_or_invalid_cd_values(#[case] cd: Vec<u32>) {
        assert_eq!(super::parse_zfp_rate_parameters(&cd), None);
    }

    #[test]
    fn zfp_rate_from_cd_values_preserves_unclamped_rate_for_codec_validation() {
        let cd = encode_cd_values(1, 511, false);
        assert_eq!(super::zfp_rate_from_cd_values(&cd), Some(128.0));
        assert_eq!(super::parse_zfp_rate_parameters(&cd), None);
    }
}
