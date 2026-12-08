use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::convert::Infallible;
use core::error::Error as CoreError;
use core::fmt;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, PhysicalAddress};
use rstest::rstest;

use super as zeros;
use super::{ZERO_BATCH_BYTES, ZeroEmitError};

#[rstest]
#[case::empty_at_zero(0, 0, 16, false)]
#[case::empty_inside(8, 0, 16, false)]
#[case::empty_at_end(16, 0, 16, false)]
#[case::empty_past_end(u64::MAX, 0, 16, false)]
#[case::in_bounds(4, 12, 16, false)]
#[case::exact_append(16, 8, 16, true)]
#[case::append_on_empty_image(0, 4, 0, true)]
fn appends_classifies_empty_in_bounds_and_exact_append_ranges(
    #[case] start: u64,
    #[case] length: u64,
    #[case] image_length: u64,
    #[case] expected: bool,
) {
    assert_eq!(
        zeros::appends(range(start, length), image_length),
        Ok(expected)
    );
}

#[rstest]
#[case::crosses_end(8, 9, 16)]
#[case::starts_after_end(17, 1, 16)]
#[case::past_empty_image(1, 1, 0)]
fn appends_rejects_nonempty_growth_outside_append(
    #[case] start: u64,
    #[case] length: u64,
    #[case] image_length: u64,
) {
    assert_eq!(
        zeros::appends(range(start, length), image_length),
        Err(FormatError::UnexpectedSourceEof {
            expected: start + length,
            available: image_length,
        })
    );
}

#[rstest]
#[case::empty(0, 0)]
#[case::single_byte(1, 1)]
#[case::several_batches(3 * ZERO_BATCH_BYTES as u64 + 7, 4)]
fn zero_generation_reuses_bounded_scratch(#[case] length: u64, #[case] calls: usize) {
    let mut chunks = Vec::new();
    zeros::emit(range(19, length), |offset, bytes| {
        assert!(bytes.iter().all(|&byte| byte == 0));
        chunks.push((offset, bytes.len(), bytes.as_ptr() as usize));
        Ok::<(), Infallible>(())
    })
    .unwrap();
    assert_eq!(chunks.len(), calls);
    assert_eq!(
        chunks.iter().map(|chunk| chunk.1 as u64).sum::<u64>(),
        length
    );
    assert!(chunks.iter().all(|chunk| chunk.1 <= ZERO_BATCH_BYTES));
    assert!(
        chunks
            .windows(2)
            .all(|pair| pair[0].2 == pair[1].2 && pair[1].0 == pair[0].0 + pair[0].1 as u64)
    );
    if length != 0 {
        assert_eq!(chunks[0].1 as u64, length.min(ZERO_BATCH_BYTES as u64));
    }
}

#[rstest]
#[case::wide_length(0, u64::from(u32::MAX) + 1)]
#[case::near_endpoint(u64::MAX - 3 * ZERO_BATCH_BYTES as u64, 3 * ZERO_BATCH_BYTES as u64)]
fn zero_generation_keeps_geometry_in_u64(#[case] start: u64, #[case] length: u64) {
    let mut calls = 0;
    let error = zeros::emit(range(start, length), |offset, bytes| {
        calls += 1;
        assert_eq!(offset, start);
        assert_eq!(bytes.len(), ZERO_BATCH_BYTES);
        Err(SyntheticWriteError("stop after bounded generation"))
    })
    .unwrap_err();
    assert_eq!(error, SyntheticWriteError("stop after bounded generation"));
    assert_eq!(calls, 1);
    let error = FileRange::new(PhysicalAddress::new(u64::MAX), 1).unwrap_err();
    assert!(
        matches!(
            error,
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        ),
        "{error:?}"
    );
}

#[test]
fn emit_with_scratch_rejects_empty_scratch_for_nonempty_range() {
    let mut calls = 0;
    let error = zeros::emit_with_scratch(range(10, 4), &mut [], |_offset, _bytes| {
        calls += 1;
        Ok::<(), SyntheticWriteError>(())
    })
    .unwrap_err();
    assert_eq!(error, ZeroEmitError::EmptyScratch);
    assert_eq!(
        error.to_string(),
        "zero emission requires a nonempty scratch buffer"
    );
    assert!(error.source().is_none());
    assert_eq!(calls, 0);
}

#[test]
fn emit_with_scratch_accepts_empty_range_without_touching_scratch() {
    let mut calls = 0;
    zeros::emit_with_scratch(range(u64::MAX, 0), &mut [], |_offset, _bytes| {
        calls += 1;
        Ok::<(), Infallible>(())
    })
    .unwrap();
    let mut dirty = [0xA5; 8];
    zeros::emit_with_scratch(range(12, 0), &mut dirty, |_offset, _bytes| {
        calls += 1;
        Ok::<(), Infallible>(())
    })
    .unwrap();
    assert_eq!(dirty, [0xA5; 8]);
    assert_eq!(calls, 0);
}

#[test]
fn emit_with_scratch_zeroes_only_active_prefix_of_dirty_scratch() {
    let mut scratch = [0xA5; 16];
    let scratch_ptr = scratch.as_ptr();
    let mut batches = Vec::new();
    zeros::emit_with_scratch(range(32, 5), &mut scratch, |offset, bytes| {
        assert_eq!(bytes, &[0; 5]);
        assert_eq!(bytes.as_ptr(), scratch_ptr);
        batches.push((offset, bytes.len()));
        Ok::<(), Infallible>(())
    })
    .unwrap();
    assert_eq!(batches, [(32, 5)]);
    assert_eq!(&scratch[..5], &[0; 5]);
    assert_eq!(&scratch[5..], &[0xA5; 11]);
}

#[rstest]
#[case::single_byte_scratch(1, 10, 4, &[(10, 1), (11, 1), (12, 1), (13, 1)])]
#[case::short_scratch_with_remainder(7, 19, 23, &[(19, 7), (26, 7), (33, 7), (40, 2)])]
#[case::exact_multiple(8, 100, 24, &[(100, 8), (108, 8), (116, 8)])]
#[case::scratch_larger_than_range(16, 5, 6, &[(5, 6)])]
fn emit_with_scratch_chunks_exact_and_partial_batches_using_caller_buffer(
    #[case] scratch_len: usize,
    #[case] start: u64,
    #[case] length: u64,
    #[case] expected: &[(u64, usize)],
) {
    let mut scratch = vec![0xFF; scratch_len];
    let scratch_ptr = scratch.as_ptr();
    let mut seen = Vec::new();
    zeros::emit_with_scratch(range(start, length), &mut scratch, |offset, bytes| {
        assert!(bytes.iter().all(|&byte| byte == 0));
        assert_eq!(bytes.as_ptr(), scratch_ptr);
        seen.push((offset, bytes.len()));
        Ok::<(), Infallible>(())
    })
    .unwrap();
    assert_eq!(seen, expected);
}

#[test]
fn emit_with_scratch_stops_and_preserves_callback_error() {
    let mut scratch = [0xCC; 4];
    let mut seen = Vec::new();
    let error = zeros::emit_with_scratch(range(10, 14), &mut scratch, |offset, bytes| {
        seen.push((offset, bytes.len()));
        if seen.len() == 2 {
            return Err(SyntheticWriteError("second batch failed"));
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        error,
        ZeroEmitError::Write(SyntheticWriteError("second batch failed"))
    );
    assert_eq!(error.to_string(), "second batch failed");
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        Some("second batch failed")
    );
    assert_eq!(seen, [(10, 4), (14, 4)]);
}

#[rstest]
#[case::wide_length(0, u64::from(u32::MAX) + 1)]
#[case::near_endpoint(u64::MAX - 192, 192)]
fn emit_with_scratch_keeps_u64_geometry_with_small_stack_scratch(
    #[case] start: u64,
    #[case] length: u64,
) {
    let mut scratch = [0x5A; 64];
    let mut calls = 0;
    let error = zeros::emit_with_scratch(range(start, length), &mut scratch, |offset, bytes| {
        calls += 1;
        assert_eq!(offset, start);
        assert_eq!(bytes, &[0; 64]);
        Err(SyntheticWriteError("stop after first stack batch"))
    })
    .unwrap_err();
    assert_eq!(
        error,
        ZeroEmitError::Write(SyntheticWriteError("stop after first stack batch"))
    );
    assert_eq!(calls, 1);
}

#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn emit_with_scratch_allocates_no_heap_memory() {
    let mut control_total = 0_u64;
    let ((), control) =
        test_util::allocation::measure("emit_with_scratch_allocating_control", || {
            zeros::emit(range(64, 8192), |_offset, bytes| {
                control_total += bytes.len() as u64;
                Ok::<(), Infallible>(())
            })
            .unwrap();
        });
    assert_eq!(control_total, 8192);
    assert!(control.blocks > 0, "{control}");
    assert!(control.bytes >= 8192, "{control}");

    let mut scratch = [0xEE; 1024];
    let mut total = 0_u64;
    let ((), measured) = test_util::allocation::measure("emit_with_scratch_stack_buffer", || {
        zeros::emit_with_scratch(range(64, 8192), &mut scratch, |_offset, bytes| {
            total += bytes.len() as u64;
            Ok::<(), Infallible>(())
        })
        .unwrap();
    });
    assert_eq!(total, 8192);
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(measured.peak_bytes, 0, "{measured}");
    assert_eq!(measured.live_bytes, 0, "{measured}");
}

fn range(start: u64, length: u64) -> FileRange {
    FileRange::new(PhysicalAddress::new(start), length).unwrap()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SyntheticWriteError(&'static str);

impl fmt::Display for SyntheticWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl CoreError for SyntheticWriteError {}
