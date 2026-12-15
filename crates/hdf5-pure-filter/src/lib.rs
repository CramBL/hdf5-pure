//! Encodes and decodes HDF5 chunk filter pipelines.
//!
//! Shuffle, Fletcher32, LZF, Scale-Offset, and the optional `deflate` and `zfp` features work
//! with `no_std` and `alloc`. The optional `fast-deflate` feature enables Deflate through the
//! native zlib-ng backend and implies `std`. The crate exports its filters and its pipeline to
//! the workspace crates alone, through a hidden module that may change in any release.
//!
//! The project supports `hdf5-pure` as its API entry point.

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(not(any(test, feature = "std")), no_std)]
#![warn(unreachable_pub)]

extern crate alloc;

#[doc(hidden)]
pub mod __private;

mod error;
mod lzf;
mod pipeline;
mod scaleoffset;
#[cfg(all(
    test,
    any(feature = "deflate", feature = "fast-deflate"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod test_util;
mod zfp;
mod zfp_header;

/// Returns an initial allocation size bounded by the output cap and the input
/// size times the expansion factor.
///
/// A decoder may grow its output beyond this reservation. Passing `None` for
/// `cap` returns zero because the caller has no output size to reserve against.
/// Multiplication saturates if the input size and expansion factor exceed `usize`.
pub(crate) fn decode_reservation(
    cap: Option<usize>,
    in_size: usize,
    max_expansion: usize,
) -> usize {
    cap.map_or(0, |cap| cap.min(in_size.saturating_mul(max_expansion)))
}
