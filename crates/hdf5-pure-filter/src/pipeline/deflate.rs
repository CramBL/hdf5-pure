//! Deflate (zlib) compression and decompression over selectable backends.
//!
//! The `deflate` feature enables the pure-Rust `miniz_oxide` backend without `std`. The
//! `fast-deflate` feature enables the `flate2` zlib-ng backend and takes precedence when both
//! features are active.

#![cfg(any(feature = "deflate", feature = "fast-deflate"))]

#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroUsize;
#[cfg(feature = "fast-deflate")]
use std::io::Write as _;

#[cfg(feature = "fast-deflate")]
use flate2::write::ZlibEncoder as Flate2ZlibEncoder;
#[cfg(feature = "fast-deflate")]
use flate2::{Compression, Decompress, FlushDecompress, Status};
use hdf5_pure_core::{DeflateLevel, FormatError};
#[cfg(all(feature = "deflate", feature = "fast-deflate"))]
use miniz_oxide as _;
#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
use miniz_oxide::deflate::core::{self as deflate_core, CompressorOxide, TDEFLFlush, TDEFLStatus};
#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
use miniz_oxide::inflate::stream::{self as inflate_stream, InflateState};
#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};

use crate::error::Error;
use crate::pipeline::buffer::OutputWindow;

/// Decodes a complete zlib stream into reusable output storage.
///
/// The caller resets `decoder` before each stream. When `max_output` is `Some`, the writable
/// output includes at most one byte beyond the limit for over-limit detection, independently of
/// retained capacity. The caller uses the returned length as the live prefix.
///
/// # Errors
///
/// Returns [`Error::DeflateSizeExceeded`] if the decoded bytes exceed `max_output`.
/// Returns [`Error::FilterError`] if the stream is malformed or incomplete.
/// Returns [`Error::Pipeline`] if the decoder's output count exceeds the platform index width or
/// writable range.
pub(super) fn decompress_into(
    decoder: &mut ZlibDecoder,
    data: &[u8],
    max_output: Option<usize>,
    out: &mut OutputWindow,
) -> Result<usize, Error> {
    match DeflateMode::parse(max_output, data.len()) {
        DeflateMode::Complete(window) => window.decompress(decoder, data, out),
        DeflateMode::Streaming { reservation, limit } => {
            decompress_streaming(decoder, data, limit, reservation, out)
        }
    }
}

/// Encodes `data` as a zlib stream at `level`, reusing the encoder in `slot`.
///
/// Initializes `slot` on first use and discards it if encoding fails so the next call starts from
/// a clean encoder state.
///
/// # Errors
///
/// Returns [`Error::FilterError`] if the backend rejects the stream or fails to finish.
pub(super) fn compress(
    slot: &mut Option<ZlibEncoder>,
    data: &[u8],
    level: DeflateLevel,
) -> Result<Vec<u8>, Error> {
    let encoder = slot.get_or_insert_with(|| ZlibEncoder::new(level));
    let finished = encoder.compress(data, level);
    if finished.is_err() {
        *slot = None;
    }
    finished
}

/// A decode strategy selected from the output limit and input-derived reservation.
pub(super) enum DeflateMode {
    /// Decodes in one call with a detection byte beyond the decoded limit.
    Complete(CompleteOutputWindow),
    /// Grows output from the initial reservation as decoding progresses.
    Streaming {
        reservation: usize,
        limit: Option<usize>,
    },
}

impl DeflateMode {
    /// Selects a decode mode from the reservation and backend call limits.
    ///
    /// A complete call requires a bounded decoded limit covered by the initial reservation, plus
    /// one detection byte. The input and complete window must fit one C backend call.
    // `Inflate::decompress_inner` caps C backend slices at `c_uint::MAX`
    // (`src/ffi/c.rs`, flate2 1.1.11). Cargo feature unification can select that backend.
    pub(super) fn parse(max_output: Option<usize>, input_len: usize) -> Self {
        let reservation = crate::decode_reservation(max_output, input_len, MAX_DEFLATE_EXPANSION);
        if let Some(limit) = max_output
            && reservation == limit
            && let Some(length) = limit.checked_add(1).and_then(NonZeroUsize::new)
        {
            #[cfg(target_pointer_width = "64")]
            if core::ffi::c_uint::try_from(length.get()).is_err()
                || core::ffi::c_uint::try_from(input_len).is_err()
            {
                return Self::Streaming {
                    reservation,
                    limit: max_output,
                };
            }
            return Self::Complete(CompleteOutputWindow(length));
        }
        Self::Streaming {
            reservation,
            limit: max_output,
        }
    }
}

/// A nonzero output-window length for one complete Deflate call.
///
/// Includes one byte beyond a decoded limit covered by the input-derived reservation.
/// [`DeflateMode::parse`] checks the input length and backend call bounds before construction.
// `inflate` writes directly into the caller's output on the first `MZFlush::Finish` call
// (`src/inflate/stream.rs`, `miniz_oxide` 0.9.1).
pub(super) struct CompleteOutputWindow(pub(super) NonZeroUsize);

impl CompleteOutputWindow {
    /// Decodes one complete stream with [`DecompressFlush::Finish`].
    ///
    /// The caller supplies a freshly reset `decoder`. Output beyond the decoded limit is reported
    /// before a codec error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeflateSizeExceeded`] if the decoded length exceeds the limit.
    /// Returns [`Error::FilterError`] if the stream is malformed or incomplete.
    /// Returns [`Error::Pipeline`] if the output count exceeds the platform index width.
    fn decompress(
        self,
        decoder: &mut ZlibDecoder,
        data: &[u8],
        out: &mut OutputWindow,
    ) -> Result<usize, Error> {
        let length = self.0.get();
        let limit = length - 1;
        out.resize_exact(length);
        let status = decoder.decompress(data, out.as_mut_slice(), DecompressFlush::Finish);
        let produced = match usize::try_from(decoder.total_out()) {
            Ok(produced) => produced,
            Err(_error) => {
                status.ok();
                return Err(Error::Pipeline(FormatError::Internal(
                    "deflate output count exceeds the platform index width".into(),
                )));
            }
        };
        if produced > limit {
            status.ok();
            return Err(Error::DeflateSizeExceeded {
                limit,
                required: length,
            });
        }
        let status = status?;
        if status != DecompressStatus::StreamEnd {
            return Err(filter_error("stream ended before the chunk was complete"));
        }
        Ok(produced)
    }
}

/// Decodes with incremental writable-window growth.
///
/// The caller resets `decoder` and supplies the input-derived `reservation`.
///
/// # Errors
///
/// Returns the errors described by [`decompress_into`].
fn decompress_streaming(
    decoder: &mut ZlibDecoder,
    data: &[u8],
    max_output: Option<usize>,
    reservation: usize,
    out: &mut OutputWindow,
) -> Result<usize, Error> {
    let bomb = || Error::DeflateSizeExceeded {
        limit: max_output.unwrap_or(usize::MAX),
        required: max_output.unwrap_or(usize::MAX).saturating_add(1),
    };
    let truncated = || filter_error("stream ended before the chunk was complete");

    let ceiling = max_output.map(|limit| limit.saturating_add(1));

    out.resize(reservation);
    let mut produced = 0;

    loop {
        let consumed = usize::try_from(decoder.total_in()).unwrap_or(usize::MAX);
        let input = data.get(consumed..).unwrap_or(&[]);
        let before_in = decoder.total_in();
        let before_out = produced;
        let output = out.as_mut_slice().get_mut(produced..).ok_or_else(|| {
            Error::Pipeline(FormatError::Internal(
                "deflate output count exceeds its writable range".into(),
            ))
        })?;
        let status = decoder.decompress(input, output, DecompressFlush::None)?;
        produced = usize::try_from(decoder.total_out()).map_err(|_error| {
            Error::Pipeline(FormatError::Internal(
                "deflate output count exceeds the platform index width".into(),
            ))
        })?;

        if status == DecompressStatus::StreamEnd {
            break;
        }

        if produced == out.len() {
            if ceiling.is_some_and(|cap| produced >= cap) {
                return Err(bomb());
            }
            let want = out.len().max(DEFLATE_GROWTH_FLOOR);
            let growth = match ceiling {
                Some(cap) => want.min(cap - out.len()),
                None => want,
            };
            out.resize(out.len().saturating_add(growth));
        } else if decoder.total_in() == before_in && produced == before_out {
            return Err(truncated());
        }
    }

    if max_output.is_some_and(|limit| produced > limit) {
        return Err(bomb());
    }
    Ok(produced)
}

/// Reusable zlib encoder backed by `flate2` (`zlib-ng`).
#[cfg(feature = "fast-deflate")]
pub(super) struct ZlibEncoder {
    level: DeflateLevel,
    inner: Flate2ZlibEncoder<Vec<u8>>,
}

#[cfg(feature = "fast-deflate")]
impl ZlibEncoder {
    fn new(level: DeflateLevel) -> Self {
        Self {
            level,
            inner: Flate2ZlibEncoder::new(Vec::new(), Compression::new(u32::from(level.get()))),
        }
    }

    fn compress(&mut self, data: &[u8], level: DeflateLevel) -> Result<Vec<u8>, Error> {
        if self.level != level {
            *self = Self::new(level);
        }
        self.inner
            .write_all(data)
            .and_then(|()| self.inner.reset(Vec::new()))
            .map_err(|error| Error::FilterError(format!("deflate: {error}")))
    }
}

/// Reusable zlib encoder backed by `miniz_oxide`.
#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
pub(super) struct ZlibEncoder {
    level: DeflateLevel,
    dirty: bool,
    inner: Box<CompressorOxide>,
}

#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
impl ZlibEncoder {
    fn new(level: DeflateLevel) -> Self {
        let mut inner = Box::<CompressorOxide>::default();
        inner.set_format_and_level(DataFormat::Zlib, level.get());
        Self {
            level,
            dirty: false,
            inner,
        }
    }

    fn compress(&mut self, data: &[u8], level: DeflateLevel) -> Result<Vec<u8>, Error> {
        if self.dirty {
            self.inner.reset();
        }
        if self.level != level {
            self.inner
                .set_format_and_level(DataFormat::Zlib, level.get());
            self.level = level;
        }
        self.dirty = true;

        let mut output = Vec::new();
        let mut remaining = data;
        loop {
            let (status, consumed) = deflate_core::compress_to_output(
                &mut self.inner,
                remaining,
                TDEFLFlush::Finish,
                |chunk| {
                    output.extend_from_slice(chunk);
                    true
                },
            );
            remaining = remaining.get(consumed..).unwrap_or(&[]);
            match status {
                TDEFLStatus::Done => break,
                TDEFLStatus::Okay if consumed > 0 => {}
                TDEFLStatus::BadParam | TDEFLStatus::PutBufFailed | TDEFLStatus::Okay => {
                    return Err(filter_error("deflate compression error"));
                }
            }
        }
        if !remaining.is_empty() {
            return Err(filter_error("deflate compression error"));
        }
        Ok(output)
    }
}

/// Reusable zlib decoder backed by `flate2` (`zlib-ng`).
#[cfg(feature = "fast-deflate")]
pub(super) struct ZlibDecoder {
    inner: Decompress,
}

#[cfg(feature = "fast-deflate")]
impl ZlibDecoder {
    pub(super) fn new() -> Self {
        Self {
            inner: Decompress::new(true),
        }
    }

    pub(super) fn reset(&mut self) {
        self.inner.reset(true);
    }

    /// Decompresses bytes from `input` into `output` under `flush`.
    ///
    /// Updates the running `total_in` and `total_out` byte counts until [`Self::reset`] clears
    /// them. Reports buffer-full codec status as [`DecompressStatus::Ok`] so callers can grow
    /// `output` and continue.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FilterError`] if the stream is malformed, requires a preset dictionary,
    /// or fails to decode.
    pub(super) fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: DecompressFlush,
    ) -> Result<DecompressStatus, Error> {
        let flush = match flush {
            DecompressFlush::Finish => FlushDecompress::Finish,
            DecompressFlush::None => FlushDecompress::None,
        };
        match self
            .inner
            .decompress(input, output, flush)
            .map_err(|error| Error::FilterError(format!("deflate: {error}")))?
        {
            Status::StreamEnd => Ok(DecompressStatus::StreamEnd),
            Status::Ok | Status::BufError => Ok(DecompressStatus::Ok),
        }
    }

    pub(super) fn total_in(&self) -> u64 {
        self.inner.total_in()
    }

    pub(super) fn total_out(&self) -> u64 {
        self.inner.total_out()
    }
}

/// Reusable zlib decoder backed by `miniz_oxide`.
#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
pub(super) struct ZlibDecoder {
    inner: Box<InflateState>,
    total_in: u64,
    total_out: u64,
}

#[cfg(all(feature = "deflate", not(feature = "fast-deflate")))]
impl ZlibDecoder {
    pub(super) fn new() -> Self {
        Self {
            inner: InflateState::new_boxed(DataFormat::Zlib),
            total_in: 0,
            total_out: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.inner.reset(DataFormat::Zlib);
        self.total_in = 0;
        self.total_out = 0;
    }

    /// Decompresses bytes from `input` into `output` under `flush`.
    ///
    /// Updates the running `total_in` and `total_out` byte counts until [`Self::reset`] clears
    /// them. Reports buffer-full codec status as [`DecompressStatus::Ok`] so callers can grow
    /// `output` and continue.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FilterError`] if the stream is malformed, requires a preset dictionary,
    /// or fails to decode.
    pub(super) fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: DecompressFlush,
    ) -> Result<DecompressStatus, Error> {
        let flush = match flush {
            DecompressFlush::Finish => MZFlush::Finish,
            DecompressFlush::None => MZFlush::None,
        };
        let result = inflate_stream::inflate(&mut self.inner, input, output, flush);
        self.total_in = self
            .total_in
            .saturating_add(u64::try_from(result.bytes_consumed).unwrap_or(u64::MAX));
        self.total_out = self
            .total_out
            .saturating_add(u64::try_from(result.bytes_written).unwrap_or(u64::MAX));

        match result.status {
            Ok(MZStatus::Ok) | Err(MZError::Buf) => Ok(DecompressStatus::Ok),
            Ok(MZStatus::StreamEnd) => Ok(DecompressStatus::StreamEnd),
            Ok(MZStatus::NeedDict) => Err(filter_error(
                "deflate decompression error: requires a dictionary",
            )),
            Err(_) => Err(filter_error("deflate decompression error")),
        }
    }

    pub(super) fn total_in(&self) -> u64 {
        self.total_in
    }

    pub(super) fn total_out(&self) -> u64 {
        self.total_out
    }
}

/// Flush mode passed to [`ZlibDecoder::decompress`].
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum DecompressFlush {
    /// Requests completion of the stream in one call.
    Finish,
    /// Allows incremental decoding across multiple calls.
    None,
}

/// Outcome of a single [`ZlibDecoder::decompress`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DecompressStatus {
    /// Decoding needs another call with more input or output space.
    Ok,
    /// The zlib stream is complete and its Adler-32 checksum is valid.
    StreamEnd,
}

fn filter_error(reason: &str) -> Error {
    Error::FilterError(format!("deflate: {reason}"))
}

/// Maximum theoretical expansion ratio of a conforming deflate stream (1032:1).
pub(super) const MAX_DEFLATE_EXPANSION: usize = 1032;

/// Minimum growth step in bytes when expanding a streaming decode buffer.
const DEFLATE_GROWTH_FLOOR: usize = 4096;
