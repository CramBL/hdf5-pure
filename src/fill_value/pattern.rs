//! Fill patterns and owned chunk padding derived from Fill Value messages.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::FillTime;
use hdf5_pure_format::__private::{DecodePrefix, FillValueMessage, FillValueView};

use crate::error::FormatError;
use crate::message_type::MessageType;

/// A dataset's fill bytes, with zero and unknown patterns represented separately.
///
/// Readers and writers use the pattern to initialize unwritten storage. Writers also use the
/// configured pattern to construct scale-offset filter parameters.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FillPattern<'a>(FillKind<'a>);

impl<'a> FillPattern<'a> {
    /// The implicit zero fill pattern.
    ///
    /// Used for datasets with no user-defined fill value, an all-zero fill
    /// value, or a fill-write policy of [`FillTime::Never`].
    pub(crate) const ZERO: Self = Self(FillKind::Zero);

    /// The pattern for a dataset whose Fill Value message could not be parsed.
    ///
    /// [`Self::element`], [`Self::buffer`], and [`Self::apply`] return
    /// [`FormatError::UnreadableFillValue`]. When a dataset's storage is fully
    /// allocated, the pattern is not consulted, so the dataset remains readable
    /// even when its Fill Value message uses an unsupported version.
    ///
    /// [`crate::Dataset::fill_value`] returns the parse error to a caller
    /// inspecting the fill value directly.
    pub(crate) const UNKNOWN: Self = Self(FillKind::Unknown);

    /// Creates an initialization pattern according to the fill-write policy.
    ///
    /// Returns [`Self::ZERO`] for [`FillTime::Never`], or if `bytes` is absent,
    /// all zero, or differs in length from `elem_size`.
    pub(crate) fn new(
        fill_time: FillTime,
        bytes: Option<&'a [u8]>,
        elem_size: NonZeroUsize,
    ) -> Self {
        match effective_fill_bytes(fill_time, bytes).filter(|bytes| bytes.len() == elem_size.get())
        {
            Some(element) => Self(FillKind::Value(element)),
            None => Self::ZERO,
        }
    }

    /// Creates the configured fill pattern independently of the fill-write policy.
    ///
    /// Returns [`Self::ZERO`] if `bytes` is absent, all zero, or differs in length from
    /// `elem_size`.
    pub(crate) fn from_value(bytes: Option<&'a [u8]>, elem_size: NonZeroUsize) -> Self {
        Self::new(FillTime::IfSet, bytes, elem_size)
    }

    /// Creates a fill pattern from a Fill Value message.
    pub(crate) fn from_message(msg: &'a FillValueMessage, elem_size: NonZeroUsize) -> Self {
        Self::new(msg.fill_time(), msg.value(), elem_size)
    }

    /// Creates a fill pattern from the result of reading an optional Fill Value message.
    ///
    /// Returns [`Self::ZERO`] when no message is present and [`Self::UNKNOWN`]
    /// when reading or parsing the message failed.
    pub(crate) fn from_message_result<E>(
        msg: &'a Result<Option<FillValueMessage>, E>,
        elem_size: NonZeroUsize,
    ) -> Self {
        match msg {
            Ok(Some(message)) => Self::from_message(message, elem_size),
            Ok(None) => Self::ZERO,
            Err(_) => Self::UNKNOWN,
        }
    }

    /// Applies a fill-write policy to this pattern.
    ///
    /// Returns [`Self::ZERO`] for [`FillTime::Never`], and `self` otherwise.
    pub(crate) fn for_fill_time(self, fill_time: FillTime) -> Self {
        if fill_time.is_never() {
            Self::ZERO
        } else {
            self
        }
    }

    /// Returns one element's fill bytes, or `None` for [`Self::ZERO`].
    ///
    /// Callers that record the fill value, such as scale-offset filter
    /// parameter builders, use this method to read the element bytes directly.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnreadableFillValue`] if `self` is [`Self::UNKNOWN`],
    /// since recording an unreadable fill value as zero would cause a decoder to
    /// treat real zeros as fill values.
    pub(crate) fn element(self) -> Result<Option<&'a [u8]>, FormatError> {
        match self.0 {
            FillKind::Zero => Ok(None),
            FillKind::Value(element) => Ok(Some(element)),
            FillKind::Unknown => Err(FormatError::UnreadableFillValue),
        }
    }

    /// Allocates a `len`-byte buffer filled with this pattern.
    ///
    /// When `len` is not a multiple of the element size, the trailing bytes
    /// are filled with the pattern's prefix.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnreadableFillValue`] if `self` is [`Self::UNKNOWN`],
    /// or [`FormatError::AllocationFailed`] if reserving `len` bytes fails.
    pub(crate) fn buffer(self, len: usize) -> Result<Vec<u8>, FormatError> {
        if matches!(self.0, FillKind::Unknown) {
            return Err(FormatError::UnreadableFillValue);
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|source| FormatError::AllocationFailed {
                values: len,
                source,
            })?;
        buf.resize(len, 0);
        self.apply(&mut buf)?;
        Ok(buf)
    }

    /// Tiles the pattern across `buf`, which must begin on an element boundary.
    ///
    /// Leaves `buf` unchanged for [`Self::ZERO`], assuming the caller already
    /// zero-initialized it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnreadableFillValue`] if `self` is [`Self::UNKNOWN`].
    /// Callers apply the pattern only when unwritten storage must be
    /// initialized, so a dataset with an unreadable Fill Value message remains
    /// writable when no fill bytes are needed.
    pub(crate) fn apply(self, buf: &mut [u8]) -> Result<(), FormatError> {
        let element = match self.0 {
            FillKind::Zero => return Ok(()),
            FillKind::Value(element) => element,
            FillKind::Unknown => return Err(FormatError::UnreadableFillValue),
        };
        // `chunks_mut` bounds each slot to what remains, so a trailing partial
        // element takes the pattern's prefix without a guard.
        for slot in buf.chunks_mut(element.len()) {
            slot.copy_from_slice(&element[..slot.len()]);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum FillKind<'a> {
    Unknown,
    Value(&'a [u8]),
    #[default]
    Zero,
}

/// Owned fill bytes for unwritten slots of an allocated chunk, recovered from a
/// dataset's Fill Value message.
///
/// Stores the fill bytes by value so a caller can later borrow a [`FillPattern`]
/// through [`PaddingFill::pattern`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PaddingFill {
    /// The Fill Value message could not be read or parsed, so the required
    /// padding bytes are unknown.
    Unknown,
    /// One element's non-zero fill bytes, to be tiled across unwritten slots.
    Value(Vec<u8>),
    /// Zero padding: no fill value is defined, the defined value is all zero,
    /// or the fill-write policy is [`FillTime::Never`] (`H5D_FILL_TIME_NEVER`).
    Zero,
}

impl PaddingFill {
    /// Parses a Fill Value message body into a [`PaddingFill`].
    ///
    /// `msg_type` distinguishes [`MessageType::FILL_VALUE`] from
    /// [`MessageType::FILL_VALUE_OLD`]. Returns [`Self::Unknown`] if decoding
    /// fails.
    pub(crate) fn from_message(msg_type: MessageType, body: &[u8]) -> Self {
        match FillValueView::decode_prefix(body, msg_type) {
            Ok(parsed) => Self::from_view(parsed.value()),
            Err(_) => Self::Unknown,
        }
    }

    /// Parses an optional Fill Value message body into a [`PaddingFill`].
    ///
    /// Returns [`Self::Zero`] when `message` is `None`, and delegates to
    /// [`Self::from_message`] otherwise.
    pub(crate) fn from_optional_message(message: Option<(MessageType, &[u8])>) -> Self {
        match message {
            Some((msg_type, body)) => Self::from_message(msg_type, body),
            None => Self::Zero,
        }
    }

    /// Builds a [`PaddingFill`] from a parsed [`FillValueView`].
    ///
    /// Returns [`Self::Zero`] for [`FillTime::Never`], an absent fill value, or
    /// an all-zero fill value.
    pub(crate) fn from_view(view: &FillValueView<'_>) -> Self {
        match effective_fill_bytes(view.fill_time(), view.value()) {
            Some(bytes) => Self::Value(bytes.to_vec()),
            None => Self::Zero,
        }
    }

    /// Returns the [`FillPattern`] for a datatype of `elem_size` bytes per element.
    pub(crate) fn pattern(&self, elem_size: NonZeroUsize) -> FillPattern<'_> {
        match self {
            Self::Zero => FillPattern::ZERO,
            Self::Value(bytes) => FillPattern::from_value(Some(bytes), elem_size),
            Self::Unknown => FillPattern::UNKNOWN,
        }
    }
}

fn effective_fill_bytes(fill_time: FillTime, bytes: Option<&[u8]>) -> Option<&[u8]> {
    if fill_time.is_never() {
        return None;
    }
    bytes.filter(|bytes| bytes.iter().any(|&byte| byte != 0))
}
