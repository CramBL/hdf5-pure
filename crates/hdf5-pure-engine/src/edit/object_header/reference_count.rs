//! Checked count updates within an owned object-header record region.

use core::num::NonZeroU32;

use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecord;
use hdf5_pure_format::__private::ObjectReferenceCountIssue;
use hdf5_pure_format::__private::ObjectReferenceCountMessage;
use hdf5_pure_format::__private::write::HeaderMessage;

use super::{OhChunk, OhRegion};
use crate::error::FormatError;

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "called by unit tests in this crate")
)]
pub(in crate::edit) fn reference_count_in_chunks(
    chunks: &[OhChunk],
) -> Result<u32, HeaderCountError> {
    if chunks.is_empty() {
        return Err(FormatError::Internal("object header has no root chunk".into()).into());
    }
    let mut found = None;
    for chunk in chunks {
        let (bytes, mut position) = chunk.message_region();
        while let Some(record) = chunk.layout().next_message(bytes, position)? {
            position = record.range().end;
            if record.msg_type() != MessageType::OBJECT_REFERENCE_COUNT {
                continue;
            }
            let observed = parse_count_record(record);
            if found.replace(observed).is_some() {
                return Err(HeaderCountError::Ambiguous);
            }
        }
    }
    Ok(found
        .transpose()?
        .unwrap_or(ObjectReferenceCountMessage::IMPLICIT_ONE)
        .count())
}

impl OhRegion {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn reference_count(&self) -> Result<u32, HeaderCountError> {
        scan_reference_count(self).map(|(message, _)| message.count())
    }

    /// Checks local record framing and returns an exclusive count projection.
    ///
    /// Uses the implicit count of one when the region has no count message. A successful
    /// projection covers the complete record region and has at most one supported count message.
    ///
    /// # Errors
    ///
    /// Returns [`HeaderCountError::Ambiguous`] for repeated count messages,
    /// [`HeaderCountError::Unsupported`] for a shared or unsupported count body, or
    /// [`HeaderCountError::Framing`] for invalid record framing.
    pub(in crate::edit) fn reference_count_mut(
        &mut self,
    ) -> Result<HeaderCount<'_>, HeaderCountError> {
        let (message, place) = scan_reference_count(self)?;
        Ok(HeaderCount {
            region: self,
            message,
            place,
        })
    }
}

/// An exclusive count projection with checked local record geometry.
///
/// Retains the parsed or implicit count and its location within the borrowed [`OhRegion`].
/// Physical source associations and authority to change a published count are separate.
pub(in crate::edit) struct HeaderCount<'region> {
    region: &'region mut OhRegion,
    message: ObjectReferenceCountMessage,
    place: CountPlace,
}

impl HeaderCount<'_> {
    /// Updates the owned count body or inserts a missing count message before the trailing gap.
    ///
    /// Leaves the region unchanged when `count` equals the parsed or implicit value. Updating an
    /// existing record preserves its flags, creation index, and trailing body bytes. Insertion
    /// uses the region's record layout and may allocate.
    ///
    /// # Errors
    ///
    /// Returns [`HeaderCountError::Framing`] with [`FormatError::Internal`] if the checked count
    /// location lies outside the borrowed region, or with [`FormatError::AllocationFailed`]
    /// if allocating an encoded count record fails.
    pub(in crate::edit) fn set(self, count: u32) -> Result<(), HeaderCountError> {
        let Self {
            region,
            message,
            place,
        } = self;
        if count == message.count() {
            return Ok(());
        }
        let replacement = ObjectReferenceCountMessage::new(count);
        match place {
            CountPlace::Missing(position) => {
                if region.get(..position).is_none() {
                    return Err(FormatError::Internal(
                        "an owned count insertion lies outside its record region".into(),
                    )
                    .into());
                }
                let record =
                    HeaderMessage::new(region.layout(), MessageFlags::NONE, 0, replacement)?
                        .to_bytes()?;
                region.bytes.splice(position..position, record);
            }
            CountPlace::Record {
                body_start, end, ..
            } => {
                let destination = region.bytes.get_mut(body_start..end).ok_or_else(|| {
                    FormatError::Internal(
                        "an owned count field lies outside its record body".into(),
                    )
                })?;
                replacement.encode_into(destination).map_err(|_error| {
                    FormatError::Internal(
                        "an owned count field lies outside its record body".into(),
                    )
                })?;
            }
        }
        Ok(())
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn set_omitting_one(
        self,
        count: NonZeroU32,
    ) -> Result<(), HeaderCountError> {
        if count.get() == ObjectReferenceCountMessage::IMPLICIT_ONE.count() {
            self.remove()
        } else {
            self.set(count.get())
        }
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "called by unit tests in this crate")
    )]
    pub(in crate::edit) fn remove(self) -> Result<(), HeaderCountError> {
        let Self { region, place, .. } = self;
        if let CountPlace::Record {
            record_start, end, ..
        } = place
        {
            if region.get(record_start..end).is_none() {
                return Err(FormatError::Internal(
                    "an owned count record lies outside its record region".into(),
                )
                .into());
            }
            region.bytes.drain(record_start..end);
        }
        Ok(())
    }

    /// Returns the parsed local count, or one when the region has no count message.
    pub(in crate::edit) fn count(&self) -> u32 {
        self.message.count()
    }
}

/// A count-message ambiguity, unsupported encoding, or local framing failure.
#[derive(Debug, Eq, PartialEq)]
pub(in crate::edit) enum HeaderCountError {
    /// Multiple count messages in the record region.
    Ambiguous,
    /// Invalid record framing, an inconsistent count location, or a count record encoding error.
    Framing(FormatError),
    /// A count record that cannot be decoded as a supported inline message.
    Unsupported(ObjectReferenceCountIssue),
}

impl From<FormatError> for HeaderCountError {
    fn from(error: FormatError) -> Self {
        Self::Framing(error)
    }
}

enum CountPlace {
    Missing(usize),
    Record {
        record_start: usize,
        body_start: usize,
        end: usize,
    },
}

fn parse_count_record(
    record: MessageRecord<'_>,
) -> Result<ObjectReferenceCountMessage, HeaderCountError> {
    if record.flags().is_shared() {
        Err(HeaderCountError::Unsupported(
            ObjectReferenceCountIssue::Shared,
        ))
    } else {
        ObjectReferenceCountMessage::parse_prefix(record.body())
            .map(|(message, _)| message)
            .map_err(HeaderCountError::Unsupported)
    }
}

fn scan_reference_count(
    region: &OhRegion,
) -> Result<(ObjectReferenceCountMessage, CountPlace), HeaderCountError> {
    let mut found = None;
    let mut position = 0;
    while let Some(record) = region.layout().next_message(region, position)? {
        position = record.range().end;
        if record.msg_type() != MessageType::OBJECT_REFERENCE_COUNT {
            continue;
        }
        let record_range = record.range();
        let body_range = record.body_range();
        debug_assert_eq!(record_range.end, body_range.end);
        let observed = parse_count_record(record).map(|message| {
            (
                message,
                CountPlace::Record {
                    record_start: record_range.start,
                    body_start: body_range.start,
                    end: record_range.end,
                },
            )
        });
        if found.replace(observed).is_some() {
            return Err(HeaderCountError::Ambiguous);
        }
    }
    Ok(found.transpose()?.unwrap_or((
        ObjectReferenceCountMessage::IMPLICIT_ONE,
        CountPlace::Missing(position),
    )))
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
