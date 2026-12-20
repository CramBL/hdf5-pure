use alloc::vec::Vec;
use core::ops::Range;
use core::slice;

use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::v2::MessageRecordLayout;

#[derive(Debug)]
pub(super) struct CheckedRecords<'a> {
    storage: RecordsStorage<'a>,
}

impl<'a> CheckedRecords<'a> {
    pub(super) fn parse(
        layout: MessageRecordLayout,
        messages: &'a [u8],
    ) -> Result<Self, FormatError> {
        let mut filtered: Option<(Vec<Range<usize>>, usize)> = None;
        let mut start = 0;
        while let Some(record) = layout.next_message(messages, start)? {
            let end = record.body_range().end;
            if record.msg_type() == MessageType::OBJECT_HEADER_CONTINUATION {
                return Err(FormatError::Internal(
                    "an object-header allocation requires flattened message records".into(),
                ));
            }
            if record.msg_type() == MessageType::NIL {
                if filtered.is_none() {
                    let mut initial = Vec::new();
                    if start > 0 {
                        initial.push(0..start);
                    }
                    filtered = Some((initial, start));
                }
            } else if let Some((ranges, len)) = &mut filtered {
                if let Some(last) = ranges.last_mut().filter(|last| last.end == start) {
                    last.end = end;
                } else {
                    ranges.push(start..end);
                }
                *len += end - start;
            }
            start = end;
        }
        let storage = match filtered {
            None => RecordsStorage::Contiguous(&messages[..start]),
            Some((ranges, len)) => RecordsStorage::Filtered {
                source: messages,
                ranges,
                len,
            },
        };
        Ok(Self { storage })
    }

    pub(super) fn len(&self) -> usize {
        match &self.storage {
            RecordsStorage::Contiguous(bytes) => bytes.len(),
            RecordsStorage::Filtered { len, .. } => *len,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn slices(&self) -> CheckedRecordSlices<'_, 'a> {
        match &self.storage {
            RecordsStorage::Contiguous(bytes) => {
                CheckedRecordSlices::Contiguous((!bytes.is_empty()).then_some(*bytes))
            }
            RecordsStorage::Filtered { source, ranges, .. } => CheckedRecordSlices::Filtered {
                source,
                ranges: ranges.iter(),
            },
        }
    }
}

pub(super) enum CheckedRecordSlices<'r, 'a> {
    Contiguous(Option<&'a [u8]>),
    Filtered {
        source: &'a [u8],
        ranges: slice::Iter<'r, Range<usize>>,
    },
}

impl<'a> Iterator for CheckedRecordSlices<'_, 'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Contiguous(bytes) => bytes.take(),
            Self::Filtered { source, ranges } => ranges.next().map(|range| &source[range.clone()]),
        }
    }
}

#[derive(Debug)]
enum RecordsStorage<'a> {
    Contiguous(&'a [u8]),
    Filtered {
        source: &'a [u8],
        ranges: Vec<Range<usize>>,
        len: usize,
    },
}
