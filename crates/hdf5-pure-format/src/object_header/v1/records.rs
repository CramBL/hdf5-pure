use alloc::vec::Vec;
use core::ops::Range;
use core::slice;

use crate::bytes::ByteCursor;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::v1::chunk::ObjectHeaderV1MessageRecord;

#[derive(Debug)]
pub(super) struct CheckedV1Records<'a> {
    storage: RecordsStorage<'a>,
    count: usize,
}

impl<'a> CheckedV1Records<'a> {
    pub(super) fn parse(messages: &'a [u8]) -> Result<Self, FormatError> {
        let mut cursor = ByteCursor::new(messages);
        let mut filtered: Option<(Vec<Range<usize>>, usize)> = None;
        let mut count = 0usize;
        while !cursor.remaining().is_empty() {
            let start = cursor.position();
            let record = ObjectHeaderV1MessageRecord::read(&mut cursor)?;
            let end = cursor.position();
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
            } else {
                count += 1;
                if let Some((ranges, len)) = &mut filtered {
                    if let Some(last) = ranges.last_mut().filter(|last| last.end == start) {
                        last.end = end;
                    } else {
                        ranges.push(start..end);
                    }
                    *len += end - start;
                }
            }
        }
        let storage = match filtered {
            None => RecordsStorage::Contiguous(messages),
            Some((ranges, len)) => RecordsStorage::Filtered {
                source: messages,
                ranges,
                len,
            },
        };
        Ok(Self { storage, count })
    }

    pub(super) fn len(&self) -> usize {
        match &self.storage {
            RecordsStorage::Contiguous(bytes) => bytes.len(),
            RecordsStorage::Filtered { len, .. } => *len,
        }
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn slices(&self) -> CheckedV1RecordSlices<'_, 'a> {
        match &self.storage {
            RecordsStorage::Contiguous(bytes) => {
                CheckedV1RecordSlices::Contiguous((!bytes.is_empty()).then_some(*bytes))
            }
            RecordsStorage::Filtered { source, ranges, .. } => CheckedV1RecordSlices::Filtered {
                source,
                ranges: ranges.iter(),
            },
        }
    }
}

pub(super) enum CheckedV1RecordSlices<'r, 'a> {
    Contiguous(Option<&'a [u8]>),
    Filtered {
        source: &'a [u8],
        ranges: slice::Iter<'r, Range<usize>>,
    },
}

impl<'a> Iterator for CheckedV1RecordSlices<'_, 'a> {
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
