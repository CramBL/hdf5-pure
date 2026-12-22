use crate::bytes::UnexpectedEof;
use crate::checksum;
use crate::codec::{Encode, Sealed};
use crate::message_flags::MessageFlags;
use crate::message_type::MessageType;
use crate::object_header::v2::continuation::OCHK_SIGNATURE;
use crate::object_header::v2::header_message::RecordPrefix;
use crate::object_header::v2::{
    CHECKSUM_LEN, MessageRecordLayout, ObjectHeaderContinuation, ObjectHeaderPrefix,
};
use crate::width::{FormatWidths, UintWidth};

use super::chunk::ChunkPadding;
use super::geometry::ObjectHeaderAllocationGeometry;
use super::records::CheckedRecords;

/// A version 2 object-header chunk prepared for bounded encoding.
///
/// Created by [`ObjectHeaderAllocation::chunk_encodings`]. Its [`Encode`] implementation writes
/// either chunk 0 (the `OHDR` prefix, retained message records, optional padding and continuation
/// record, and trailing Jenkins lookup3 checksum) or a continuation chunk (the `OCHK` signature,
/// optional padding and continuation record, and trailing checksum).
///
/// Chunk 0 is defined in "Version 2 Data Object Header Prefix" of the [format specification, version
/// 4.0][prefix-spec], and continuation blocks in "The Object Header Continuation Message" of the
/// [format specification, version 4.0][continuation-spec].
///
/// [`ObjectHeaderAllocation::chunk_encodings`]: super::ObjectHeaderAllocation::chunk_encodings
/// [prefix-spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
/// [continuation-spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation
#[derive(Clone, Copy, Debug)]
pub struct ObjectHeaderChunkEncoding<'a> {
    len: usize,
    kind: ChunkKind<'a>,
}

impl<'a> ObjectHeaderChunkEncoding<'a> {
    pub(super) fn allocation_root(
        geometry: &'a ObjectHeaderAllocationGeometry<'a>,
        width: UintWidth,
        len: usize,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    ) -> Self {
        Self::root_checked(
            geometry.prefix(),
            width,
            geometry.checked_records(),
            len,
            padding,
            next,
        )
    }

    pub(super) fn root_checked(
        prefix: ObjectHeaderPrefix,
        width: UintWidth,
        records: &'a CheckedRecords<'a>,
        len: usize,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Root {
                prefix,
                width,
                records: ChunkRecords::Checked(records),
                padding,
                next,
            },
        }
    }

    pub(in crate::object_header::v2) fn root_slice(
        prefix: ObjectHeaderPrefix,
        width: UintWidth,
        records: &'a [u8],
        len: usize,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Root {
                prefix,
                width,
                records: ChunkRecords::Slice(records),
                padding: ChunkPadding::Gap(0),
                next: None,
            },
        }
    }

    pub(super) fn continuation(
        layout: MessageRecordLayout,
        len: usize,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Continuation {
                layout,
                records: ChunkRecords::Empty,
                padding,
                next,
            },
        }
    }

    pub(super) fn continuation_checked(
        layout: MessageRecordLayout,
        records: &'a CheckedRecords<'a>,
        len: usize,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Continuation {
                layout,
                records: ChunkRecords::Checked(records),
                padding,
                next,
            },
        }
    }

    pub(super) fn continuation_with_nil_before_trailing(
        layout: MessageRecordLayout,
        leading: &'a CheckedRecords<'a>,
        nil_body_len: Option<u16>,
        trailing: &'a CheckedRecords<'a>,
        len: usize,
    ) -> Self {
        Self {
            len,
            kind: ChunkKind::Continuation {
                layout,
                records: ChunkRecords::SplitWithNil {
                    leading,
                    nil_body_len,
                    trailing,
                },
                padding: ChunkPadding::Gap(0),
                next: None,
            },
        }
    }

    pub(in crate::object_header::v2) fn write_into_exact(&self, chunk: &mut [u8]) {
        assert_eq!(
            chunk.len(),
            self.len,
            "a planned header chunk has its exact owned length"
        );
        let (body, stored) = chunk.split_at_mut(self.len - CHECKSUM_LEN);
        self.write_body(body);
        stored.copy_from_slice(&checksum::jenkins_lookup3(body).to_le_bytes());
    }

    fn write_body(&self, body: &mut [u8]) {
        let mut output = ChunkOutput { remaining: body };
        match self.kind {
            ChunkKind::Root {
                prefix,
                width,
                records,
                padding,
                next,
            } => {
                let prefix_len = prefix.prefix_len(width);
                let chunk_body_len = output.remaining.len() - prefix_len;
                prefix.write_prefix_into(output.take(prefix_len), width, chunk_body_len);
                write_records(&mut output, prefix.layout, records);
                write_padding_and_continuation(&mut output, prefix.layout, padding, next);
            }
            ChunkKind::Continuation {
                layout,
                records,
                padding,
                next,
            } => {
                output.write_bytes(&OCHK_SIGNATURE);
                write_records(&mut output, layout, records);
                write_padding_and_continuation(&mut output, layout, padding, next);
            }
        }
        assert!(
            output.remaining.is_empty(),
            "a planned header chunk has its exact owned length"
        );
    }
}

impl Encode for ObjectHeaderChunkEncoding<'_> {
    type Error = UnexpectedEof;

    /// Returns the exact encoded length of the chunk in bytes, including its checksum.
    fn encoded_len(&self) -> usize {
        self.len
    }

    /// Writes the complete chunk and its checksum at the start of `output`, returning the byte
    /// count.
    ///
    /// Preserves any bytes in `output` after the chunk.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let available = output.len();
        let chunk = output
            .get_mut(..self.len)
            .ok_or_else(|| UnexpectedEof::new(self.len, available))?;
        self.write_into_exact(chunk);
        Ok(self.len)
    }
}

impl Sealed for ObjectHeaderChunkEncoding<'_> {}

#[derive(Clone, Copy, Debug)]
pub(super) struct ContinuationTarget {
    pub(super) continuation: ObjectHeaderContinuation,
    pub(super) widths: FormatWidths,
}

#[derive(Clone, Copy, Debug)]
enum ChunkKind<'a> {
    Root {
        prefix: ObjectHeaderPrefix,
        width: UintWidth,
        records: ChunkRecords<'a>,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    },
    Continuation {
        layout: MessageRecordLayout,
        records: ChunkRecords<'a>,
        padding: ChunkPadding,
        next: Option<ContinuationTarget>,
    },
}

#[derive(Clone, Copy, Debug)]
enum ChunkRecords<'a> {
    Empty,
    Slice(&'a [u8]),
    Checked(&'a CheckedRecords<'a>),
    SplitWithNil {
        leading: &'a CheckedRecords<'a>,
        nil_body_len: Option<u16>,
        trailing: &'a CheckedRecords<'a>,
    },
}

struct ChunkOutput<'a> {
    remaining: &'a mut [u8],
}

impl ChunkOutput<'_> {
    fn take(&mut self, len: usize) -> &mut [u8] {
        let (field, rest) = core::mem::take(&mut self.remaining).split_at_mut(len);
        self.remaining = rest;
        field
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.take(bytes.len()).copy_from_slice(bytes);
    }
}

fn write_records(
    output: &mut ChunkOutput<'_>,
    layout: MessageRecordLayout,
    records: ChunkRecords<'_>,
) {
    match records {
        ChunkRecords::Empty => {}
        ChunkRecords::Slice(bytes) => output.write_bytes(bytes),
        ChunkRecords::Checked(records) => {
            for slice in records.slices() {
                output.write_bytes(slice);
            }
        }
        ChunkRecords::SplitWithNil {
            leading,
            nil_body_len,
            trailing,
        } => {
            for slice in leading.slices() {
                output.write_bytes(slice);
            }
            if let Some(body) = nil_body_len {
                write_padding(output, layout, ChunkPadding::Nil(body));
            }
            for slice in trailing.slices() {
                output.write_bytes(slice);
            }
        }
    }
}

fn write_padding_and_continuation(
    output: &mut ChunkOutput<'_>,
    layout: MessageRecordLayout,
    padding: ChunkPadding,
    next: Option<ContinuationTarget>,
) {
    let trailing_gap = next.is_some() && matches!(padding, ChunkPadding::Gap(_));
    if !trailing_gap {
        write_padding(output, layout, padding);
    }
    if let Some(target) = next {
        write_continuation(output, layout, target);
    }
    if trailing_gap {
        write_padding(output, layout, padding);
    }
}

// H5O__chunk_deserialize in H5Ocache.c, HDF5 2.2.0, rejects gaps after NIL
// records and coalesces adjacent NIL records on read-write opening within each chunk.
fn write_padding(output: &mut ChunkOutput<'_>, layout: MessageRecordLayout, padding: ChunkPadding) {
    let len = match padding {
        ChunkPadding::Gap(len) => len,
        ChunkPadding::Nil(body) => {
            RecordPrefix::from_fields(
                layout,
                const { RecordPrefix::type_byte(MessageType::NIL) },
                MessageFlags::NONE,
                0,
                body,
            )
            .write_into(output.take(layout.prefix_len()));
            body
        }
    };
    output.take(usize::from(len)).fill(0);
}

fn write_continuation(
    output: &mut ChunkOutput<'_>,
    layout: MessageRecordLayout,
    target: ContinuationTarget,
) {
    let body_len = ObjectHeaderContinuation::body_len(target.widths);
    RecordPrefix::from_fields(
        layout,
        const { RecordPrefix::type_byte(MessageType::OBJECT_HEADER_CONTINUATION) },
        MessageFlags::NONE,
        0,
        u16::from(target.widths.offsets.get()) + u16::from(target.widths.lengths.get()),
    )
    .write_into(output.take(layout.prefix_len()));
    target
        .continuation
        .encode_body_into(target.widths, output.take(body_len));
}
