use std::cell::RefCell;
use std::ops::Range;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, FormatWidths, MessageFilter, MessageRecordEntry, ObjectHeader,
    ObjectHeaderVersion, ObjectReferenceCount,
};
use hdf5_pure_format::{FormatError, MessageType};
use hdf5_pure_metadata::__private::ObjectReferenceCountObserver;
use rstest::rstest;
use test_util::checksum;
use test_util::image::Image;
use test_util::object_header::{Message, MessageType as FixtureType, v1, v2};
use test_util::widths::Widths;

#[rstest]
#[case::version_1(Fixture::Version1)]
#[case::version_2(Fixture::Version2)]
#[case::version_2_with_a_gap(Fixture::Version2WithGap)]
fn a_buffer_and_a_streaming_source_read_the_same_header(#[case] fixture: Fixture) {
    let image = fixture.image();

    let buffered = Traversal::read(image.as_slice()).unwrap();
    let streamed = Traversal::read(&CopyingSource(image.clone())).unwrap();

    assert_eq!(streamed, buffered);
    assert_eq!(
        messages(
            &hdf5_pure_metadata::__private::object_header::parse(
                &image,
                AccessMode::ReadOnly,
                0,
                widths()
            )
            .unwrap()
        ),
        buffered.messages,
    );
    assert_eq!(buffered.messages, fixture.messages());
    assert_eq!(buffered.chunks, fixture.chunks(&image));
}

#[rstest]
#[case::version_1(Fixture::Version1)]
#[case::version_2(Fixture::Version2)]
#[case::version_2_with_a_gap(Fixture::Version2WithGap)]
fn a_filter_is_offered_the_bodies_a_full_traversal_retains(#[case] fixture: Fixture) {
    let image = fixture.image();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        0,
        widths(),
    )
    .unwrap();
    let mut offered = Vec::new();

    let filtered = hdf5_pure_metadata::__private::object_header::parse_filtered(
        &image,
        AccessMode::ReadOnly,
        0,
        widths(),
        BaseAddress::ZERO,
        MessageFilter::Only(&mut |kind, body| {
            offered.push((kind, body.bytes().to_vec(), body.origin()));
            false
        }),
    )
    .unwrap();

    assert!(filtered.messages.is_empty());
    assert_eq!(
        offered,
        header
            .message_bodies()
            .map(|(message, body)| (message.msg_type, body.bytes().to_vec(), body.origin()))
            .collect::<Vec<_>>(),
    );
    let origin = BodyOrigin::ObjectHeaderRecord {
        version: fixture.version(),
    };
    assert_eq!(
        offered,
        fixture
            .messages()
            .into_iter()
            .map(|(kind, body)| (kind, body, origin))
            .collect::<Vec<_>>(),
    );
}

#[rstest]
#[case::version_1(Fixture::Version1)]
#[case::version_2(Fixture::Version2)]
#[case::version_2_with_a_gap(Fixture::Version2WithGap)]
fn each_chunk_observation_covers_the_bytes_its_decoder_reads(#[case] fixture: Fixture) {
    let image = fixture.image();
    let source = RecordingSource {
        bytes: &image,
        reads: RefCell::new(Vec::new()),
    };
    let mut observed = Vec::new();

    hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
        &source,
        AccessMode::ReadOnly,
        PhysicalAddress::new(0),
        widths(),
        BaseAddress::ZERO,
        MessageFilter::All,
        &mut |chunk| observed.push(chunk.allocation()),
    )
    .unwrap();

    let reads = source.reads.into_inner();
    let (probe, chunks) = reads.split_first().unwrap();
    assert_eq!(probe.start().get(), 0);
    assert_eq!(chunks, observed);
    assert_eq!(
        observed,
        fixture
            .chunks(&image)
            .iter()
            .map(|chunk| FileRange::new(
                PhysicalAddress::new(chunk.allocation.0),
                chunk.allocation.1
            )
            .unwrap())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn a_version_2_chunk_observation_reads_its_gap_through_the_frame() {
    let image = Fixture::Version2WithGap.image();
    let mut entries = Vec::new();

    hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
        image.as_slice(),
        AccessMode::ReadOnly,
        PhysicalAddress::new(0),
        widths(),
        BaseAddress::ZERO,
        MessageFilter::All,
        &mut |chunk| {
            let start = chunk.allocation().start().get();
            entries.extend(
                chunk
                    .v2_frame()
                    .unwrap()
                    .records()
                    .map(|entry| match entry.unwrap() {
                        MessageRecordEntry::Gap(gap) => Entry::Gap(gap.bytes().to_vec()),
                        MessageRecordEntry::Record(record) => {
                            Entry::Record(start + record.range().start as u64, record.msg_type())
                        }
                    }),
            );
        },
    )
    .unwrap();

    let block_record = (BLOCK_AT + v2::CONTINUATION_SIGNATURE.len()) as u64;
    assert_eq!(
        entries,
        [
            Entry::Record(V2_PREFIX as u64, MessageType::DATASPACE),
            Entry::Record(
                (V2_PREFIX + V2_RECORD_PREFIX + dataspace().data.len()) as u64,
                MessageType::OBJECT_HEADER_CONTINUATION,
            ),
            Entry::Record(block_record, MessageType::DATATYPE),
            Entry::Gap(GAP.to_vec()),
        ],
    );
}

#[test]
fn a_reference_count_observation_reads_the_record_a_full_traversal_retains() {
    let count = Message::new(
        FixtureType::OBJECT_REFERENCE_COUNT,
        &[0, 5, 0, 0, 0, 0xEE, 0xEE],
    );
    let block = v2::continuation_chunk_with_record_tail(
        &[datatype(), count.clone()],
        v2::HeaderFlags::default(),
        &GAP,
    );
    let image = version_2_image(&block);
    let observer = ObjectReferenceCountObserver::new(PhysicalAddress::new(0));
    let mut error = None;

    let header =
        hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
            image.as_slice(),
            AccessMode::ReadOnly,
            PhysicalAddress::new(0),
            widths(),
            BaseAddress::ZERO,
            MessageFilter::All,
            &mut |chunk| {
                if error.is_none() {
                    error = observer.observe(chunk).err();
                }
            },
        )
        .unwrap();

    assert_eq!(error, None);
    let ObjectReferenceCount::Version2(field) = observer.finish(&header).unwrap() else {
        panic!("expected a version 2 count");
    };
    let (_, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::OBJECT_REFERENCE_COUNT)
        .unwrap();
    assert_eq!(
        body.origin(),
        BodyOrigin::ObjectHeaderRecord {
            version: ObjectHeaderVersion::Two
        }
    );
    let body_at = BLOCK_AT
        + v2::CONTINUATION_SIGNATURE.len()
        + V2_RECORD_PREFIX
        + datatype().data.len()
        + V2_RECORD_PREFIX;
    assert_eq!(&image[body_at..body_at + count.data.len()], body.bytes());
    assert_eq!(field.value(), 5);
    assert_eq!(
        field.range(),
        FileRange::new(PhysicalAddress::new(body_at as u64 + 1), 4).unwrap()
    );
    assert_eq!(
        field.chunk(),
        FileRange::new(PhysicalAddress::new(BLOCK_AT as u64), block.len() as u64).unwrap()
    );
}

#[rstest]
#[case::a_version_1_block_past_the_end(Damage::Version1BlockPastTheEnd)]
#[case::a_version_1_record_past_its_block(Damage::Version1RecordPastItsBlock)]
#[case::a_version_2_block_past_the_end(Damage::Version2BlockPastTheEnd)]
#[case::a_version_2_record_past_its_block(Damage::Version2RecordPastItsBlock)]
#[cfg_attr(
    feature = "checksum",
    case::a_version_2_block_with_a_damaged_checksum(Damage::Version2Checksum)
)]
fn a_buffer_and_a_streaming_source_reject_a_damaged_continuation_alike(#[case] damage: Damage) {
    let (image, expected) = damage.image();

    let buffered = Traversal::read(image.as_slice()).unwrap_err();
    let streamed = Traversal::read(&CopyingSource(image.clone())).unwrap_err();

    assert_eq!(streamed, buffered);
    assert_eq!(buffered.0, expected);
    assert_eq!(buffered.1.len(), damage.observed_chunks());
    assert_eq!(
        hdf5_pure_metadata::__private::object_header::parse(
            &image,
            AccessMode::ReadOnly,
            0,
            widths()
        )
        .unwrap_err(),
        expected,
    );
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Version1,
    Version2,
    Version2WithGap,
}

impl Fixture {
    fn image(self) -> Vec<u8> {
        let mut image = Image::starting_with(&self.header());
        image.place(BLOCK_AT, &self.block());
        image.build()
    }

    fn header(self) -> Vec<u8> {
        let block = self.block();
        match self {
            Self::Version1 => v1::Header::new()
                .message(dataspace())
                .continuation(BLOCK_AT, &block, Widths::EIGHT)
                .build(),
            Self::Version2 | Self::Version2WithGap => v2::Header::new()
                .message(dataspace())
                .continuation(BLOCK_AT, &block, Widths::EIGHT)
                .build(),
        }
    }

    fn version(self) -> ObjectHeaderVersion {
        match self {
            Self::Version1 => ObjectHeaderVersion::One,
            Self::Version2 | Self::Version2WithGap => ObjectHeaderVersion::Two,
        }
    }

    fn block(self) -> Vec<u8> {
        match self {
            Self::Version1 => v1::message_records(&[datatype()]),
            Self::Version2 => v2::continuation_chunk(&[datatype()], v2::HeaderFlags::default()),
            Self::Version2WithGap => v2::continuation_chunk_with_record_tail(
                &[datatype()],
                v2::HeaderFlags::default(),
                &GAP,
            ),
        }
    }

    fn messages(self) -> Vec<(MessageType, Vec<u8>)> {
        let continuation =
            Message::continuation(BLOCK_AT as u64, self.block().len() as u64, Widths::EIGHT);
        let retained = match self {
            Self::Version1 => vec![dataspace(), continuation, datatype()],
            Self::Version2 | Self::Version2WithGap => vec![dataspace(), datatype()],
        };
        retained
            .into_iter()
            .map(|message| (MessageType::from_u16(message.msg_type.0), message.data))
            .collect()
    }

    fn chunks(self, image: &[u8]) -> Vec<Chunk> {
        let root_len = self.header().len();
        let block_len = self.block().len();
        let (root_records, block_records) = match self {
            Self::Version1 => (v1::PREFIX..root_len, 0..block_len),
            Self::Version2 | Self::Version2WithGap => (
                V2_PREFIX..root_len - checksum::CHECKSUM,
                v2::CONTINUATION_SIGNATURE.len()..block_len - checksum::CHECKSUM,
            ),
        };
        vec![
            Chunk::new(image, 0..root_len, root_records),
            Chunk::new(
                image,
                BLOCK_AT..BLOCK_AT + block_len,
                BLOCK_AT + block_records.start..BLOCK_AT + block_records.end,
            ),
        ]
    }
}

#[derive(Clone, Copy, Debug)]
enum Damage {
    Version1BlockPastTheEnd,
    Version1RecordPastItsBlock,
    Version2BlockPastTheEnd,
    Version2RecordPastItsBlock,
    #[cfg(feature = "checksum")]
    Version2Checksum,
}

impl Damage {
    fn observed_chunks(self) -> usize {
        match self {
            Self::Version1BlockPastTheEnd | Self::Version2BlockPastTheEnd => 1,
            #[cfg(feature = "checksum")]
            Self::Version2Checksum => 1,
            Self::Version1RecordPastItsBlock | Self::Version2RecordPastItsBlock => 2,
        }
    }

    fn image(self) -> (Vec<u8>, FormatError) {
        let block = v2::continuation_chunk(&[datatype()], v2::HeaderFlags::default());
        match self {
            Self::Version1BlockPastTheEnd => {
                let header = v1::Header::new()
                    .message(Message::continuation(BLOCK_AT as u64, 16, Widths::EIGHT))
                    .build();
                let available = header.len() as u64;
                (
                    header,
                    FormatError::UnexpectedSourceEof {
                        expected: BLOCK_AT as u64 + 16,
                        available,
                    },
                )
            }
            Self::Version1RecordPastItsBlock => {
                let mut block = v1::message_records(&[datatype()]);
                block.truncate(v1::RECORD_PREFIX + v1::MESSAGE_ALIGNMENT);
                let expected = v1::RECORD_PREFIX + datatype().data.len();
                let available = block.len();
                (
                    version_1_image(&block),
                    FormatError::UnexpectedEof {
                        expected,
                        available,
                    },
                )
            }
            Self::Version2BlockPastTheEnd => {
                let header = v2::Header::new()
                    .continuation(BLOCK_AT, &block, Widths::EIGHT)
                    .build();
                let available = header.len() as u64;
                (
                    header,
                    FormatError::UnexpectedSourceEof {
                        expected: (BLOCK_AT + block.len()) as u64,
                        available,
                    },
                )
            }
            Self::Version2RecordPastItsBlock => {
                let mut block = block;
                let record_at = v2::CONTINUATION_SIGNATURE.len();
                v2::set_record_body_size(&mut block, record_at, 0x100);
                let len = block.len();
                checksum::restamp(&mut block, 0, len);
                (
                    version_2_image(&block),
                    FormatError::UnexpectedEof {
                        expected: record_at + V2_RECORD_PREFIX + 0x100,
                        available: len - checksum::CHECKSUM,
                    },
                )
            }
            #[cfg(feature = "checksum")]
            Self::Version2Checksum => {
                let mut block = block;
                let checksum_at = block.len() - checksum::CHECKSUM;
                let computed = checksum::lookup3(&block[..checksum_at]);
                block[checksum_at] ^= 0x5A;
                let expected = u32::from_le_bytes(block[checksum_at..].try_into().unwrap());
                (
                    version_2_image(&block),
                    FormatError::ChecksumMismatch { expected, computed },
                )
            }
        }
    }
}

#[derive(Debug, PartialEq)]
struct Traversal {
    messages: Vec<(MessageType, Vec<u8>)>,
    chunks: Vec<Chunk>,
}

impl Traversal {
    fn read(
        source: &(impl ReadAt<PhysicalAddress> + ?Sized),
    ) -> Result<Self, (FormatError, Vec<Chunk>)> {
        let mut chunks = Vec::new();
        let header =
            hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
                source,
                AccessMode::ReadOnly,
                PhysicalAddress::new(0),
                widths(),
                BaseAddress::ZERO,
                MessageFilter::All,
                &mut |chunk| {
                    let allocation = chunk.allocation();
                    let records = chunk.records();
                    chunks.push(Chunk {
                        allocation: (allocation.start().get(), allocation.length()),
                        records: (records.range().start().get(), records.bytes().to_vec()),
                    });
                },
            );
        match header {
            Ok(header) => Ok(Self {
                messages: messages(&header),
                chunks,
            }),
            Err(error) => Err((error, chunks)),
        }
    }
}

#[derive(Debug, PartialEq)]
struct Chunk {
    allocation: (u64, u64),
    records: (u64, Vec<u8>),
}

impl Chunk {
    fn new(image: &[u8], allocation: Range<usize>, records: Range<usize>) -> Self {
        Self {
            allocation: (allocation.start as u64, allocation.len() as u64),
            records: (records.start as u64, image[records].to_vec()),
        }
    }
}

#[derive(Debug, PartialEq)]
enum Entry {
    Gap(Vec<u8>),
    Record(u64, MessageType),
}

struct RecordingSource<'a> {
    bytes: &'a [u8],
    reads: RefCell<Vec<FileRange>>,
}

impl ReadAt<PhysicalAddress> for RecordingSource<'_> {
    fn len(&self) -> u64 {
        ReadAt::len(self.bytes)
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.bytes.read_into(address, buf)
    }

    fn read_metadata_bytes(
        &self,
        _address: PhysicalAddress,
        _len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        Err(FormatError::Source("unexpected vector read".into()))
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.reads
            .borrow_mut()
            .push(FileRange::new(address, len as u64).unwrap());
        self.bytes.read_metadata(address, len)
    }
}

struct CopyingSource(Vec<u8>);

impl ReadAt<PhysicalAddress> for CopyingSource {
    fn len(&self) -> u64 {
        ReadAt::len(self.0.as_slice())
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.0.as_slice().read_into(address, buf)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.0.as_slice().read_metadata_bytes(address, len)
    }
}

fn messages(header: &ObjectHeader) -> Vec<(MessageType, Vec<u8>)> {
    header
        .messages
        .iter()
        .map(|message| (message.msg_type, message.data.clone()))
        .collect()
}

fn version_1_image(block: &[u8]) -> Vec<u8> {
    let mut image = Image::starting_with(
        &v1::Header::new()
            .continuation(BLOCK_AT, block, Widths::EIGHT)
            .build(),
    );
    image.place(BLOCK_AT, block);
    image.build()
}

fn version_2_image(block: &[u8]) -> Vec<u8> {
    let mut image = Image::starting_with(
        &v2::Header::new()
            .continuation(BLOCK_AT, block, Widths::EIGHT)
            .build(),
    );
    image.place(BLOCK_AT, block);
    image.build()
}

fn dataspace() -> Message {
    Message::new(FixtureType::DATASPACE, &[0x11; 8])
}

fn datatype() -> Message {
    Message::new(FixtureType::DATATYPE, &[0x22; 16])
}

fn widths() -> FormatWidths {
    FormatWidths::from_sizes(8, 8).unwrap()
}

const BLOCK_AT: usize = 256;
const GAP: [u8; 3] = [0xAA, 0xBB, 0xCC];
const V2_PREFIX: usize = 7;
const V2_RECORD_PREFIX: usize = 4;
