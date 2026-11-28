#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::File;
use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::{BaseAddress, PhysicalAddress};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, MessageFilter, MetadataSource, ObjectHeader, ObjectHeaderVersion,
};
use hdf5_pure_format::{FormatError, MessageType};
use rstest::rstest;
use test_util::object_header::v1;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::file;

#[rstest]
#[case::version_1(ObjectHeaderVersion::One)]
#[case::version_2(ObjectHeaderVersion::Two)]
fn buffered_and_streaming_traversals_report_the_header_libhdf5_reports(
    #[case] version: ObjectHeaderVersion,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("continued.h5");
    write_continued_root(&path, version);
    let native = file::libhdf5_open(&path);
    let reported = c_object::header_info(&native, ".");
    let attributes = native.attr_names().unwrap().len();
    native.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let pure = File::open(&path).unwrap();
    let superblock = pure.superblock();
    let address = superblock
        .base_address
        .resolve(superblock.root_group_address)
        .unwrap();
    let widths = FormatWidths {
        offsets: superblock.offset_size,
        lengths: superblock.length_size,
    };
    let base = superblock.base_address;
    pure.close().unwrap();

    let buffered = ObjectHeader::parse_with_base_and_widths(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(address.get()).unwrap(),
        widths,
        base,
    )
    .unwrap();
    let mut sliced_chunks = Vec::new();
    let sliced = traverse(bytes.as_slice(), address, widths, base, &mut |chunk| {
        sliced_chunks.push(chunk);
    });
    let mut streamed_chunks = Vec::new();
    let streamed = traverse(
        &CopyingSource(bytes.clone()),
        address,
        widths,
        base,
        &mut |chunk| streamed_chunks.push(chunk),
    );

    assert_eq!(records(&sliced), records(&buffered));
    assert_eq!(records(&streamed), records(&buffered));
    assert_eq!(streamed_chunks, sliced_chunks);
    assert_eq!(buffered.version, version);
    assert!(
        sliced_chunks.len() > 1,
        "the root header has a continuation chunk"
    );
    assert_eq!(
        buffered
            .messages
            .iter()
            .filter(|message| message.msg_type == MessageType::ATTRIBUTE)
            .count(),
        attributes,
    );
    assert_eq!(
        Space::observed(&buffered, &sliced_chunks),
        Space::reported(&reported)
    );
}

#[derive(Debug, PartialEq)]
struct Observed {
    allocation: (u64, u64),
    records_len: u64,
    v2_records: Option<Vec<(MessageType, u64)>>,
}

// The space accounting of `H5O__get_hdr_info_real` (`H5Oint.c`, HDF5 2.2.0), with the Nil message
// bit cleared from the message types.
#[derive(Debug, PartialEq)]
struct Space {
    nchunks: u64,
    total: u64,
    meta: u64,
    mesg: u64,
    free: u64,
    present: u64,
}

impl Space {
    fn reported(info: &libhdf5_sys::h5o::H5O_hdr_info_t) -> Self {
        Self {
            nchunks: u64::from(info.nchunks),
            total: info.space.total,
            meta: info.space.meta,
            mesg: info.space.mesg,
            free: info.space.free,
            present: info.mesg.present & !(1 << MessageType::NIL.to_u16()),
        }
    }

    fn observed(header: &ObjectHeader, chunks: &[Observed]) -> Self {
        let (prefix_len, records) = match header.version {
            ObjectHeaderVersion::One => (
                v1::RECORD_PREFIX as u64,
                header
                    .messages
                    .iter()
                    .map(|message| (message.msg_type, message.size as u64))
                    .collect::<Vec<_>>(),
            ),
            ObjectHeaderVersion::Two => (
                header.prefix.unwrap().layout.prefix_len() as u64,
                chunks
                    .iter()
                    .flat_map(|chunk| chunk.v2_records.clone().unwrap())
                    .collect(),
            ),
        };
        let total = chunks.iter().map(|chunk| chunk.allocation.1).sum::<u64>();
        let framing = chunks
            .iter()
            .map(|chunk| chunk.allocation.1 - chunk.records_len)
            .sum::<u64>();
        let continuations = records
            .iter()
            .filter(|(kind, _)| *kind == MessageType::OBJECT_HEADER_CONTINUATION)
            .map(|(_, len)| len)
            .sum::<u64>();
        let meta = framing + prefix_len * records.len() as u64 + continuations;
        let mesg = records.iter().map(|(_, len)| len).sum::<u64>() - continuations;
        Self {
            nchunks: chunks.len() as u64,
            total,
            meta,
            mesg,
            free: total - meta - mesg,
            present: records
                .iter()
                .fold(0, |present, (kind, _)| present | (1 << kind.to_u16())),
        }
    }
}

fn traverse(
    source: &(impl MetadataSource + ?Sized),
    address: PhysicalAddress,
    widths: FormatWidths,
    base: BaseAddress,
    push: &mut dyn FnMut(Observed),
) -> ObjectHeader {
    ObjectHeader::parse_from_source_with_chunk_observer(
        source,
        AccessMode::ReadOnly,
        address,
        widths,
        base,
        MessageFilter::All,
        &mut |chunk| {
            let start = chunk.allocation().start().get();
            push(Observed {
                allocation: (start, chunk.allocation().length()),
                records_len: chunk.records().range().length(),
                v2_records: chunk.v2_frame().map(|frame| {
                    frame
                        .records()
                        .filter_map(|entry| entry.unwrap().record())
                        .filter(|record| record.msg_type() != MessageType::NIL)
                        .map(|record| (record.msg_type(), record.body().len() as u64))
                        .collect()
                }),
            });
        },
    )
    .unwrap()
}

fn records(header: &ObjectHeader) -> Vec<(MessageType, Vec<u8>)> {
    header
        .messages
        .iter()
        .map(|message| (message.msg_type, message.data.clone()))
        .collect()
}

fn write_continued_root(path: &Path, version: ObjectHeaderVersion) {
    let native = match version {
        ObjectHeaderVersion::One => file::libhdf5_create_earliest(path),
        ObjectHeaderVersion::Two => file::libhdf5_create_v18(path),
    };
    for index in 0..ENTRIES {
        native
            .create_group(&format!("{index:02}{}", "n".repeat(NAME_LEN)))
            .unwrap();
        native
            .new_attr::<u32>()
            .shape(())
            .create(format!("{index:02}{}", "a".repeat(NAME_LEN)).as_str())
            .unwrap()
            .write_scalar(&u32::try_from(index).unwrap())
            .unwrap();
    }
    native.close().unwrap();
}

struct CopyingSource(Vec<u8>);

impl MetadataSource for CopyingSource {
    type Bytes<'a> = Vec<u8>;

    fn read_metadata(&self, offset: u64, len: usize) -> Result<Self::Bytes<'_>, FormatError> {
        self.read_metadata_at(offset, len)
    }

    fn len(&self) -> u64 {
        MetadataSource::len(self.0.as_slice())
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.0.as_slice().read_at(offset, buf)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.0.as_slice().read_metadata_at(offset, len)
    }
}

const ENTRIES: usize = 8;
const NAME_LEN: usize = 300;
