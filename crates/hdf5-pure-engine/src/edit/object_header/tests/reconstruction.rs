use core::cell::Cell;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::Encode;
use hdf5_pure_metadata::__private::superblock;
use test_util::checksum;
use test_util::object_header::v2::{self, Header, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageFlags as WireFlags, MessageType as WireType};
use test_util::superblock::v2 as superblock_bytes;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::temp;

use super::*;
use crate::edit::OpeningExtension;
use crate::edit::context::FileContext;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::source::ReadSeekSource;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::source::SourceReader;

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn continuation_reconstruction_retains_both_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[values(HeaderFlags::default(), HeaderFlags::TRACKS_CREATION_ORDER)] flags: HeaderFlags,
) {
    let widths = FormatWidths { offsets, lengths };
    let wire = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let undefined = RelativeAddress::undefined(offsets).get();
    let info = Message::new(
        WireType::FILE_SPACE_INFO,
        &info_bytes::version_0(
            wire,
            info_bytes::ALL_PERSIST,
            1,
            &[undefined; info_bytes::VERSION_0_MANAGERS],
        ),
    );
    let other = Message::new(WireType::UNKNOWN, &[17, 19, 23]).with_creation_order(7);
    let continuation = v2::continuation_chunk(core::slice::from_ref(&other), flags);
    let root = Header::new()
        .flags(flags)
        .message(info.clone())
        .continuation(1_536, &continuation, wire)
        .build();
    let mut bytes = vec![0; 2_048 + continuation.len()];
    bytes[1_024..1_024 + root.len()].copy_from_slice(&root);
    bytes[2_048..].copy_from_slice(&continuation);
    let source = CountedSource::new(&bytes);
    let addresses = AddressMap::from_effective_base(BaseAddress::new(512));
    let prepared =
        ExtensionReconstruction::read(&source, PhysicalAddress::new(1_024), addresses, widths)
            .unwrap();
    assert_eq!(prepared.region.widths(), widths);
    assert_eq!(
        &prepared.region[..],
        v2::message_records(&[info, other], flags)
    );
    assert_eq!(source.calls.get(), 3);
    let placeholder = file_space_info::persistent_placeholder(
        FileSpaceStrategy::Page,
        ByteLength::new(1),
        FileSpacePageSize::DEFAULT,
    );
    let replacement = prepared.rewrite(&placeholder).unwrap();
    assert_eq!(replacement.widths(), widths);
    let record = replacement
        .splice_first(MessageType::FILE_SPACE_INFO)
        .unwrap()
        .unwrap();
    let decoded = FileSpaceInfo::decode_prefix(record.record().body(), widths)
        .unwrap()
        .into_value();
    assert_eq!(decoded, placeholder);
    let header = NormalizedHeader::new(&replacement).unwrap();
    assert_eq!(header.geometry().unwrap().widths(), widths);
    let chunks = read_oh_chunks(&source, PhysicalAddress::new(1_024), addresses, widths).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[1].span.start().get(), 2_048);
    assert_eq!(
        chunks[1].span.length(),
        u64::try_from(continuation.len()).unwrap()
    );
}

#[rstest]
#[case::root(0)]
#[case::continuation(1)]
fn gathering_verifies_the_checksum_of_each_chunk(
    #[case] damaged: usize,
    #[values(HeaderFlags::default(), HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER)]
    flags: HeaderFlags,
) {
    let mut fixture = Predecessor::new(flags, true, true, 2);
    let range = fixture.chunks[damaged].clone();
    let checksum_at = range.end - checksum::CHECKSUM;
    let computed = checksum::lookup3(&fixture.bytes[range.start..checksum_at]);
    assert_eq!(
        &fixture.bytes[checksum_at..range.end],
        computed.to_le_bytes()
    );
    fixture.bytes[checksum_at] ^= 1;
    let source = CountedSource::new(&fixture.bytes);
    let error = WriteEngine::gather_oh_messages(
        &source,
        PhysicalAddress::new(fixture.root),
        fixture.addresses,
        crate::file_writer::WIDTHS,
    )
    .unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::ChecksumMismatch {
        expected, computed: actual,
    }) if expected == computed ^ 1 && actual == computed),
        "{error:?}"
    );
    assert_eq!(source.calls.get(), u64::try_from(damaged + 2).unwrap());
    let expected_bytes = OBJECT_HEADER_PREFIX_MAX_LEN
        + fixture.chunks[..=damaged]
            .iter()
            .map(core::ops::Range::len)
            .sum::<usize>();
    assert_eq!(source.bytes.get(), u64::try_from(expected_bytes).unwrap());
}

#[rstest]
#[case::without_flags(HeaderFlags::default())]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER)]
fn compact_reconstruction_preserves_records_and_optional_prefixes(
    #[case] flags: HeaderFlags,
    #[values(false, true)] times: bool,
    #[values(false, true)] phase_change: bool,
    #[values(1, 4)] chunks: usize,
) {
    let fixture = Predecessor::new(flags, times, phase_change, chunks);
    let source = CountedSource::new(&fixture.bytes);
    let prepared = ExtensionReconstruction::read(
        &source,
        PhysicalAddress::new(fixture.root),
        fixture.addresses,
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    assert_eq!(&prepared.region[..], &fixture.records);
    assert_eq!(prepared.region.v2_prefix(), Some(fixture.props));
    assert!(prepared.region.bytes.capacity() < fixture.records.len() * 2);
    assert_eq!(source.calls.get(), u64::try_from(chunks + 1).unwrap());
    assert_eq!(source.bytes.get(), fixture.read_bytes);
    let reads = (source.calls.get(), source.bytes.get());
    let expected_records = |body: &[u8]| {
        v2::message_records(
            &[
                Message::new(WireType::FILE_SPACE_INFO, body)
                    .with_flags(WireFlags::FORBID_SHARING)
                    .with_creation_order(7),
                Message::new(WireType::UNKNOWN, &[0xA5; 13])
                    .with_flags(WireFlags::MARK_IF_UNKNOWN)
                    .with_creation_order(11),
            ],
            flags,
        )
        .repeat(chunks)
    };
    let placeholder = file_space_info::persistent_placeholder(
        FileSpaceStrategy::Page,
        ByteLength::new(7),
        FileSpacePageSize::DEFAULT,
    );
    let body = write::FileSpaceInfo::new(WIDTHS, &placeholder)
        .unwrap()
        .to_bytes()
        .unwrap();
    let replacement = prepared.rewrite(&placeholder).unwrap();
    assert_eq!(&replacement[..], &expected_records(&body));
    assert_eq!(replacement.v2_prefix(), Some(fixture.props));
    let final_info = file_space_info::persistent_managers(
        FileSpaceStrategy::Page,
        ByteLength::new(9),
        FileSpacePageSize::try_from(8_192).unwrap(),
        core::array::from_fn(|index| {
            DecodedRelativeAddress::Defined(RelativeAddress::new(
                32_768 + u64::try_from(index).unwrap() * 4_096,
            ))
        }),
        RelativeAddress::new(1_048_576),
    );
    let final_body = write::FileSpaceInfo::new(WIDTHS, &final_info)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_ne!(body, final_body);
    let replacement = prepared.rewrite(&final_info).unwrap();
    assert_eq!(&replacement[..], &expected_records(&final_body));
    assert_eq!(replacement.v2_prefix(), Some(fixture.props));
    let allocation = Extent::new(RelativeAddress::new(1_024), ByteLength::new(262_144)).unwrap();
    let header = NormalizedHeader::new(&replacement).unwrap();
    let encoded = header
        .geometry()
        .unwrap()
        .into_allocation(allocation.start(), allocation.len().get())
        .unwrap()
        .encode()
        .unwrap();
    assert_eq!(
        u64::try_from(encoded.len()).unwrap(),
        allocation.len().get()
    );
    assert_eq!((source.calls.get(), source.bytes.get()), reads);
    let raw = WriteEngine::gather_oh_messages(
        &source,
        PhysicalAddress::new(fixture.root),
        fixture.addresses,
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    assert!(raw.len() >= chunks * 60_000);
    assert_eq!(&raw.without_nil().unwrap()[..], &fixture.records);
    let collected = read_oh_chunks(
        &source,
        PhysicalAddress::new(fixture.root),
        fixture.addresses,
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    assert_eq!(collected.len(), chunks);
    if chunks == 1 {
        assert_eq!(collected.capacity(), 1);
    }
}

#[rstest]
#[case::without_flags(HeaderFlags::default())]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER)]
fn compact_reconstruction_checks_records_after_nil_and_file_space_info(#[case] flags: HeaderFlags) {
    let mut fixture = Predecessor::new(flags, false, false, 4);
    let record = v2::message_record(&Message::new(WireType::UNKNOWN, &[0xA5; 13]), flags);
    let start = fixture.bytes.len() - checksum::CHECKSUM - record.len();
    fixture.bytes[start + 1..start + 3].copy_from_slice(&14u16.to_le_bytes());
    let chunk = fixture.chunks.last().unwrap();
    checksum::restamp(&mut fixture.bytes, chunk.start, chunk.len());
    let source = BytesSource::new(&fixture.bytes);
    let err = ExtensionReconstruction::read(
        &source,
        PhysicalAddress::new(fixture.root),
        fixture.addresses,
        crate::file_writer::WIDTHS,
    )
    .err()
    .unwrap();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(reason, "malformed object header message");
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::four_chunks(4)]
#[case::sixty_four_chunks(64)]
fn compact_reconstruction_bounds_retained_and_peak_bytes(#[case] chunks: usize) {
    let fixture = Predecessor::new(HeaderFlags::default(), false, false, chunks);
    let source = CountedSource::new(&fixture.bytes);
    let name = format!("compact_extension_{chunks}");
    let (prepared, compact) = allocation::measure(&name, || {
        ExtensionReconstruction::read(
            &source,
            PhysicalAddress::new(fixture.root),
            fixture.addresses,
            crate::file_writer::WIDTHS,
        )
        .unwrap()
    });
    assert_eq!(&prepared.region[..], &fixture.records);
    let name = format!("raw_extension_control_{chunks}");
    let (raw, control) = allocation::measure(&name, || {
        WriteEngine::gather_oh_messages(
            &source,
            PhysicalAddress::new(fixture.root),
            fixture.addresses,
            crate::file_writer::WIDTHS,
        )
        .unwrap()
    });
    assert!(control.bytes >= fixture.read_bytes, "{control}");
    assert!(
        control.live_bytes >= u64::try_from(raw.len()).unwrap(),
        "{control}"
    );
    assert!(compact.bytes >= fixture.read_bytes, "{compact}");
    assert!(
        compact.live_bytes >= u64::try_from(fixture.records.len()).unwrap(),
        "{compact}"
    );
    assert!(
        compact.live_bytes < u64::try_from(fixture.records.len() * 2).unwrap(),
        "{compact}"
    );
    assert!(compact.peak_bytes < 80_000, "{compact}");
    assert!(
        compact.bytes < fixture.read_bytes + u64::try_from(chunks * 1_024).unwrap(),
        "{compact}"
    );
    assert!(
        compact.live_bytes * 100 < control.live_bytes,
        "{compact} versus {control}"
    );
    eprintln!(
        "{chunks} chunks: source calls={}, bytes={}, retained record bytes={}, capacity={}",
        source.calls.get() / 2,
        source.bytes.get() / 2,
        prepared.region.len(),
        prepared.region.bytes.capacity()
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::one_chunk(1)]
#[case::four_chunks(4)]
#[case::sixty_four_chunks(64)]
fn opening_extension_reuses_one_source_pass_and_retains_only_facts(#[case] chunks: usize) {
    let mut fixture = Predecessor::new(HeaderFlags::default(), true, true, chunks);
    let context = fixture.opening_context();
    let path = temp::temp_path("opening-extension-cost.h5");
    std::fs::write(&path, &fixture.bytes).unwrap();
    let source = CountedDisk {
        inner: ReadSeekSource::new(std::fs::File::open(&path).unwrap()).unwrap(),
        calls: Cell::new(0),
        bytes: Cell::new(0),
    };
    source.inner.read_at(0, &mut []).unwrap();
    let (facts, measured) = allocation::measure(&format!("opening_extension_{chunks}"), || {
        OpeningExtension::read(&source, &context).unwrap()
    });
    let calls = source.calls.get();
    let bytes = source.bytes.get();
    assert_eq!(calls, u64::try_from(chunks + 2).unwrap());
    assert!(bytes >= u64::try_from(chunks * 60_000).unwrap());
    let (control, previous) = allocation::measure(&format!("opening_control_{chunks}"), || {
        previous_opening_extension(&source, &context)
    });
    assert_eq!(facts.info, control.info);
    let (address, info) = facts.info.unwrap();
    assert_eq!(address, fixture.root);
    assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
    assert!(info.persist());
    assert_eq!(info.threshold(), 1);
    assert_eq!(
        info.manager_addrs(),
        vec![DecodedRelativeAddress::Undefined; info_bytes::VERSION_0_MANAGERS]
    );
    let allocations = facts.allocations.unwrap();
    assert_eq!(allocations.len(), chunks);
    assert_eq!(allocations[0].start().get(), fixture.root);
    assert_eq!(allocations, control.allocations.unwrap());
    assert_eq!(source.calls.get() - calls, 2 * calls - 1);
    assert_eq!(
        source.bytes.get() - bytes,
        2 * bytes - u64::try_from(v2::SIGNATURE.len()).unwrap()
    );
    assert!(previous.peak_bytes >= u64::try_from(chunks * 60_000).unwrap());
    assert!(
        measured.live_bytes >= u64::try_from(chunks * 16).unwrap(),
        "{measured}"
    );
    assert!(
        measured.live_bytes <= u64::try_from(chunks * 64 + 128).unwrap(),
        "{measured}"
    );
    assert!(measured.peak_bytes < 140_000, "{measured}");
    assert!(
        measured.bytes < bytes + u64::try_from(chunks * 1_024).unwrap(),
        "{measured}"
    );
    eprintln!(
        "{chunks} chunks: opening {measured}; previous {previous}; physical calls={calls}, bytes={bytes}; previous calls={}, bytes={}",
        source.calls.get() - calls,
        source.bytes.get() - bytes
    );
}

#[rstest]
#[case::last_supported(256, false)]
#[case::first_unsupported(257, true)]
fn opening_extension_retains_the_editor_chunk_limit(#[case] chunks: usize, #[case] rejected: bool) {
    let mut fixture = Predecessor::new(HeaderFlags::default(), false, false, chunks);
    let context = fixture.opening_context();
    let source = BytesSource::new(&fixture.bytes);
    let facts = OpeningExtension::read(&source, &context).unwrap();
    assert_eq!(facts.info.unwrap().1.threshold(), 1);
    if rejected {
        let error = facts.allocations.unwrap_err();
        let Error::EditUnsupported(reason) = error else {
            panic!("expected EditUnsupported, got {error:?}");
        };
        assert_eq!(reason, "object header has too many continuation chunks");
        let observed = facts.extension_ranges.into_vec();
        assert_eq!(observed.len(), chunks);
        assert_eq!(observed[0].start().get(), fixture.root);
    } else {
        let allocations = facts.allocations.unwrap();
        assert_eq!(allocations.len(), chunks);
        assert_eq!(allocations[0].start().get(), fixture.root);
        assert!(facts.extension_ranges.into_vec().is_empty());
    }
}

#[test]
fn opening_non_persistent_extension_retains_chunks_past_editor_limit() {
    let message = Message::new(
        WireType::FILE_SPACE_INFO,
        &info_bytes::non_persistent_version_1(Widths::EIGHT, info_bytes::PAGE, 9, 4_096),
    );
    let fixture = OpeningFixture::new(NonZeroUsize::new(257).unwrap(), Some(message));
    let source = BytesSource::new(&fixture.bytes);
    let facts = OpeningExtension::read(&source, &fixture.context).unwrap();
    assert!(!facts.info.unwrap().1.persist());
    assert!(facts.allocations.unwrap().is_empty());
    assert_eq!(facts.extension_ranges.into_vec(), fixture.ranges);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Debug)]
enum SkippedFacts {
    Absent,
    NonPersistent,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::absent(SkippedFacts::Absent)]
#[case::non_persistent(SkippedFacts::NonPersistent)]
fn opening_without_retirement_facts_skips_owned_range_storage(
    #[case] case: SkippedFacts,
    #[values(1, 2, 8)] chunks: usize,
) {
    let message = match case {
        SkippedFacts::Absent => None,
        SkippedFacts::NonPersistent => Some(Message::new(
            WireType::FILE_SPACE_INFO,
            &info_bytes::non_persistent_version_1(Widths::EIGHT, info_bytes::PAGE, 9, 4_096),
        )),
    };
    let fixture = OpeningFixture::new(NonZeroUsize::new(chunks).unwrap(), message);
    let source = CountedSource::new(&fixture.bytes);
    let context = &fixture.context;
    let (facts, measured) = allocation::measure(&format!("opening_skip_{case:?}_{chunks}"), || {
        OpeningExtension::read(&source, context).unwrap()
    });
    let (previous, control) =
        allocation::measure(&format!("opening_skip_control_{case:?}_{chunks}"), || {
            previous_opening_extension(&source, context)
        });
    assert_eq!(source.calls.get(), 2 * u64::try_from(chunks + 2).unwrap());
    assert_eq!(facts.info, previous.info);
    match case {
        SkippedFacts::Absent => assert_eq!(facts.info, None),
        SkippedFacts::NonPersistent => {
            let (at, info) = facts.info.unwrap();
            assert_eq!(at, fixture.ranges[0].start().get());
            assert!(!info.persist());
            assert_eq!(info.strategy(), FileSpaceStrategy::Page);
            assert_eq!(info.threshold(), 9);
            assert_eq!(info.page_size().unwrap().get(), 4_096);
        }
    }
    let ranges = facts.allocations.unwrap();
    assert!(ranges.is_empty());
    assert_eq!(ranges.capacity(), 0);
    assert!(previous.allocations.unwrap().is_empty());
    assert!(control.blocks >= 3, "{control}");
    assert!(
        control.bytes >= u64::try_from(chunks * 128).unwrap(),
        "{control}"
    );
    assert_eq!(measured.live_bytes, 0, "{measured}");
    assert!(
        measured.blocks <= control.blocks,
        "{measured} versus {control}"
    );
    assert!(
        measured.bytes <= control.bytes,
        "{measured} versus {control}"
    );
    if matches!(case, SkippedFacts::Absent) {
        assert_eq!(measured.blocks, control.blocks);
        assert_eq!(measured.bytes, control.bytes);
    }
    eprintln!(
        "{case:?}, {chunks} chunks: inline scratch size={}, candidate size={}",
        core::mem::size_of::<ExtensionRanges>(),
        core::mem::size_of::<ExtensionAllocations>()
    );
}

#[rstest]
#[case::two_chunks(2)]
#[case::eight_chunks(8)]
fn a_late_persisting_message_keeps_all_preceding_allocation_ranges(#[case] chunks: usize) {
    let message = Message::new(
        WireType::FILE_SPACE_INFO,
        &info_bytes::version_0(
            Widths::EIGHT,
            info_bytes::ALL_PERSIST,
            7,
            &[u64::MAX; info_bytes::VERSION_0_MANAGERS],
        ),
    );
    let fixture = OpeningFixture::new(NonZeroUsize::new(chunks).unwrap(), Some(message));
    let source = CountedSource::new(&fixture.bytes);
    let facts = OpeningExtension::read(&source, &fixture.context).unwrap();
    let (address, info) = facts.info.unwrap();
    assert_eq!(address, fixture.ranges[0].start().get());
    assert!(info.persist());
    assert_eq!(info.threshold(), 7);
    assert_eq!(facts.allocations.unwrap(), fixture.ranges);
    assert_eq!(source.calls.get(), u64::try_from(chunks + 2).unwrap());
}

struct OpeningFixture {
    bytes: Vec<u8>,
    context: FileContext,
    ranges: Vec<FileRange>,
}

impl OpeningFixture {
    fn new(chunks: NonZeroUsize, message: Option<Message>) -> Self {
        let chunks = chunks.get();
        let flags = HeaderFlags::CHUNK_SIZE_WIDTH;
        let mut header = Header::new().flags(flags).message(Message::nil(128));
        if chunks == 1
            && let Some(message) = &message
        {
            header = header.message(message.clone());
        }
        let mut pieces = Vec::new();
        for index in 1..chunks {
            let mut messages = vec![Message::nil(128)];
            if index == chunks - 1
                && let Some(message) = &message
            {
                messages.push(message.clone());
            }
            let piece = v2::continuation_chunk(&messages, flags);
            let at = 8_192 + (index - 1) * 1_024;
            header = header.continuation(at, &piece, Widths::EIGHT);
            pieces.push((at, piece));
        }
        let header = header.build();
        let address = 128;
        let end = pieces
            .last()
            .map_or(address + header.len(), |(at, piece)| at + piece.len());
        let mut bytes = superblock_bytes::Superblock::new(Widths::EIGHT)
            .extension_address(u64::try_from(address).unwrap())
            .eof_address(u64::try_from(end).unwrap())
            .build();
        bytes.resize(end, 0);
        bytes[address..address + header.len()].copy_from_slice(&header);
        let mut ranges = vec![
            FileRange::new(
                PhysicalAddress::new(u64::try_from(address).unwrap()),
                u64::try_from(header.len()).unwrap(),
            )
            .unwrap(),
        ];
        for (at, piece) in pieces {
            bytes[at..at + piece.len()].copy_from_slice(&piece);
            ranges.push(
                FileRange::new(
                    PhysicalAddress::new(u64::try_from(at).unwrap()),
                    u64::try_from(piece.len()).unwrap(),
                )
                .unwrap(),
            );
        }
        let context = FileContext::new(superblock::read(&bytes[..]).unwrap()).unwrap();
        Self {
            bytes,
            context,
            ranges,
        }
    }
}

/// Prepares equivalent facts through separate message and allocation traversals.
///
/// Returns decoded settings and ranges after releasing the temporary raw chunks.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn previous_opening_extension(source: &impl Source, context: &FileContext) -> OpeningExtension {
    let address = context
        .address_map()
        .to_physical(context.superblock().superblock_extension_address().unwrap())
        .unwrap()
        .get();
    let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
        &SourceReader::new(source),
        AccessMode::ReadWrite,
        address,
        context.widths(),
        context.address_map().effective_base(),
    )
    .unwrap();
    let info = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::FILE_SPACE_INFO)
        .map(|(_, body)| {
            body.decode::<FileSpaceInfo>(context.widths())
                .unwrap()
                .into_value()
        });
    drop(header);
    let allocations = if info.as_ref().is_some_and(|info| info.persist()) {
        read_oh_chunks(
            source,
            PhysicalAddress::new(address),
            context.address_map(),
            context.widths(),
        )
        .map(|chunks| chunks.into_iter().map(|chunk| chunk.span).collect())
    } else {
        Ok(Vec::new())
    };
    OpeningExtension {
        info: info.map(|info| (address, info)),
        allocations,
        extension_ranges: ExtensionRanges::Empty,
        shared_table: Ok(None),
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct CountedDisk {
    inner: ReadSeekSource<std::fs::File>,
    calls: Cell<u64>,
    bytes: Cell<u64>,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Source for CountedDisk {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.calls.set(self.calls.get() + 1);
        self.bytes
            .set(self.bytes.get() + u64::try_from(bytes.len()).unwrap());
        self.inner.read_at(offset, bytes)
    }
}

struct Predecessor {
    bytes: Vec<u8>,
    root: u64,
    addresses: AddressMap,
    records: Vec<u8>,
    props: ObjectHeaderPrefix,
    read_bytes: u64,
    chunks: Vec<core::ops::Range<usize>>,
}

impl Predecessor {
    fn new(flags: HeaderFlags, times: bool, phase_change: bool, chunks: usize) -> Self {
        let base = 4_096;
        let root = 8_192;
        let flags = flags | HeaderFlags::CHUNK_SIZE_WIDTH;
        let flags = if phase_change {
            flags | HeaderFlags::STORES_ATTRIBUTE_PHASE_CHANGE
        } else {
            flags
        };
        let flags = if times {
            flags | HeaderFlags::STORES_TIMES
        } else {
            flags
        };
        let info = Message::new(
            WireType::FILE_SPACE_INFO,
            &info_bytes::version_0(
                Widths::EIGHT,
                info_bytes::ALL_PERSIST,
                1,
                &[u64::MAX; info_bytes::VERSION_0_MANAGERS],
            ),
        )
        .with_flags(WireFlags::FORBID_SHARING)
        .with_creation_order(7);
        let unrelated = Message::new(WireType::UNKNOWN, &[0xA5; 13])
            .with_flags(WireFlags::MARK_IF_UNKNOWN)
            .with_creation_order(11);
        let mut records = v2::message_records(&[info.clone(), unrelated.clone()], flags);
        let mut pieces = Vec::new();
        let mut at = 131_072;
        let nil = Message::nil(60_000);
        let mut header = Header::new()
            .flags(flags)
            .message(info.clone())
            .message(nil.clone())
            .message(unrelated.clone());
        if times {
            header = header.timestamps(Timestamps {
                access: 1,
                modification: 2,
                change: 3,
                birth: 4,
            });
        }
        for _ in 1..chunks {
            let piece =
                v2::continuation_chunk(&[nil.clone(), info.clone(), unrelated.clone()], flags);
            header = header.continuation(at - base, &piece, Widths::EIGHT);
            records.extend_from_slice(&v2::message_records(
                &[info.clone(), unrelated.clone()],
                flags,
            ));
            let end = at + piece.len();
            pieces.push((at, piece));
            at = end;
        }
        let header = header.build();
        let parsed = ParsedObjectHeaderPrefix::parse_prefix(&header).unwrap();
        let props = parsed.prefix();
        let read_bytes = u64::try_from(
            OBJECT_HEADER_PREFIX_MAX_LEN
                + header.len()
                + pieces.iter().map(|(_, bytes)| bytes.len()).sum::<usize>(),
        )
        .unwrap();
        let mut bytes = vec![0; at.max(root + header.len())];
        bytes[root..root + header.len()].copy_from_slice(&header);
        let mut chunk_ranges = Vec::with_capacity(chunks);
        chunk_ranges.push(root..root + header.len());
        for (at, piece) in pieces {
            chunk_ranges.push(at..at + piece.len());
            bytes[at..at + piece.len()].copy_from_slice(&piece);
        }
        Self {
            bytes,
            root: u64::try_from(root).unwrap(),
            addresses: AddressMap::from_effective_base(BaseAddress::new(
                u64::try_from(base).unwrap(),
            )),
            records,
            props,
            read_bytes,
            chunks: chunk_ranges,
        }
    }
    fn opening_context(&mut self) -> FileContext {
        let block = superblock_bytes::Superblock::new(Widths::EIGHT)
            .base_address(4_096)
            .extension_address(self.root - 4_096)
            .eof_address(u64::try_from(self.bytes.len()).unwrap())
            .build();
        self.bytes[4_096..4_096 + block.len()].copy_from_slice(&block);
        FileContext::new(superblock::read(&self.bytes[..]).unwrap()).unwrap()
    }
}

struct CountedSource<'a> {
    inner: BytesSource<&'a [u8]>,
    calls: Cell<u64>,
    bytes: Cell<u64>,
}

impl<'a> CountedSource<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            inner: BytesSource::new(bytes),
            calls: Cell::new(0),
            bytes: Cell::new(0),
        }
    }
}

impl Source for CountedSource<'_> {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), FormatError> {
        self.calls.set(self.calls.get() + 1);
        self.bytes
            .set(self.bytes.get() + u64::try_from(bytes.len()).unwrap());
        self.inner.read_at(offset, bytes)
    }
}
