//! Object header parsing, object classification, and reference-count observation.

use alloc::vec::Vec;

use hdf5_pure_core::__private::{FileRange, ReadAt};
use hdf5_pure_core::PhysicalAddress;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::HeaderMessage;
pub use hdf5_pure_format::__private::MessageFilter;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_format::__private::ObjectClass;
pub use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderChunk;
use hdf5_pure_format::__private::ObjectReferenceCount;
use hdf5_pure_format::__private::ObjectReferenceCountField;
use hdf5_pure_format::__private::ObjectReferenceCountObserver;
pub(crate) use hdf5_pure_format::__private::object_header::{
    parse, parse_filtered, parse_from_source, parse_from_source_filtered,
    parse_from_source_with_chunk_observer, parse_with_base,
};

use crate::access_mode::AccessMode;
use crate::address::ImageFormat;
use crate::error::FormatError;

/// A reference-count classification and an independently checked optional header allocation.
///
/// The count classification is preserved when complete allocation geometry cannot be established.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CountObservation {
    count: ObjectReferenceCount,
    allocation: Option<HeaderCountAllocation>,
}

impl CountObservation {
    /// Reads reference-count and allocation summaries through one complete object-header parse.
    ///
    /// Collects declared chunk ranges temporarily and retains only the count-containing allocation
    /// after checking their geometry. Requires the full parse and every count observation to
    /// succeed before returning either summary.
    ///
    /// # Errors
    ///
    /// Returns errors from [`crate::object_header::parse_from_source_with_chunk_observer`],
    /// [`ObjectReferenceCountObserver::observe`], or [`ObjectReferenceCountObserver::finish`].
    pub(crate) fn read(
        reader: &(impl ReadAt<PhysicalAddress> + ?Sized),
        access_mode: AccessMode,
        address: PhysicalAddress,
        format: ImageFormat,
    ) -> Result<Self, FormatError> {
        let observer = ObjectReferenceCountObserver::new(address);
        let mut observation_error = None;
        let mut allocations = Vec::new();
        let header = parse_from_source_with_chunk_observer(
            reader,
            access_mode,
            address,
            format.widths(),
            format.address_map().effective_base(),
            MessageFilter::Only(&mut |kind, _| {
                observer.observe_message_type(kind);
                false
            }),
            &mut |chunk| {
                allocations.push(chunk.allocation());
                if observation_error.is_none() {
                    observation_error = observer.observe(chunk).err();
                }
            },
        )?;
        if let Some(error) = observation_error {
            return Err(error);
        }
        let count = observer.finish(&header)?;
        let allocation = match count {
            ObjectReferenceCount::Version1(field) | ObjectReferenceCount::Version2(field) => {
                HeaderCountAllocation::from_declared_chunks(field, &mut allocations, reader.len())
            }
            ObjectReferenceCount::Ambiguous
            | ObjectReferenceCount::ImplicitOne
            | ObjectReferenceCount::Unsupported(_) => None,
        };
        Ok(Self { count, allocation })
    }

    /// Returns the reference-count classification and its independently checked optional
    /// allocation.
    pub(crate) fn into_parts(self) -> (ObjectReferenceCount, Option<HeaderCountAllocation>) {
        let Self { count, allocation } = self;
        (count, allocation)
    }
}

/// The checked physical allocation of the object-header chunk storing a reference-count field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeaderCountAllocation {
    range: FileRange,
}

impl HeaderCountAllocation {
    /// Checks that `allocations` are nonempty, within `eof`, and disjoint, and returns the chunk
    /// allocation matching `field.chunk()` when it contains `field.range()`.
    pub(crate) fn from_declared_chunks(
        field: ObjectReferenceCountField,
        allocations: &mut [FileRange],
        eof: u64,
    ) -> Option<Self> {
        allocations.sort_unstable_by_key(|range| range.start());
        if allocations
            .iter()
            .any(|range| range.length() == 0 || range.end() > PhysicalAddress::new(eof))
            || allocations.windows(2).any(|pair| pair[0].overlaps(pair[1]))
        {
            return None;
        }
        let index = allocations
            .binary_search_by_key(&field.chunk().start(), |range| range.start())
            .ok()?;
        let &range = allocations.get(index)?;
        (range == field.chunk() && range.contains(field.range())).then_some(Self { range })
    }

    /// Returns the complete physical allocation of the count-containing header chunk.
    pub(crate) fn range(self) -> FileRange {
        self.range
    }
}

/// Parses the object header at `address` through `reader`, applying `filter` and an optional
/// chunk `observer`.
///
/// When `observer` is `Some`, invokes it for each header chunk in traversal order before
/// returning the parsed [`ObjectHeader`].
///
/// # Errors
///
/// Returns the errors of [`crate::object_header::parse_from_source_with_chunk_observer`] when `observer`
/// is `Some`, and of [`crate::object_header::parse_from_source_filtered`] when `observer` is `None`.
pub(crate) fn read_observed(
    reader: &(impl ReadAt<PhysicalAddress> + ?Sized),
    access_mode: AccessMode,
    address: PhysicalAddress,
    format: ImageFormat,
    filter: MessageFilter<'_>,
    observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
) -> Result<ObjectHeader, FormatError> {
    let widths = format.widths();
    let base = format.address_map().effective_base();
    match observer {
        Some(observer) => parse_from_source_with_chunk_observer(
            reader,
            access_mode,
            address,
            widths,
            base,
            filter,
            observer,
        ),
        None => {
            parse_from_source_filtered(reader, access_mode, address.get(), widths, base, filter)
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::PhysicalAddress;
    #[cfg(feature = "std")]
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_format::__private::{
        ObjectHeaderChunk, ObjectHeaderVersion, ObjectReferenceCount, ObjectReferenceCountObserver,
    };
    use rstest::rstest;
    use test_util::image::Image;
    use test_util::object_header::Message;
    use test_util::object_header::MessageFlags as WireFlags;
    use test_util::object_header::MessageType as RecordType;
    use test_util::object_header::v1 as v1_bytes;
    use test_util::object_header::v2 as v2_bytes;
    use test_util::widths::Widths;

    use super::*;
    use crate::access_mode::AccessMode;
    use crate::address::{AddressMap, BaseAddress, BaseAddressExt, ImageFormat};
    use crate::convert::Narrow;
    use crate::error::FormatError;
    use crate::message_type::MessageType;
    #[cfg(feature = "std")]
    use crate::source::{BytesSource, ReadSeekSource, Source, SourceReader};
    use crate::width::FormatWidths;

    #[rstest]
    #[case::version_1(
        Version::One,
        [b"first___".as_slice(), b"nested__".as_slice(), b"second__".as_slice()],
        [0_u64, 256, 512, 384]
    )]
    #[case::version_2(
        Version::Two,
        [b"first___".as_slice(), b"second__".as_slice(), b"nested__".as_slice()],
        [0_u64, 256, 384, 512]
    )]
    fn sibling_and_nested_continuation_order_matches_across_read_paths(
        #[case] version: Version,
        #[case] expected_bodies: [&[u8]; 3],
        #[case] expected_chunk_starts: [u64; 4],
    ) {
        let image = nested_continuation_image(version);
        for path in ALL_PATHS {
            let mut starts = Vec::new();
            let header = path
                .read(
                    &image,
                    AccessMode::ReadOnly,
                    MessageFilter::All,
                    Some(&mut |chunk| starts.push(chunk.allocation().start().get())),
                )
                .unwrap();
            let bodies = header
                .messages
                .iter()
                .filter(|message| message.msg_type == MessageType::DATATYPE)
                .map(|message| message.data.as_slice())
                .collect::<Vec<_>>();
            assert_eq!(bodies, expected_bodies, "{version:?} {path:?}");
            assert_eq!(starts, expected_chunk_starts, "{version:?} {path:?}");
        }
    }

    #[rstest]
    #[case::version_1(Version::One)]
    #[case::version_2(Version::Two)]
    fn continuation_cycles_are_rejected_across_read_paths(#[case] version: Version) {
        let image = cyclic_continuation_image(version);
        for path in ALL_PATHS {
            assert_eq!(
                path.read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
                    .unwrap_err(),
                FormatError::NestingDepthExceeded,
                "{version:?} {path:?}"
            );
        }
    }

    #[rstest]
    #[case::version_1(Version::One, 256 + 40)]
    #[case::version_2(Version::Two, 256 + 40)]
    fn truncated_continuations_return_identical_eof_across_read_paths(
        #[case] version: Version,
        #[case] expected_end: u64,
    ) {
        let mut image = nested_continuation_image(version);
        image.truncate(260);
        let expected_err = Path::Buffered
            .read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
            .unwrap_err();
        let FormatError::UnexpectedSourceEof {
            expected,
            available,
        } = expected_err
        else {
            panic!("expected UnexpectedSourceEof, got {expected_err:?}");
        };
        assert_eq!(available, 260);
        assert_eq!(expected, expected_end);
        for path in [Path::ResidentReader, Path::ExternalReader] {
            assert_eq!(
                path.read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
                    .unwrap_err(),
                expected_err,
                "{version:?} {path:?}"
            );
        }
    }

    #[rstest]
    #[case::version_1(Version::One)]
    #[case::version_2(Version::Two)]
    fn access_mode_controls_unknown_message_rejection_in_continuations_across_paths(
        #[case] version: Version,
    ) {
        let unknown = Message::new(RecordType::UNKNOWN, &[0u8; 8])
            .with_flags(WireFlags::FAIL_IF_UNKNOWN_AND_OPEN_FOR_WRITE);
        let image = single_continuation_image(version, unknown);
        for path in ALL_PATHS {
            let read_only = path
                .read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
                .unwrap();
            assert_eq!(
                read_only.messages.len(),
                match version {
                    Version::One => 2,
                    Version::Two => 1,
                }
            );
            assert_eq!(
                path.read(&image, AccessMode::ReadWrite, MessageFilter::All, None)
                    .unwrap_err(),
                FormatError::UnsupportedMessage(RecordType::UNKNOWN.0),
                "{version:?} {path:?}"
            );
        }
    }

    #[cfg(feature = "checksum")]
    #[rstest]
    #[case::root_chunk(false)]
    #[case::continuation_chunk(true)]
    fn corrupt_v2_checksum_is_rejected_across_read_paths(#[case] corrupt_continuation: bool) {
        let mut image = single_continuation_image(
            Version::Two,
            Message::new(RecordType::DATATYPE, b"payload!"),
        );
        if corrupt_continuation {
            let last = image.len() - 1;
            image[last] ^= 0xFF;
        } else {
            let root = v2_bytes::Header::new()
                .continuation(256, &[0u8; 24], Widths::EIGHT)
                .build();
            image[root.len() - 1] ^= 0xFF;
        }
        let first_err = Path::Buffered
            .read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
            .unwrap_err();
        let FormatError::ChecksumMismatch { expected, computed } = first_err else {
            panic!("expected ChecksumMismatch, got {first_err:?}");
        };
        assert_eq!(expected, computed ^ 0xFF00_0000);
        for path in [Path::ResidentReader, Path::ExternalReader] {
            assert_eq!(
                path.read(&image, AccessMode::ReadOnly, MessageFilter::All, None)
                    .unwrap_err(),
                first_err,
                "{path:?}"
            );
        }
    }

    #[rstest]
    #[case::version_1(Version::One)]
    #[case::version_2(Version::Two)]
    fn filtered_retention_and_reference_count_observation_match_across_paths(
        #[case] version: Version,
    ) {
        let image = match version {
            Version::One => {
                let cont =
                    v1_bytes::message_record(&Message::new(RecordType::DATATYPE, b"kept____"));
                let root = v1_bytes::Header::new()
                    .reference_count(5)
                    .message(Message::new(RecordType::DATASPACE, &[1; 8]))
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                let mut image = Image::starting_with(&root);
                image.place(256, &cont);
                image.build()
            }
            Version::Two => {
                let cont = v2_bytes::continuation_chunk(
                    &[
                        Message::new(RecordType::DATATYPE, b"kept____"),
                        Message::reference_count(5),
                    ],
                    v2_bytes::HeaderFlags::default(),
                );
                let root = v2_bytes::Header::new()
                    .message(Message::new(RecordType::DATASPACE, &[1; 8]))
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                let mut image = Image::starting_with(&root);
                image.place(256, &cont);
                image.build()
            }
        };

        let mut results = Vec::new();
        for path in ALL_PATHS {
            let observer = ObjectReferenceCountObserver::new(PhysicalAddress::new(0));
            let mut observation_error = None;
            let mut allocations: Vec<FileRange> = Vec::new();
            let header = path
                .read(
                    &image,
                    AccessMode::ReadWrite,
                    MessageFilter::Only(&mut |kind, _| {
                        observer.observe_message_type(kind);
                        kind == MessageType::DATATYPE
                    }),
                    Some(&mut |chunk| {
                        allocations.push(chunk.allocation());
                        if observation_error.is_none() {
                            observation_error = observer.observe(chunk).err();
                        }
                    }),
                )
                .unwrap();
            assert_eq!(observation_error, None);
            let count = observer.finish(&header).unwrap();
            let expected_version = match version {
                Version::One => ObjectHeaderVersion::One,
                Version::Two => ObjectHeaderVersion::Two,
            };
            assert_eq!(header.version, expected_version);
            assert_eq!(header.messages.len(), 1);
            assert_eq!(header.messages[0].data, b"kept____");
            match (version, count) {
                (Version::One, ObjectReferenceCount::Version1(field))
                | (Version::Two, ObjectReferenceCount::Version2(field)) => {
                    assert_eq!(field.value(), 5);
                }
                other => panic!("unexpected reference count observation: {other:?}"),
            }
            results.push((allocations, count));
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[0], results[2]);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::version_1(Version::One)]
    #[case::version_2(Version::Two)]
    fn a_header_read_through_a_source_matches_the_buffered_parse(#[case] version: Version) {
        let data = header_with_continuation(version);
        let buffered = parse(&data, AccessMode::ReadOnly, 0, crate::file_writer::WIDTHS).unwrap();
        let memory = parse_through(&BytesSource::new(&data)).unwrap();
        let seek = parse_through(&ReadSeekSource::new(std::io::Cursor::new(data.clone())).unwrap())
            .unwrap();

        let expected_prefix = match version {
            Version::One => None,
            Version::Two => Some(ObjectHeaderPrefix::PLAIN),
        };
        let expected = vec![
            (MessageType::DATASPACE, DATASPACE_BODY.to_vec()),
            (MessageType::DATATYPE, DATATYPE_BODY.to_vec()),
        ];
        for (path, header) in [("buffered", buffered), ("memory", memory), ("seek", seek)] {
            assert_eq!(header.prefix, expected_prefix, "{version:?} {path}");
            let messages = header
                .messages
                .into_iter()
                .filter(|message| message.msg_type != MessageType::OBJECT_HEADER_CONTINUATION)
                .map(|message| (message.msg_type, message.data))
                .collect::<Vec<_>>();
            assert_eq!(messages, expected, "{version:?} {path}");
        }
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::message_overrunning_chunk_0(Truncation::MessageOverrunningChunk0, 40, 32)]
    #[case::partial_prefix_in_a_continuation(Truncation::PartialPrefixInContinuation, 24, 17)]
    fn a_truncated_header_read_through_a_source_returns_unexpected_eof(
        #[values(Backend::Memory, Backend::Seek)] backend: Backend,
        #[case] truncation: Truncation,
        #[case] expected: usize,
        #[case] available: usize,
    ) {
        assert_eq!(
            backend.parse(truncated_header(truncation)).unwrap_err(),
            FormatError::UnexpectedEof {
                expected,
                available
            }
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    fn version_2_sibling_continuation_blocks_are_read_in_the_order_the_header_refers_to_them(
        #[values(Backend::Buffered, Backend::Memory, Backend::Seek)] backend: Backend,
    ) {
        let first = v2_bytes::continuation_chunk(
            &[Message::new(RecordType::DATATYPE, b"first")],
            v2_bytes::HeaderFlags::default(),
        );
        let second = v2_bytes::continuation_chunk(
            &[Message::new(RecordType::DATATYPE, b"second")],
            v2_bytes::HeaderFlags::default(),
        );
        let mut image = Image::starting_with(
            &v2_bytes::Header::new()
                .continuation(CONTINUATION_OFFSET, &first, Widths::EIGHT)
                .continuation(SECOND_CONTINUATION_OFFSET, &second, Widths::EIGHT)
                .build(),
        );
        image.place(CONTINUATION_OFFSET, &first);
        image.place(SECOND_CONTINUATION_OFFSET, &second);

        let bodies = backend
            .parse(image.build())
            .unwrap()
            .messages
            .into_iter()
            .map(|message| message.data)
            .collect::<Vec<_>>();
        assert_eq!(bodies, [b"first".to_vec(), b"second".to_vec()]);
    }

    #[test]
    fn reference_count_observation_reads_v2_explicit_and_implicit_through_read_at() {
        let format = ImageFormat::new(
            FormatWidths::from_sizes(8, 8).unwrap(),
            AddressMap::from_effective_base(BaseAddress::ZERO),
        );
        let explicit = v2_bytes::Header::new()
            .message(Message::reference_count(3))
            .build();
        let (count, allocation) = CountObservation::read(
            explicit.as_slice(),
            AccessMode::ReadWrite,
            PhysicalAddress::new(0),
            format,
        )
        .unwrap()
        .into_parts();
        let ObjectReferenceCount::Version2(field) = count else {
            panic!("expected Version2 reference count, got {count:?}");
        };
        assert_eq!(field.value(), 3);
        assert_eq!(
            allocation.map(HeaderCountAllocation::range),
            Some(field.chunk())
        );

        let implicit = v2_bytes::Header::new().build();
        let (count, allocation) = CountObservation::read(
            implicit.as_slice(),
            AccessMode::ReadWrite,
            PhysicalAddress::new(0),
            format,
        )
        .unwrap()
        .into_parts();
        assert_eq!(count, ObjectReferenceCount::ImplicitOne);
        assert_eq!(allocation, None);
    }

    struct ExternalSlice<'a>(&'a [u8]);

    impl ReadAt<PhysicalAddress> for ExternalSlice<'_> {
        fn len(&self) -> u64 {
            ReadAt::<PhysicalAddress>::len(self.0)
        }

        fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            ReadAt::<PhysicalAddress>::read_into(self.0, address, buf)
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Version {
        One,
        Two,
    }

    #[derive(Clone, Copy, Debug)]
    enum Path {
        Buffered,
        ExternalReader,
        ResidentReader,
    }

    impl Path {
        fn read(
            self,
            data: &[u8],
            mode: AccessMode,
            filter: MessageFilter<'_>,
            observer: Option<&mut dyn FnMut(ObjectHeaderChunk<'_>)>,
        ) -> Result<ObjectHeader, FormatError> {
            let format = ImageFormat::new(
                crate::file_writer::WIDTHS,
                AddressMap::from_effective_base(BaseAddress::ZERO),
            );
            match self {
                Self::Buffered => match observer {
                    Some(observer) => parse_from_source_with_chunk_observer(
                        data,
                        mode,
                        PhysicalAddress::new(0),
                        crate::file_writer::WIDTHS,
                        BaseAddress::ZERO,
                        filter,
                        observer,
                    ),
                    None => parse_filtered(
                        data,
                        mode,
                        0,
                        crate::file_writer::WIDTHS,
                        BaseAddress::ZERO,
                        filter,
                    ),
                },
                Self::ExternalReader => read_observed(
                    &ExternalSlice(data),
                    mode,
                    PhysicalAddress::new(0),
                    format,
                    filter,
                    observer,
                ),
                Self::ResidentReader => read_observed(
                    data,
                    mode,
                    PhysicalAddress::new(0),
                    format,
                    filter,
                    observer,
                ),
            }
        }
    }

    #[cfg(feature = "std")]
    #[derive(Clone, Copy, Debug)]
    enum Backend {
        /// [`crate::object_header::parse`] over the whole file in a slice.
        Buffered,
        /// [`parse_through`] a [`BytesSource`].
        Memory,
        /// [`parse_through`] a [`ReadSeekSource`].
        Seek,
    }

    #[cfg(feature = "std")]
    impl Backend {
        fn parse(self, data: Vec<u8>) -> Result<ObjectHeader, FormatError> {
            match self {
                Backend::Buffered => {
                    parse(&data, AccessMode::ReadOnly, 0, crate::file_writer::WIDTHS)
                }
                Backend::Memory => parse_through(&BytesSource::new(&data)),
                Backend::Seek => {
                    parse_through(&ReadSeekSource::new(std::io::Cursor::new(data)).unwrap())
                }
            }
        }
    }

    #[cfg(feature = "std")]
    #[derive(Clone, Copy, Debug)]
    enum Truncation {
        MessageOverrunningChunk0,
        PartialPrefixInContinuation,
    }

    fn nested_continuation_image(version: Version) -> Vec<u8> {
        let first_msg = Message::new(RecordType::DATATYPE, b"first___");
        let second_msg = Message::new(RecordType::DATATYPE, b"second__");
        let nested_msg = Message::new(RecordType::DATATYPE, b"nested__");
        let (root, first, second, nested) = match version {
            Version::One => {
                let nested = v1_bytes::message_record(&nested_msg);
                let first = v1_bytes::message_records(&[
                    first_msg,
                    Message::continuation(512, nested.len().to_u64(), Widths::EIGHT),
                ]);
                let second = v1_bytes::message_record(&second_msg);
                let root = v1_bytes::Header::new()
                    .continuation(256, &first, Widths::EIGHT)
                    .continuation(384, &second, Widths::EIGHT)
                    .build();
                (root, first, second, nested)
            }
            Version::Two => {
                let flags = v2_bytes::HeaderFlags::default();
                let nested = v2_bytes::continuation_chunk(&[nested_msg], flags);
                let first = v2_bytes::continuation_chunk(
                    &[
                        first_msg,
                        Message::continuation(512, nested.len().to_u64(), Widths::EIGHT),
                    ],
                    flags,
                );
                let second = v2_bytes::continuation_chunk(&[second_msg], flags);
                let root = v2_bytes::Header::new()
                    .continuation(256, &first, Widths::EIGHT)
                    .continuation(384, &second, Widths::EIGHT)
                    .build();
                (root, first, second, nested)
            }
        };
        let mut image = Image::starting_with(&root);
        image.place(256, &first);
        image.place(384, &second);
        image.place(512, &nested);
        image.build()
    }

    fn cyclic_continuation_image(version: Version) -> Vec<u8> {
        let (root, cont) = match version {
            Version::One => {
                let cont = v1_bytes::message_record(&Message::continuation(256, 24, Widths::EIGHT));
                let root = v1_bytes::Header::new()
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                (root, cont)
            }
            Version::Two => {
                let flags = v2_bytes::HeaderFlags::default();
                let len = v2_bytes::continuation_chunk(
                    &[Message::continuation(256, 0, Widths::EIGHT)],
                    flags,
                )
                .len();
                let cont = v2_bytes::continuation_chunk(
                    &[Message::continuation(256, len.to_u64(), Widths::EIGHT)],
                    flags,
                );
                let root = v2_bytes::Header::new()
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                (root, cont)
            }
        };
        let mut image = Image::starting_with(&root);
        image.place(256, &cont);
        image.build()
    }

    fn single_continuation_image(version: Version, message: Message) -> Vec<u8> {
        let (root, cont) = match version {
            Version::One => {
                let cont = v1_bytes::message_record(&message);
                let root = v1_bytes::Header::new()
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                (root, cont)
            }
            Version::Two => {
                let cont =
                    v2_bytes::continuation_chunk(&[message], v2_bytes::HeaderFlags::default());
                let root = v2_bytes::Header::new()
                    .continuation(256, &cont, Widths::EIGHT)
                    .build();
                (root, cont)
            }
        };
        let mut image = Image::starting_with(&root);
        image.place(256, &cont);
        image.build()
    }

    #[cfg(feature = "std")]
    fn parse_through(source: &impl Source) -> Result<ObjectHeader, FormatError> {
        parse_from_source(
            &SourceReader::new(source),
            AccessMode::ReadOnly,
            0,
            crate::file_writer::WIDTHS,
            BaseAddress::ZERO,
        )
    }

    #[cfg(feature = "std")]
    fn truncated_header(truncation: Truncation) -> Vec<u8> {
        let mut continuation =
            v1_bytes::message_record(&Message::new(RecordType::DATATYPE, &DATATYPE_BODY));
        if matches!(truncation, Truncation::PartialPrefixInContinuation) {
            continuation.push(0);
        }
        let header =
            v1_bytes::Header::new().continuation(CONTINUATION_OFFSET, &continuation, Widths::EIGHT);
        let header = match truncation {
            Truncation::MessageOverrunningChunk0 => header.declared_data_size(16),
            Truncation::PartialPrefixInContinuation => header,
        };
        let mut image = Image::starting_with(&header.build());
        image.place(CONTINUATION_OFFSET, &continuation);
        image.build()
    }

    #[cfg(feature = "std")]
    fn header_with_continuation(version: Version) -> Vec<u8> {
        let dataspace = Message::new(RecordType::DATASPACE, &DATASPACE_BODY);
        let datatype = Message::new(RecordType::DATATYPE, &DATATYPE_BODY);
        let (header, continuation) = match version {
            Version::One => {
                let continuation = v1_bytes::message_record(&datatype);
                let header = v1_bytes::Header::new()
                    .message(dataspace)
                    .continuation(CONTINUATION_OFFSET, &continuation, Widths::EIGHT)
                    .build();
                (header, continuation)
            }
            Version::Two => {
                let continuation =
                    v2_bytes::continuation_chunk(&[datatype], v2_bytes::HeaderFlags::default());
                let header = v2_bytes::Header::new()
                    .message(dataspace)
                    .continuation(CONTINUATION_OFFSET, &continuation, Widths::EIGHT)
                    .build();
                (header, continuation)
            }
        };
        let mut image = Image::starting_with(&header);
        image.place(CONTINUATION_OFFSET, &continuation);
        image.build()
    }

    const ALL_PATHS: [Path; 3] = [Path::Buffered, Path::ResidentReader, Path::ExternalReader];
    #[cfg(feature = "std")]
    const CONTINUATION_OFFSET: usize = 256;
    #[cfg(feature = "std")]
    const SECOND_CONTINUATION_OFFSET: usize = 384;
    #[cfg(feature = "std")]
    const DATASPACE_BODY: [u8; 8] = [42, 0, 0, 0, 0, 0, 0, 0];
    #[cfg(feature = "std")]
    const DATATYPE_BODY: [u8; 8] = [0xBE, 0xEF, 0, 0, 0, 0, 0, 0];
}
