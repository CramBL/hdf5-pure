use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, FormatWidths, FractalHeapFreeSection, FractalHeapFreeSpaceManager,
    FractalHeapHeader, FractalHeapSectionClass, FreeSection, FreeSpaceManagerChecksumPolicy,
    FreeSpaceManagerHeader, FreeSpaceManagerHeaderContext, FreeSpaceManagerHeaderFrame,
    FreeSpaceManagerSectionListContext, FreeSpaceManagerSectionListView,
};
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::{fractal_heap, free_space};

#[rstest]
#[case::incomplete_records_with_invalid_class(
    &[1, 100, 0, 16, 0, 0, 2, 101, 0, 32, 0, 3, 48, 0],
    &[section(16, 100)]
)]
#[case::incomplete_prefix_with_zero_count(
    &[1, 100, 0, 16, 0, 0, 1, 101, 0, 32, 0, 1, 0, 102],
    &[section(16, 100), section(32, 101)]
)]
fn file_sections_require_a_complete_group(
    #[case] records: &[u8],
    #[case] visited_prefix: &[FreeSection],
) {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let (header, list) = free_space::raw_manager_two(128, 256, 3, 302, records);
    let header = FreeSpaceManagerHeader::parse(widths, &header).unwrap();
    let owner = StoredAddress::new(128);
    let error = FormatError::UnexpectedEof {
        expected: 22,
        available: 21,
    };
    assert_eq!(
        format::parse_section_info(widths, &list, owner, &header),
        Err(error.clone())
    );

    let mut visited = Vec::new();
    assert_eq!(
        format::visit_section_info(widths, &list, owner, &header, |section| visited
            .push(section)),
        Err(error)
    );
    assert_eq!(visited, visited_prefix);
}

#[rstest]
#[case::simple(0)]
#[case::small(1)]
#[case::large(2)]
fn parses_file_section_classes_with_unequal_widths(#[case] class: u8) {
    let widths = FormatWidths::from_sizes(8, 4).unwrap();
    let header =
        FreeSpaceManagerHeader::parse(widths, &free_space::four_byte_lengths_header()).unwrap();
    let mut list = free_space::four_byte_lengths_section_info();
    list[30] = class;
    let len = list.len();
    test_util::checksum::restamp(&mut list, 0, len);

    assert_eq!(
        format::parse_section_info(widths, &list, StoredAddress::new(627), &header),
        Ok(vec![section(3648, 1600)])
    );
}

#[rstest]
#[case::last_one_byte_count(255)]
#[case::first_two_byte_count(256)]
#[case::last_two_byte_count(65_535)]
#[case::first_three_byte_count(65_536)]
fn section_group_count_width_depends_on_total_section_count(#[case] count: u64) {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let records = (0..count)
        .map(|index| (2000 + 13 * index, if index < count / 2 { 7 } else { 8 }))
        .collect::<Vec<_>>();
    let (header, list) = free_space::raw_manager_eight(619, 701, &records);
    let sections = records
        .iter()
        .map(|&(addr, size)| section(addr, size))
        .collect::<Vec<_>>();
    let (written_header, written_list) = format::serialize_free_space_manager(
        widths,
        &sections,
        StoredAddress::new(619),
        StoredAddress::new(701),
        format::SECTION_CLASS_SIMPLE,
    )
    .unwrap();
    assert_eq!(written_header, header);
    assert_eq!(written_list, list);

    let header = FreeSpaceManagerHeader::parse(widths, &header).unwrap();
    assert_eq!(
        format::parse_section_info(widths, &list, StoredAddress::new(619), &header),
        Ok(sections)
    );
}

#[test]
fn a_section_size_sum_above_u64_retains_the_complete_sum() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let (header, mut list) = free_space::raw_manager_eight(619, 701, &[(16, 7), (32, 7), (48, 7)]);
    let header = FreeSpaceManagerHeader::parse(widths, &header).unwrap();
    let size = u64::try_from(i64::MAX).unwrap();
    test_util::bytes::set_slice_at(&mut list, 14, &size.to_le_bytes());
    let len = list.len();
    test_util::checksum::restamp(&mut list, 0, len);

    let mut visited = Vec::new();
    assert_eq!(
        format::visit_section_info(widths, &list, StoredAddress::new(619), &header, |section| {
            visited.push(section)
        }),
        Err(FormatError::InvalidFreeSpaceSectionSizeSum {
            expected: 21,
            actual: Box::new(3 * u128::from(size)),
        })
    );
    assert_eq!(
        visited,
        [section(16, size), section(32, size), section(48, size)]
    );
}

fn section(addr: u64, size: u64) -> FreeSection {
    FreeSection {
        addr: StoredAddress::new(addr),
        size,
    }
}

#[rstest]
#[case::simple(0, 0)]
#[case::small(1, 5)]
#[case::large(2, 9)]
fn prepared_manager_blocks_match_independent_bytes(#[case] class: u8, #[case] padding: usize) {
    let widths = FormatWidths::from_sizes(4, 2).unwrap();
    let plan = format::write::FreeSpaceManager::new(
        widths,
        vec![section(0x10200, 8), section(0x20000, 3), section(0xFF00, 8)],
        class,
    )
    .unwrap();
    assert_eq!(
        plan.sections().collect::<Vec<_>>(),
        [section(0x20000, 3), section(0xFF00, 8), section(0x10200, 8)]
    );

    assert_eq!(plan.section_count(), 3);

    let mut expected_list = vec![
        0x46, 0x53, 0x53, 0x45, 0, 0x20, 0x03, 0, 0, 1, 3, 0, 0, 0, 2, 0, class, 2, 8, 0, 0, 0xFF,
        0, 0, class, 0, 2, 1, 0, class,
    ];
    let required = expected_list.len() + 4;
    expected_list.resize(expected_list.len() + padding, 0);
    test_util::checksum::append(&mut expected_list);
    let allocation = u16::try_from(expected_list.len()).unwrap();
    let mut expected_header = vec![
        0x46, 0x53, 0x48, 0x44, 0, 1, 19, 0, 3, 0, 3, 0, 0, 0, 3, 0, 80, 0, 120, 0, 31, 0, 0xFD,
        0xFF, 0x80, 0, 1, 0,
    ];
    expected_header.extend_from_slice(&allocation.to_le_bytes());
    expected_header.extend_from_slice(&allocation.to_le_bytes());
    test_util::checksum::append(&mut expected_header);
    assert_eq!(plan.header_len(), expected_header.len());
    assert_eq!(plan.section_list_len(), required);

    let header_address = StoredAddress::new(0x320);
    let section_list_address = StoredAddress::new(0x1_0080);
    let placed = plan
        .place(
            header_address,
            section_list_address,
            Some(u64::from(allocation)),
        )
        .unwrap();
    let header = placed.header();
    let list = placed.section_list();

    let mut header_output = vec![0xA5; header.encoded_size() + 7];
    assert_eq!(
        header.write_into(&mut header_output).unwrap(),
        expected_header.len()
    );
    assert_eq!(&header_output[..header.encoded_size()], &expected_header);
    assert_eq!(&header_output[header.encoded_size()..], &[0xA5; 7]);

    let mut list_output = vec![0x5A; list.encoded_size() + 5];
    assert_eq!(
        list.write_into(&mut list_output).unwrap(),
        expected_list.len()
    );
    assert_eq!(&list_output[..list.encoded_size()], &expected_list);
    assert_eq!(&list_output[list.encoded_size()..], &[0x5A; 5]);
}

#[test]
fn short_manager_block_outputs_stay_unchanged() {
    let widths = FormatWidths::from_sizes(2, 4).unwrap();
    let plan = format::write::FreeSpaceManager::new(widths, vec![section(0x200, 5)], 0).unwrap();
    let placed = plan
        .place(
            StoredAddress::new(0x100),
            StoredAddress::new(0x500),
            Some(32),
        )
        .unwrap();
    let header = placed.header();
    let list = placed.section_list();
    let check = |length, write: &dyn Fn(&mut [u8]) -> Result<usize, FormatError>| {
        for available in 0..length {
            let mut output = vec![0xA5; length];
            assert_eq!(
                write(&mut output[..available]),
                Err(FormatError::UnexpectedEof {
                    expected: length,
                    available,
                })
            );
            assert_eq!(output, vec![0xA5; length]);
        }
    };
    check(header.encoded_size(), &|output| header.write_into(output));
    check(list.encoded_size(), &|output| list.write_into(output));
}

#[rstest]
#[case::zero(
    section(0x280, 0), 0,
    FormatError::InvalidFreeSpaceSectionSize { size: 0, maximum: 0x7FFF }
)]
#[case::past_size_bin_limit(
    section(0x280, 0x8000), 0,
    FormatError::InvalidFreeSpaceSectionSize { size: 0x8000, maximum: 0x7FFF }
)]
#[case::unsupported_class(
    section(0x280, 64), 3,
    FormatError::UnsupportedSerializedSectionClass { client_id: 1, class_id: 3 }
)]
#[case::address_outside_width(
    section(0x1_0000, 64), 0,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::undefined_address(
    section(0xFFFF, 64), 0,
    FormatError::DefinedAddressIsUndefined { address: 0xFFFF, offset_size: 2 }
)]
fn manager_preparation_rejects_invalid_fields(
    #[case] second: FreeSection,
    #[case] class: u8,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    assert_eq!(
        format::write::FreeSpaceManager::new(widths, vec![section(0x200, 80), second], class)
            .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::undefined_header_address(
    0xFFFF, 0x100,
    FormatError::DefinedAddressIsUndefined { address: 0xFFFF, offset_size: 2 }
)]
#[case::undefined_section_list_address(
    0x100, 0xFFFF,
    FormatError::DefinedAddressIsUndefined { address: 0xFFFF, offset_size: 2 }
)]
#[case::section_list_address_outside_width(
    0x100, 0x1_0000,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
fn nonempty_manager_placement_rejects_invalid_block_addresses(
    #[case] header: u64,
    #[case] list: u64,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths::from_sizes(2, 2).unwrap();
    let plan = format::write::FreeSpaceManager::new(widths, vec![section(0x200, 5)], 0).unwrap();
    assert_eq!(
        plan.place(StoredAddress::new(header), StoredAddress::new(list), None)
            .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::larger_than_a_slice(
    isize::MAX as u64 + 1,
    FormatError::ValueTooLargeForPlatform {
        value: isize::MAX as u64 + 1,
        target: "slice length",
    }
)]
#[cfg(target_pointer_width = "32")]
#[case::larger_than_usize(
    u64::from(u32::MAX) + 1,
    FormatError::ValueTooLargeForPlatform {
        value: u64::from(u32::MAX) + 1,
        target: "usize",
    }
)]
fn manager_placement_rejects_unrepresentable_allocations(
    #[case] allocated: u64,
    #[case] expected: FormatError,
) {
    let widths = FormatWidths::from_sizes(4, 8).unwrap();
    let plan = format::write::FreeSpaceManager::new(widths, vec![section(0x200, 5)], 0).unwrap();
    assert_eq!(
        plan.place(
            StoredAddress::new(0x100),
            StoredAddress::new(0x500),
            Some(allocated),
        )
        .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::two_byte(FormatWidths::from_sizes(2, 2).unwrap(), free_space::two_byte_widths_header())]
#[case::four_byte(FormatWidths::from_sizes(4, 4).unwrap(), free_space::four_byte_widths_header())]
#[case::mixed(FormatWidths::from_sizes(8, 4).unwrap(), free_space::four_byte_lengths_header())]
#[case::eight_byte(FormatWidths::from_sizes(8, 8).unwrap(), free_space::single_section_header())]
fn header_decode_prefix_consumes_header_and_checksum_and_ignores_trailing_bytes(
    #[case] widths: FormatWidths,
    #[case] header_bytes: Vec<u8>,
) {
    let context = FreeSpaceManagerHeaderContext::new(
        widths,
        FreeSpaceManagerChecksumPolicy::FeatureControlled,
    );
    let exact = FreeSpaceManagerHeaderFrame::decode_frame(&header_bytes, context).unwrap();

    let mut extended = header_bytes.clone();
    extended.extend_from_slice(&[0xDE, 0xAD, 0xBE]);
    let parsed = FreeSpaceManagerHeaderFrame::decode_prefix(&extended, context).unwrap();
    assert_eq!(parsed.consumed(), header_bytes.len());
    assert_eq!(parsed.into_value(), exact);
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_frame(&extended, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: header_bytes.len(),
            frame_len: extended.len(),
        }
    );
}

#[test]
fn header_decode_rejects_short_input_bad_signature_and_unsupported_version() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let context =
        FreeSpaceManagerHeaderContext::new(widths, FreeSpaceManagerChecksumPolicy::Required);
    let header_bytes = free_space::single_section_header();

    let short = &header_bytes[..header_bytes.len() - 1];
    let short_error = FormatError::UnexpectedEof {
        expected: header_bytes.len(),
        available: short.len(),
    };
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_prefix(short, context).unwrap_err(),
        short_error
    );
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_frame(short, context).unwrap_err(),
        short_error
    );

    let mut bad_sig = header_bytes.clone();
    bad_sig[0] = b'X';
    let sig_error = FormatError::InvalidFreeSpaceManager(
        r#"the header signature is b"XSHD", not b"FSHD""#.into(),
    );
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_prefix(&bad_sig, context).unwrap_err(),
        sig_error
    );
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_frame(&bad_sig, context).unwrap_err(),
        sig_error
    );

    let mut bad_ver = header_bytes;
    bad_ver[4] = 1;
    let len = bad_ver.len();
    test_util::checksum::restamp(&mut bad_ver, 0, len);
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_prefix(&bad_ver, context).unwrap_err(),
        FormatError::UnsupportedVersion(1)
    );
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_frame(&bad_ver, context).unwrap_err(),
        FormatError::UnsupportedVersion(1)
    );
}

#[test]
fn header_decode_enforces_checksum_policy() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut bytes = free_space::single_section_header();
    let checksum_at = bytes.len() - 4;
    let computed = format::jenkins_lookup3(&bytes[..checksum_at]);
    bytes[checksum_at] ^= 1;
    let mismatch = FormatError::ChecksumMismatch {
        expected: computed ^ 1,
        computed,
    };

    let required =
        FreeSpaceManagerHeaderContext::new(widths, FreeSpaceManagerChecksumPolicy::Required);
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_prefix(&bytes, required).unwrap_err(),
        mismatch
    );
    assert_eq!(
        FreeSpaceManagerHeaderFrame::decode_frame(&bytes, required).unwrap_err(),
        mismatch
    );

    let feature_controlled =
        required.with_checksum_policy(FreeSpaceManagerChecksumPolicy::FeatureControlled);
    #[cfg(feature = "checksum")]
    {
        assert_eq!(
            FreeSpaceManagerHeaderFrame::decode_prefix(&bytes, feature_controlled).unwrap_err(),
            mismatch
        );
        assert_eq!(
            FreeSpaceManagerHeaderFrame::decode_frame(&bytes, feature_controlled).unwrap_err(),
            mismatch
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        let parsed =
            FreeSpaceManagerHeaderFrame::decode_prefix(&bytes, feature_controlled).unwrap();
        assert_eq!(parsed.consumed(), bytes.len());
        assert_eq!(
            FreeSpaceManagerHeaderFrame::decode_frame(&bytes, feature_controlled).unwrap(),
            parsed.into_value()
        );
    }
}

#[rstest]
#[case::owner_exceeds_width(
    FormatWidths::from_sizes(2, 2).unwrap(),
    StoredAddress::new(0x1_0000),
    35,
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::owner_undefined(
    FormatWidths::from_sizes(4, 4).unwrap(),
    StoredAddress::new(0xFFFF_FFFF),
    35,
    FormatError::InvalidFreeSpaceManager("the section list's expected header address is undefined".into())
)]
#[case::used_shorter_than_prefix_and_checksum(
    FormatWidths::from_sizes(8, 8).unwrap(),
    StoredAddress::new(619),
    16,
    FormatError::InvalidFreeSpaceManager(
        "the section list uses 16 bytes, fewer than its 17-byte prefix and checksum".into()
    )
)]
fn section_list_context_rejects_invalid_owner_or_short_used_length(
    #[case] widths: FormatWidths,
    #[case] owner: StoredAddress,
    #[case] used_len: u64,
    #[case] expected: FormatError,
) {
    assert_eq!(
        FreeSpaceManagerSectionListContext::new(
            widths,
            owner,
            used_len,
            FreeSpaceManagerChecksumPolicy::FeatureControlled,
        )
        .unwrap_err(),
        expected
    );
}

#[rstest]
#[case::two_byte(
    FormatWidths::from_sizes(2, 2).unwrap(),
    StoredAddress::new(0x01E5),
    free_space::two_byte_widths_section_info()
)]
#[case::four_byte(
    FormatWidths::from_sizes(4, 4).unwrap(),
    StoredAddress::new(0x0217),
    free_space::four_byte_widths_section_info()
)]
#[case::mixed(
    FormatWidths::from_sizes(8, 4).unwrap(),
    StoredAddress::new(0x0273),
    free_space::four_byte_lengths_section_info()
)]
#[case::eight_byte(
    FormatWidths::from_sizes(8, 8).unwrap(),
    StoredAddress::new(619),
    free_space::single_section_info()
)]
fn section_list_decode_frame_enforces_exact_used_span_and_returns_record_slice(
    #[case] widths: FormatWidths,
    #[case] owner: StoredAddress,
    #[case] list_bytes: Vec<u8>,
) {
    let context = FreeSpaceManagerSectionListContext::new(
        widths,
        owner,
        list_bytes.len() as u64,
        FreeSpaceManagerChecksumPolicy::Required,
    )
    .unwrap();
    let view = FreeSpaceManagerSectionListView::decode_frame(&list_bytes, context).unwrap();
    let prefix_len = context.prefix_len();
    assert_eq!(
        view.records(),
        &list_bytes[prefix_len..list_bytes.len() - 4]
    );
    assert_eq!(view.records().as_ptr(), list_bytes[prefix_len..].as_ptr());

    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&list_bytes[..list_bytes.len() - 1], context)
            .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: list_bytes.len(),
            available: list_bytes.len() - 1,
        }
    );

    let mut with_reserved = list_bytes.clone();
    with_reserved.extend([0xFF; 16]);
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&with_reserved, context).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: list_bytes.len(),
            frame_len: with_reserved.len(),
        }
    );
}

#[test]
fn section_list_decode_frame_rejects_bad_signature_version_and_owner() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let list_bytes = free_space::single_section_info();
    let context = FreeSpaceManagerSectionListContext::new(
        widths,
        StoredAddress::new(619),
        list_bytes.len() as u64,
        FreeSpaceManagerChecksumPolicy::Required,
    )
    .unwrap();

    let mut bad_sig = list_bytes.clone();
    bad_sig[0] = b'X';
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bad_sig, context).unwrap_err(),
        FormatError::InvalidFreeSpaceManager(
            r#"the section list signature is b"XSSE", not b"FSSE""#.into()
        )
    );

    let mut bad_ver = list_bytes.clone();
    bad_ver[4] = 1;
    let len = bad_ver.len();
    test_util::checksum::restamp(&mut bad_ver, 0, len);
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bad_ver, context).unwrap_err(),
        FormatError::UnsupportedVersion(1)
    );

    let mut bad_owner = list_bytes;
    test_util::bytes::set_slice_at(&mut bad_owner, 5, &736u64.to_le_bytes());
    let len = bad_owner.len();
    test_util::checksum::restamp(&mut bad_owner, 0, len);
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bad_owner, context).unwrap_err(),
        FormatError::InvalidFreeSpaceManager(
            "the section list belongs to the header at 736, not to the header at 619".into()
        )
    );
}

#[test]
fn section_list_decode_frame_enforces_checksum_policy() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let mut bytes = free_space::single_section_info();
    let checksum_at = bytes.len() - 4;
    let computed = format::jenkins_lookup3(&bytes[..checksum_at]);
    bytes[checksum_at] ^= 1;
    let mismatch = FormatError::ChecksumMismatch {
        expected: computed ^ 1,
        computed,
    };

    let required = FreeSpaceManagerSectionListContext::new(
        widths,
        StoredAddress::new(619),
        bytes.len() as u64,
        FreeSpaceManagerChecksumPolicy::Required,
    )
    .unwrap();
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bytes, required).unwrap_err(),
        mismatch
    );

    let feature_controlled =
        required.with_checksum_policy(FreeSpaceManagerChecksumPolicy::FeatureControlled);
    #[cfg(feature = "checksum")]
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bytes, feature_controlled).unwrap_err(),
        mismatch
    );
    #[cfg(not(feature = "checksum"))]
    assert_eq!(
        FreeSpaceManagerSectionListView::decode_frame(&bytes, feature_controlled)
            .unwrap()
            .records(),
        &bytes[feature_controlled.prefix_len()..checksum_at]
    );
}

#[test]
fn typed_file_and_heap_interpreters_consume_decoded_frames() {
    let widths = FormatWidths::from_sizes(8, 8).unwrap();

    let file_frame = FreeSpaceManagerHeaderFrame::decode_frame(
        &free_space::oversized_section_list_header(),
        FreeSpaceManagerHeaderContext::new(widths, FreeSpaceManagerChecksumPolicy::Required),
    )
    .unwrap();
    let file_header = FreeSpaceManagerHeader::from_frame(&file_frame).unwrap();
    let mut oversized_list = free_space::oversized_section_list();
    oversized_list[185] = 0xD0;
    let len = oversized_list.len();
    test_util::checksum::restamp(&mut oversized_list, 0, len);
    let file_sections = format::parse_section_info(
        widths,
        &oversized_list,
        StoredAddress::new(48),
        &file_header,
    )
    .unwrap();
    assert_eq!(file_sections.len(), 10);

    let heap =
        FractalHeapHeader::decode_frame(&fractal_heap::dense_link_free_space_header(), widths)
            .unwrap();
    let heap_frame = FreeSpaceManagerHeaderFrame::decode_frame(
        &fractal_heap::dense_link_free_space_manager(),
        FreeSpaceManagerHeaderContext::new(widths, FreeSpaceManagerChecksumPolicy::Required),
    )
    .unwrap();
    let manager = FractalHeapFreeSpaceManager::from_frame(heap_frame, &heap).unwrap();
    let heap_list = fractal_heap::dense_link_free_space_sections();
    let list_context = FreeSpaceManagerSectionListContext::new(
        widths,
        StoredAddress::new(1403),
        manager.header().section_list_used(),
        FreeSpaceManagerChecksumPolicy::Required,
    )
    .unwrap();
    let list_view =
        FreeSpaceManagerSectionListView::decode_frame(&heap_list, list_context).unwrap();
    let space = manager.decode_section_list(list_view).unwrap();
    assert_eq!((space.total_sections(), space.total_space()), (10, 10_933));
    assert_eq!(space.sections().len(), 7);
    let FractalHeapFreeSection::FirstRow { indirect, .. } = space.sections()[4] else {
        panic!("expected a first-row section");
    };
    let row = manager.row_section(indirect, 3).unwrap();
    assert_eq!(row.class(), FractalHeapSectionClass::NormalRow);
    assert_eq!((row.offset(), row.size(), row.blocks()), (8192, 2027, 4));
}
