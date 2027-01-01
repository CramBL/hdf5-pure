//! Checked Link records for object headers.

use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SoftLink;
#[cfg(test)]
use hdf5_pure_format::__private::LinkMessage;
#[cfg(test)]
use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN;
use hdf5_pure_format::__private::write::{self, HeaderMessage, HeaderMessageV1};
use hdf5_pure_format::__private::{Encode as _, MessageFlags};

use crate::edit::object_header::HeaderRecordFormat;
use crate::error::Error;
use crate::error::FormatError;
use crate::object_path::PathComponentBuf;
use crate::type_builders::StagedSymbolicTarget;

/// An encoded Link record whose body fits the object-header message limit.
///
/// For a hard link, the target address occupies a checked byte range at the selected offset width.
/// Patching it preserves the record length, name, and link creation index.
#[derive(Debug)]
pub(in crate::edit) struct PreparedLinkRecord {
    record: Vec<u8>,
    target: Option<HardLinkTarget>,
    #[cfg(test)]
    prefix_len: usize,
}

impl PreparedLinkRecord {
    /// Encodes a hard link with a zero target after checking its message-body size.
    ///
    /// `creation_order` is the link's creation index. The caller supplies the object-header
    /// record layout separately. The target field occupies `offsets` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the encoded body exceeds
    /// [`crate::error::OBJECT_HEADER_MESSAGE_MAX`]. Returns [`Error::Format`] with
    /// [`FormatError::Internal`] if the header message has no target address range. Propagates
    /// errors from [`write::Link::hard`] and [owned message encoding].
    ///
    /// [owned message encoding]: hdf5_pure_format::__private::write::HeaderMessage::to_bytes
    pub(in crate::edit) fn hard(
        offsets: OffsetWidth,
        format: HeaderRecordFormat,
        name: &PathComponentBuf,
        creation_order: Option<u64>,
    ) -> Result<Self, Error> {
        let link = write::Link::hard(
            offsets,
            name.as_str(),
            RelativeAddress::ZERO,
            creation_order,
            CharacterSet::Ascii,
        )?;
        Self::encode(
            format,
            link,
            Some(offsets),
            "a new hard link message exceeds the object-header message size limit",
        )
    }

    pub(in crate::edit) fn symbolic(
        format: HeaderRecordFormat,
        name: &PathComponentBuf,
        target: &StagedSymbolicTarget,
        creation_order: Option<u64>,
    ) -> Result<Self, Error> {
        match target {
            StagedSymbolicTarget::External(target) => {
                Self::external(format, name, target, creation_order)
            }
            StagedSymbolicTarget::Soft(target) => Self::soft(format, name, target, creation_order),
        }
    }

    pub(in crate::edit) fn soft(
        format: HeaderRecordFormat,
        name: &PathComponentBuf,
        target: &SoftLink,
        creation_order: Option<u64>,
    ) -> Result<Self, Error> {
        let link = write::Link::soft_bytes(
            name.as_str(),
            target.as_bytes(),
            creation_order,
            CharacterSet::Ascii,
        )?;
        Self::encode(
            format,
            link,
            None,
            "a new soft link message exceeds the object-header message size limit",
        )
    }

    pub(in crate::edit) fn external(
        format: HeaderRecordFormat,
        name: &PathComponentBuf,
        target: &ExternalLink,
        creation_order: Option<u64>,
    ) -> Result<Self, Error> {
        let link = write::Link::external_bytes(
            name.as_str(),
            target.filename_bytes(),
            target.object_path_bytes(),
            creation_order,
            CharacterSet::Ascii,
        )?;
        Self::encode(
            format,
            link,
            None,
            "a new external link message exceeds the object-header message size limit",
        )
    }

    /// Writes a stored target address into the prepared record.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `address` exceeds the selected offset width,
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals the undefined marker, or
    /// [`FormatError::Internal`] if the record has no target address or its target range is
    /// outside the record. Preserves the record on a width error.
    pub(in crate::edit) fn patch_target(&mut self, address: RelativeAddress) -> Result<(), Error> {
        let HardLinkTarget { offsets, range } = self.target.as_ref().ok_or_else(|| {
            FormatError::Internal("a symbolic link record has no target address to patch".into())
        })?;
        let target = self.record.get_mut(range.clone()).ok_or_else(|| {
            FormatError::Internal("a prepared hard link target is outside its record".into())
        })?;
        hdf5_pure_format::__private::write_defined_stored_address_at(target, 0, address, *offsets)?;
        Ok(())
    }

    #[cfg_attr(
        not(all(test, feature = "std")),
        expect(dead_code, reason = "exercised by unit tests in this crate")
    )]
    pub(in crate::edit) fn is_hard(&self) -> bool {
        self.target.is_some()
    }

    /// Borrows the encoded name from the prepared record's message body.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the record is shorter than its prefix. Propagates
    /// errors from reading the encoded Link name.
    #[cfg(test)]
    pub(in crate::edit) fn name_bytes(&self) -> Result<&[u8], Error> {
        let body = self
            .record
            .get(self.prefix_len..)
            .ok_or_else(|| FormatError::Internal("a prepared link has no message body".into()))?;
        Ok(LinkMessage::name_bytes(body)?)
    }

    /// Returns the encoded record, including its object-header message prefix.
    pub(in crate::edit) fn as_bytes(&self) -> &[u8] {
        &self.record
    }

    fn encode(
        format: HeaderRecordFormat,
        link: write::Link<'_>,
        hard_offsets: Option<OffsetWidth>,
        oversized_message: &'static str,
    ) -> Result<Self, Error> {
        let map_size_err = |error| {
            if matches!(error, FormatError::ObjectHeaderMessageTooLarge { .. }) {
                Error::EditUnsupported(oversized_message)
            } else {
                error.into()
            }
        };
        let (record, target_range, _prefix_len) = match format {
            HeaderRecordFormat::V1 => {
                let message =
                    HeaderMessageV1::new(MessageFlags::NONE, link).map_err(map_size_err)?;
                let range = message.hard_link_address_range();
                (
                    message.to_bytes()?,
                    range,
                    #[cfg(test)]
                    OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN,
                    #[cfg(not(test))]
                    0usize,
                )
            }
            HeaderRecordFormat::V2(layout) => {
                let message = HeaderMessage::new(layout, MessageFlags::NONE, 0, link)
                    .map_err(map_size_err)?;
                let range = message.hard_link_address_range();
                (message.to_bytes()?, range, layout.prefix_len())
            }
        };
        let target = match hard_offsets {
            Some(offsets) => {
                let range = target_range.ok_or_else(|| {
                    FormatError::Internal("a prepared hard link has no target address".into())
                })?;
                Some(HardLinkTarget { offsets, range })
            }
            None => None,
        };
        Ok(Self {
            record,
            target,
            #[cfg(test)]
            prefix_len: _prefix_len,
        })
    }
}

#[derive(Debug)]
struct HardLinkTarget {
    offsets: OffsetWidth,
    range: Range<usize>,
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::__private as core_private;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::ExternalLink;
    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::MessageType;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_core::SoftLink;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_format::__private::GroupInfo;
    use hdf5_pure_format::__private::GroupLinkStorage;
    use hdf5_pure_format::__private::LinkInfoMessage;
    use hdf5_pure_format::__private::MessageFlags;
    use hdf5_pure_format::__private::MessageRecordLayout;
    use hdf5_pure_format::__private::OBJECT_HEADER_V1_MESSAGE_BODY_MAX;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_format::__private::OwnedLinkTarget;
    use hdf5_pure_metadata::__private::{AddressMap, ImageFormat};
    use rstest::rstest;
    use test_util::link_message::HardLink;
    use test_util::link_message::SymbolicLink;
    use test_util::object_header::Message;
    use test_util::object_header::MessageType as FixtureMessage;
    use test_util::object_header::v1;
    use test_util::object_header::v2;
    use test_util::object_header::v2::HeaderFlags;
    use test_util::widths::Widths;

    use super::PreparedLinkRecord;
    use crate::edit::group_links;
    use crate::edit::object_header::{HeaderRecordFormat, OhRegion, V1_MESSAGE_ALIGNMENT};
    use crate::error::Error;
    use crate::object_path::PathComponentBuf;
    use crate::source::{BytesSource, OpenedSource};

    #[rstest]
    #[case::two(OffsetWidth::Two, 65_534)]
    #[case::four(OffsetWidth::Four, 4_294_967_294)]
    #[case::eight(OffsetWidth::Eight, u64::MAX - 1)]
    fn prepared_hard_links_use_the_selected_target_width(
        #[case] offsets: OffsetWidth,
        #[case] address: u64,
        #[values(
            RecordFormatCase::V1,
            RecordFormatCase::V2Default,
            RecordFormatCase::V2Tracked
        )]
        format_case: RecordFormatCase,
    ) {
        let mut record = PreparedLinkRecord::hard(
            offsets,
            format_case.record_format(),
            &PathComponentBuf::new("target").unwrap(),
            Some(17),
        )
        .unwrap();
        assert!(record.is_hard());
        record.patch_target(RelativeAddress::new(address)).unwrap();
        let expected = HardLink::new("target", address)
            .creation_order(17)
            .build(Widths::new(usize::from(offsets.get()), 8));
        assert_eq!(record.as_bytes(), format_case.message_record(&expected));
        assert_eq!(record.name_bytes().unwrap(), b"target");
    }

    #[rstest]
    #[case::two_undefined(OffsetWidth::Two, 65_535, FormatError::DefinedAddressIsUndefined { address: 65_535, offset_size: 2 })]
    #[case::two_overflow(OffsetWidth::Two, 65_536, FormatError::AddressTooLarge { address: 65_536, offset_size: 2 })]
    #[case::four_undefined(OffsetWidth::Four, 4_294_967_295, FormatError::DefinedAddressIsUndefined { address: 4_294_967_295, offset_size: 4 })]
    #[case::four_overflow(OffsetWidth::Four, 4_294_967_296, FormatError::AddressTooLarge { address: 4_294_967_296, offset_size: 4 })]
    #[case::eight_undefined(OffsetWidth::Eight, u64::MAX, FormatError::DefinedAddressIsUndefined { address: u64::MAX, offset_size: 8 })]
    fn prepared_hard_links_preserve_records_on_unrepresentable_targets(
        #[case] offsets: OffsetWidth,
        #[case] address: u64,
        #[case] expected: FormatError,
    ) {
        let mut record = PreparedLinkRecord::hard(
            offsets,
            HeaderRecordFormat::V2(MessageRecordLayout::CREATION_ORDER_UNTRACKED),
            &PathComponentBuf::new("target").unwrap(),
            None,
        )
        .unwrap();
        let before = record.as_bytes().to_vec();
        let error = record
            .patch_target(RelativeAddress::new(address))
            .unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected Format, got {error:?}");
        };
        assert_eq!(actual, expected);
        assert_eq!(record.as_bytes(), before);
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_523, None, MAX_MESSAGE_BODY_LENGTH)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_515, Some(17), MAX_MESSAGE_BODY_LENGTH)]
    #[case::v1_untracked(RecordFormatCase::V1, 65_516, None, OBJECT_HEADER_V1_MESSAGE_BODY_MAX)]
    #[case::v1_tracked(
        RecordFormatCase::V1,
        65_508,
        Some(17),
        OBJECT_HEADER_V1_MESSAGE_BODY_MAX
    )]
    fn prepared_hard_links_accept_the_maximum_body_length(
        #[case] format_case: RecordFormatCase,
        #[case] byte_len: usize,
        #[case] creation_order: Option<u64>,
        #[case] expected_body_len: usize,
        #[values(NameEncoding::Ascii, NameEncoding::Utf8)] encoding: NameEncoding,
    ) {
        let name = encoding.name(byte_len);
        assert_eq!(name.len(), byte_len);
        let record = PreparedLinkRecord::hard(
            OffsetWidth::Eight,
            format_case.record_format(),
            &PathComponentBuf::new(&name).unwrap(),
            creation_order,
        )
        .unwrap();
        assert!(record.is_hard());
        let mut body = HardLink::new(&name, 0).name_size_width(2);
        if let Some(index) = creation_order {
            body = body.creation_order(index);
        }
        let body = body.build(Widths::EIGHT);
        assert_eq!(body.len(), expected_body_len);
        assert_eq!(record.as_bytes(), format_case.message_record(&body));
        if let HeaderRecordFormat::V2(layout) = format_case.record_format() {
            let parsed = layout.next_message(record.as_bytes(), 0).unwrap().unwrap();
            assert_eq!(parsed.msg_type(), MessageType::LINK);
            assert_eq!(parsed.body(), body);
            assert_eq!(
                parsed.creation_index(),
                format_case.v2_tracks_creation_order().then_some(0)
            );
        }
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_524, None)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_516, Some(17))]
    #[case::v2_historical(RecordFormatCase::V2Default, 65_532, None)]
    #[case::v1_untracked(RecordFormatCase::V1, 65_517, None)]
    #[case::v1_tracked(RecordFormatCase::V1, 65_509, Some(17))]
    fn prepared_hard_links_reject_oversized_bodies(
        #[case] format_case: RecordFormatCase,
        #[case] byte_len: usize,
        #[case] creation_order: Option<u64>,
        #[values(NameEncoding::Ascii, NameEncoding::Utf8)] encoding: NameEncoding,
    ) {
        let name = encoding.name(byte_len);
        assert_eq!(name.len(), byte_len);
        let error = PreparedLinkRecord::hard(
            OffsetWidth::Eight,
            format_case.record_format(),
            &PathComponentBuf::new(&name).unwrap(),
            creation_order,
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                Error::EditUnsupported(
                    "a new hard link message exceeds the object-header message size limit"
                )
            ),
            "{error:?}"
        );
    }

    #[rstest]
    #[case::single_byte(1, 1)]
    #[case::one_byte_maximum(255, 1)]
    #[case::two_byte_minimum(256, 2)]
    #[case::maximum(65_515, 2)]
    fn prepared_hard_link_patching_preserves_every_other_byte(
        #[case] byte_len: usize,
        #[case] name_size_width: usize,
        #[values(None, Some(0x0102_0304_0506_0708))] creation_order: Option<u64>,
        #[values(NameEncoding::Ascii, NameEncoding::Utf8)] encoding: NameEncoding,
        #[values(HeaderFlags::default(), HeaderFlags::TRACKS_CREATION_ORDER)] flags: HeaderFlags,
        #[values(0x0102_0304_0506_0708, u64::MAX - 1)] address: u64,
    ) {
        let name = encoding.name(byte_len);
        assert_eq!(name.len(), byte_len);
        let mut record = PreparedLinkRecord::hard(
            OffsetWidth::Eight,
            HeaderRecordFormat::V2(MessageRecordLayout::from_header_flags(flags.0)),
            &PathComponentBuf::new(&name).unwrap(),
            creation_order,
        )
        .unwrap();
        let before = record.as_bytes().to_vec();
        record.patch_target(RelativeAddress::new(address)).unwrap();
        let target = record.target.as_ref().unwrap().range.clone();
        assert_eq!(record.as_bytes().len(), before.len());
        assert_eq!(&record.as_bytes()[..target.start], &before[..target.start]);
        assert_eq!(&record.as_bytes()[target.end..], &before[target.end..]);
        assert_eq!(&record.as_bytes()[target], &address.to_le_bytes());
        let mut expected = HardLink::new(&name, address).name_size_width(name_size_width);
        if let Some(index) = creation_order {
            expected = expected.creation_order(index);
        }
        assert_eq!(
            record.as_bytes(),
            v2::message_record(
                &Message::new(FixtureMessage::LINK, &expected.build(Widths::EIGHT)),
                flags,
            )
        );
    }

    #[rstest]
    #[case::ascii(b"/group/dataset")]
    #[case::utf8("/gr\u{00f6}up/d\u{00e4}taset".as_bytes())]
    #[case::non_utf8(b"/\xff/target_\xfe")]
    fn prepared_soft_links_encode_v1_and_v2_records_and_preserve_raw_bytes(
        #[case] target_bytes: &[u8],
        #[values(None, Some(17))] creation_order: Option<u64>,
        #[values(
            RecordFormatCase::V1,
            RecordFormatCase::V2Default,
            RecordFormatCase::V2Tracked
        )]
        format_case: RecordFormatCase,
    ) {
        let target = core_private::soft_link_from_bytes(target_bytes).unwrap();
        let record = PreparedLinkRecord::soft(
            format_case.record_format(),
            &PathComponentBuf::new("alias").unwrap(),
            &target,
            creation_order,
        )
        .unwrap();
        assert!(!record.is_hard());
        assert_eq!(record.name_bytes().unwrap(), b"alias");
        let mut expected = SymbolicLink::soft_bytes("alias", target_bytes);
        if let Some(index) = creation_order {
            expected = expected.creation_order(index);
        }
        let body = expected.build();
        assert_eq!(record.as_bytes(), format_case.message_record(&body));
        let inspected = inspect_single_link(format_case, &record, creation_order);
        assert_eq!(inspected.links().len(), 1);
        assert_eq!(inspected.links()[0].name(), b"alias");
        assert_eq!(inspected.links()[0].creation_order(), creation_order);
        assert_eq!(
            inspected.links()[0].target(),
            &OwnedLinkTarget::soft(target_bytes.to_vec())
        );
    }

    #[rstest]
    #[case::ascii(b"other.h5", b"/group/dataset")]
    #[case::utf8("f\u{00f6}o.h5".as_bytes(), "/b\u{00e4}r".as_bytes())]
    #[case::non_utf8(b"file_\xff.h5", b"/obj/\xfe")]
    fn prepared_external_links_encode_v1_and_v2_records_and_preserve_raw_bytes(
        #[case] filename: &[u8],
        #[case] object_path: &[u8],
        #[values(None, Some(42))] creation_order: Option<u64>,
        #[values(
            RecordFormatCase::V1,
            RecordFormatCase::V2Default,
            RecordFormatCase::V2Tracked
        )]
        format_case: RecordFormatCase,
    ) {
        let target = core_private::external_link_from_bytes(filename, object_path).unwrap();
        let record = PreparedLinkRecord::external(
            format_case.record_format(),
            &PathComponentBuf::new("ext").unwrap(),
            &target,
            creation_order,
        )
        .unwrap();
        assert!(!record.is_hard());
        assert_eq!(record.name_bytes().unwrap(), b"ext");
        let mut expected = SymbolicLink::external_bytes("ext", filename, object_path);
        if let Some(index) = creation_order {
            expected = expected.creation_order(index);
        }
        let body = expected.build();
        assert_eq!(record.as_bytes(), format_case.message_record(&body));
        let inspected = inspect_single_link(format_case, &record, creation_order);
        assert_eq!(inspected.links().len(), 1);
        assert_eq!(inspected.links()[0].name(), b"ext");
        assert_eq!(inspected.links()[0].creation_order(), creation_order);
        assert_eq!(
            inspected.links()[0].target(),
            &OwnedLinkTarget::external(filename.to_vec(), object_path.to_vec())
        );
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_528, None, MAX_MESSAGE_BODY_LENGTH)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_520, Some(17), MAX_MESSAGE_BODY_LENGTH)]
    #[case::v1_untracked(RecordFormatCase::V1, 65_521, None, OBJECT_HEADER_V1_MESSAGE_BODY_MAX)]
    #[case::v1_tracked(
        RecordFormatCase::V1,
        65_513,
        Some(17),
        OBJECT_HEADER_V1_MESSAGE_BODY_MAX
    )]
    fn prepared_soft_links_accept_the_maximum_body_length(
        #[case] format_case: RecordFormatCase,
        #[case] target_len: usize,
        #[case] creation_order: Option<u64>,
        #[case] expected_body_len: usize,
    ) {
        let target_text = "t".repeat(target_len);
        let target = SoftLink::new(&target_text).unwrap();
        let record = PreparedLinkRecord::soft(
            format_case.record_format(),
            &PathComponentBuf::new("x").unwrap(),
            &target,
            creation_order,
        )
        .unwrap();
        assert!(!record.is_hard());
        let mut expected = SymbolicLink::soft("x", &target_text);
        if let Some(index) = creation_order {
            expected = expected.creation_order(index);
        }
        let body = expected.build();
        assert_eq!(body.len(), expected_body_len);
        assert_eq!(record.as_bytes(), format_case.message_record(&body));
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_529, None)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_521, Some(17))]
    #[case::v1_untracked(RecordFormatCase::V1, 65_522, None)]
    #[case::v1_tracked(RecordFormatCase::V1, 65_514, Some(17))]
    fn prepared_soft_links_reject_oversized_bodies(
        #[case] format_case: RecordFormatCase,
        #[case] target_len: usize,
        #[case] creation_order: Option<u64>,
    ) {
        let target = SoftLink::new(&"t".repeat(target_len)).unwrap();
        let error = PreparedLinkRecord::soft(
            format_case.record_format(),
            &PathComponentBuf::new("x").unwrap(),
            &target,
            creation_order,
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                Error::EditUnsupported(
                    "a new soft link message exceeds the object-header message size limit"
                )
            ),
            "{error:?}"
        );
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_524, None, MAX_MESSAGE_BODY_LENGTH)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_516, Some(17), MAX_MESSAGE_BODY_LENGTH)]
    #[case::v1_untracked(RecordFormatCase::V1, 65_517, None, OBJECT_HEADER_V1_MESSAGE_BODY_MAX)]
    #[case::v1_tracked(
        RecordFormatCase::V1,
        65_509,
        Some(17),
        OBJECT_HEADER_V1_MESSAGE_BODY_MAX
    )]
    fn prepared_external_links_accept_the_maximum_body_length(
        #[case] format_case: RecordFormatCase,
        #[case] object_path_len: usize,
        #[case] creation_order: Option<u64>,
        #[case] expected_body_len: usize,
    ) {
        let object_path = "p".repeat(object_path_len);
        let target = ExternalLink::new("f", &object_path).unwrap();
        let record = PreparedLinkRecord::external(
            format_case.record_format(),
            &PathComponentBuf::new("x").unwrap(),
            &target,
            creation_order,
        )
        .unwrap();
        assert!(!record.is_hard());
        let mut expected = SymbolicLink::external("x", "f", &object_path);
        if let Some(index) = creation_order {
            expected = expected.creation_order(index);
        }
        let body = expected.build();
        assert_eq!(body.len(), expected_body_len);
        assert_eq!(record.as_bytes(), format_case.message_record(&body));
    }

    #[rstest]
    #[case::v2_untracked(RecordFormatCase::V2Default, 65_525, None)]
    #[case::v2_tracked(RecordFormatCase::V2Tracked, 65_517, Some(17))]
    #[case::v1_untracked(RecordFormatCase::V1, 65_518, None)]
    #[case::v1_tracked(RecordFormatCase::V1, 65_510, Some(17))]
    fn prepared_external_links_reject_oversized_bodies(
        #[case] format_case: RecordFormatCase,
        #[case] object_path_len: usize,
        #[case] creation_order: Option<u64>,
    ) {
        let target = ExternalLink::new("f", &"p".repeat(object_path_len)).unwrap();
        let error = PreparedLinkRecord::external(
            format_case.record_format(),
            &PathComponentBuf::new("x").unwrap(),
            &target,
            creation_order,
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                Error::EditUnsupported(
                    "a new external link message exceeds the object-header message size limit"
                )
            ),
            "{error:?}"
        );
    }

    #[rstest]
    #[case::soft(SymbolicKind::Soft)]
    #[case::external(SymbolicKind::External)]
    fn patching_a_symbolic_link_target_returns_internal_error_and_preserves_bytes(
        #[case] kind: SymbolicKind,
        #[values(
            RecordFormatCase::V1,
            RecordFormatCase::V2Default,
            RecordFormatCase::V2Tracked
        )]
        format_case: RecordFormatCase,
    ) {
        let name = PathComponentBuf::new("sym").unwrap();
        let mut record = match kind {
            SymbolicKind::Soft => PreparedLinkRecord::soft(
                format_case.record_format(),
                &name,
                &SoftLink::new("/target").unwrap(),
                None,
            )
            .unwrap(),
            SymbolicKind::External => PreparedLinkRecord::external(
                format_case.record_format(),
                &name,
                &ExternalLink::new("other.h5", "/target").unwrap(),
                None,
            )
            .unwrap(),
        };
        let before = record.as_bytes().to_vec();
        let error = record
            .patch_target(RelativeAddress::new(0x1000))
            .unwrap_err();
        let Error::Format(FormatError::Internal(reason)) = &error else {
            panic!("expected FormatError::Internal, got {error:?}");
        };
        assert_eq!(
            reason,
            "a symbolic link record has no target address to patch"
        );
        assert_eq!(record.as_bytes(), before);
    }

    fn inspect_single_link(
        format_case: RecordFormatCase,
        record: &PreparedLinkRecord,
        creation_order: Option<u64>,
    ) -> GroupLinkStorage {
        let widths = FormatWidths::EIGHT;
        let mut region = match format_case {
            RecordFormatCase::V1 => OhRegion::empty_v1(widths),
            RecordFormatCase::V2Default => OhRegion::empty(
                widths,
                ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
            ),
            RecordFormatCase::V2Tracked => OhRegion::empty(
                widths,
                ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(
                    HeaderFlags::TRACKS_CREATION_ORDER.0,
                )),
            ),
        };
        region
            .push_message(
                LinkInfoMessage::compact(
                    widths.offsets,
                    creation_order.map(|index| index + 1),
                    false,
                ),
                MessageFlags::NONE,
                0,
            )
            .unwrap();
        region
            .push_message(GroupInfo::DEFAULT, MessageFlags::NONE, 0)
            .unwrap();
        region.push_bytes(record.as_bytes());
        let src = BytesSource::new(Vec::new());
        let opened = OpenedSource::from_source(
            &src,
            ImageFormat::new(widths, AddressMap::from_effective_base(BaseAddress::ZERO)),
        );
        group_links::inspect(&opened, widths, &region).unwrap()
    }

    #[derive(Clone, Copy, Debug)]
    enum SymbolicKind {
        Soft,
        External,
    }

    #[derive(Clone, Copy, Debug)]
    enum RecordFormatCase {
        V1,
        V2Default,
        V2Tracked,
    }

    impl RecordFormatCase {
        fn record_format(self) -> HeaderRecordFormat {
            match self {
                Self::V1 => HeaderRecordFormat::V1,
                Self::V2Default => HeaderRecordFormat::V2(MessageRecordLayout::from_header_flags(
                    HeaderFlags::default().0,
                )),
                Self::V2Tracked => HeaderRecordFormat::V2(MessageRecordLayout::from_header_flags(
                    HeaderFlags::TRACKS_CREATION_ORDER.0,
                )),
            }
        }

        fn v2_tracks_creation_order(self) -> bool {
            matches!(self, Self::V2Tracked)
        }

        fn message_record(self, body: &[u8]) -> Vec<u8> {
            match self {
                Self::V1 => {
                    let aligned_len = body.len().next_multiple_of(V1_MESSAGE_ALIGNMENT);
                    let mut padded = Vec::with_capacity(aligned_len);
                    padded.extend_from_slice(body);
                    padded.resize(aligned_len, 0);
                    v1::message_record(&Message::new(FixtureMessage::LINK, &padded))
                }
                Self::V2Default => v2::message_record(
                    &Message::new(FixtureMessage::LINK, body),
                    HeaderFlags::default(),
                ),
                Self::V2Tracked => v2::message_record(
                    &Message::new(FixtureMessage::LINK, body),
                    HeaderFlags::TRACKS_CREATION_ORDER,
                ),
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum NameEncoding {
        Ascii,
        Utf8,
    }

    impl NameEncoding {
        fn name(self, byte_len: usize) -> String {
            match self {
                Self::Ascii => "x".repeat(byte_len),
                Self::Utf8 => {
                    let mut name = "é".repeat(byte_len / "é".len());
                    if !byte_len.is_multiple_of("é".len()) {
                        name.push('x');
                    }
                    name
                }
            }
        }
    }

    // "Version 2 Data Object Header Prefix" in the format specification, version 4.0,
    // defines a two-byte message-body length field.
    const MAX_MESSAGE_BODY_LENGTH: usize = 65_535;
}
