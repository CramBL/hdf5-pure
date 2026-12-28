use core::fmt::Debug;
use core::ops::Range;

use crate::bytes;
use crate::checksum::{self, CorruptedChecksum};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChecksummedFrame<'a> {
    frame: FrameSpec<'a>,
}

impl<'a> ChecksummedFrame<'a> {
    #[must_use]
    #[track_caller]
    pub fn new(frame: &'a [u8]) -> Self {
        Self::subframe(frame, 0..frame.len())
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[must_use]
    #[track_caller]
    pub fn subframe(image: &'a [u8], range: Range<usize>) -> Self {
        let frame = FrameSpec::subframe(image, range);
        assert!(
            frame.range.len() >= checksum::CHECKSUM,
            "a checksummed frame is at least {} bytes long, not {}",
            checksum::CHECKSUM,
            frame.range.len()
        );
        Self { frame }
    }

    #[must_use]
    pub const fn frame(&self) -> &FrameSpec<'a> {
        &self.frame
    }

    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.frame.bytes()
    }

    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.frame.range()
    }

    #[track_caller]
    pub fn check_truncated_prefixes<T, E>(
        &self,
        parse: impl FnMut(&'a [u8]) -> Result<T, E>,
        assert_error: impl FnMut(usize, E),
    ) where
        T: Debug,
    {
        self.frame.check_truncated_prefixes(parse, assert_error);
    }

    #[track_caller]
    pub fn check_truncated_prefixes_in<T, E>(
        &self,
        lengths: impl IntoIterator<Item = usize>,
        parse: impl FnMut(&'a [u8]) -> Result<T, E>,
        assert_error: impl FnMut(usize, E),
    ) where
        T: Debug,
    {
        self.frame
            .check_truncated_prefixes_in(lengths, parse, assert_error);
    }

    #[track_caller]
    pub fn check_trailing_bytes(&self, extra: &[u8], parse_and_assert: impl FnOnce(&[u8])) {
        self.frame.check_trailing_bytes(extra, parse_and_assert);
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_bad_signature(
        &self,
        offset: usize,
        replacement: &[u8],
        update: ChecksumUpdate,
        parse_and_assert: impl FnOnce(&[u8]),
    ) {
        assert!(
            !replacement.is_empty(),
            "replacement signature must not be empty"
        );
        self.frame
            .assert_field_within(offset, replacement.len(), self.payload_len());
        let mut mutated = self.frame.bytes.to_vec();
        bytes::set_slice_at(&mut mutated, self.frame.range.start + offset, replacement);
        self.apply_checksum_update(&mut mutated, update);
        parse_and_assert(&mutated);
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_bad_versions(
        &self,
        offset: usize,
        versions: impl IntoIterator<Item = u8>,
        update: ChecksumUpdate,
        mut parse_and_assert: impl FnMut(u8, &[u8]),
    ) {
        self.frame
            .assert_field_within(offset, 1, self.payload_len());
        let mut checked = 0usize;
        for version in versions {
            let mut mutated = self.frame.bytes.to_vec();
            bytes::set_u8_at(&mut mutated, self.frame.range.start + offset, version);
            self.apply_checksum_update(&mut mutated, update);
            parse_and_assert(version, &mutated);
            checked += 1;
        }
        assert!(checked > 0, "version iterator must not be empty");
    }

    #[track_caller]
    pub fn check_bad_checksum(&self, parse_and_assert: impl FnOnce(&[u8], CorruptedChecksum)) {
        let mut mutated = self.frame.bytes.to_vec();
        let corrupted =
            checksum::corrupt(&mut mutated, self.frame.range.start, self.frame.range.len());
        parse_and_assert(&mutated, corrupted);
    }

    fn payload_len(&self) -> usize {
        self.frame.range.len() - checksum::CHECKSUM
    }

    fn apply_checksum_update(&self, mutated: &mut [u8], update: ChecksumUpdate) {
        match update {
            ChecksumUpdate::Preserve => {}
            ChecksumUpdate::Restamp => {
                checksum::restamp(mutated, self.frame.range.start, self.frame.range.len());
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrameSpec<'a> {
    bytes: &'a [u8],
    range: Range<usize>,
}

impl<'a> FrameSpec<'a> {
    #[must_use]
    #[track_caller]
    pub fn new(frame: &'a [u8]) -> Self {
        Self::subframe(frame, 0..frame.len())
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[must_use]
    #[track_caller]
    pub fn subframe(image: &'a [u8], range: Range<usize>) -> Self {
        assert!(
            range.start < range.end && range.end <= image.len(),
            "frame range {range:?} must be non-empty and within {} bytes",
            image.len()
        );
        Self {
            bytes: image,
            range,
        }
    }

    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    #[track_caller]
    pub fn check_truncated_prefixes<T, E>(
        &self,
        parse: impl FnMut(&'a [u8]) -> Result<T, E>,
        assert_error: impl FnMut(usize, E),
    ) where
        T: Debug,
    {
        bytes::assert_truncated_prefixes_in(self.bytes, self.range.clone(), parse, assert_error);
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_truncated_prefixes_in<T, E>(
        &self,
        lengths: impl IntoIterator<Item = usize>,
        parse: impl FnMut(&'a [u8]) -> Result<T, E>,
        assert_error: impl FnMut(usize, E),
    ) where
        T: Debug,
    {
        let range = self.range.clone();
        bytes::assert_truncated_prefixes_in(
            self.bytes,
            lengths.into_iter().inspect(move |&len| {
                assert!(
                    range.contains(&len),
                    "prefix length {len} must fall within frame {range:?}"
                );
            }),
            parse,
            assert_error,
        );
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_bad_signature(
        &self,
        offset: usize,
        replacement: &[u8],
        parse_and_assert: impl FnOnce(&[u8]),
    ) {
        assert!(
            !replacement.is_empty(),
            "replacement signature must not be empty"
        );
        self.assert_field_within(offset, replacement.len(), self.range.len());
        let mut mutated = self.bytes.to_vec();
        bytes::set_slice_at(&mut mutated, self.range.start + offset, replacement);
        parse_and_assert(&mutated);
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_bad_versions(
        &self,
        offset: usize,
        versions: impl IntoIterator<Item = u8>,
        mut parse_and_assert: impl FnMut(u8, &[u8]),
    ) {
        self.assert_field_within(offset, 1, self.range.len());
        let mut checked = 0usize;
        for version in versions {
            let mut mutated = self.bytes.to_vec();
            bytes::set_u8_at(&mut mutated, self.range.start + offset, version);
            parse_and_assert(version, &mutated);
            checked += 1;
        }
        assert!(checked > 0, "version iterator must not be empty");
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    #[track_caller]
    pub fn check_trailing_bytes(&self, extra: &[u8], parse_and_assert: impl FnOnce(&[u8])) {
        assert!(
            self.range == (0..self.bytes.len()),
            "trailing bytes require a standalone frame, not subframe {:?} of {} bytes",
            self.range,
            self.bytes.len()
        );
        assert!(!extra.is_empty(), "trailing bytes must not be empty");
        let mut extended = Vec::with_capacity(self.bytes.len() + extra.len());
        extended.extend_from_slice(self.bytes);
        extended.extend_from_slice(extra);
        parse_and_assert(&extended);
    }

    #[track_caller]
    fn assert_field_within(&self, offset: usize, len: usize, limit: usize) {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= limit),
            "a {len}-byte field at offset {offset} runs past {limit} bytes in frame {:?}",
            self.range
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChecksumUpdate {
    Preserve,
    Restamp,
}

#[cfg(test)]
mod tests {
    use crate::checksum;
    use crate::conformance::{ChecksumUpdate, ChecksummedFrame, FrameSpec};

    #[test]
    fn standalone_frame_checks_truncation_mutations_and_trailing_bytes() {
        let valid = b"SIG\x01\xaa\xbb";
        let frame = FrameSpec::new(valid);
        assert_eq!(frame.bytes(), valid);
        assert_eq!(frame.range(), 0..6);

        let mut truncated = Vec::new();
        frame.check_truncated_prefixes(
            |prefix| Err::<(), usize>(prefix.len()),
            |len, err| {
                assert_eq!(err, len);
                truncated.push(len);
            },
        );
        assert_eq!(truncated, vec![0, 1, 2, 3, 4, 5]);

        let mut partial = Vec::new();
        frame.check_truncated_prefixes_in(
            2..5,
            |prefix| Err::<(), usize>(prefix.len()),
            |len, err| {
                assert_eq!(err, len);
                partial.push(len);
            },
        );
        assert_eq!(partial, vec![2, 3, 4]);

        frame.check_bad_signature(0, b"BAD", |mutated| {
            assert_eq!(mutated, b"BAD\x01\xaa\xbb");
        });

        let mut observed_versions = Vec::new();
        frame.check_bad_versions(3, [0, 2, 9], |version, mutated| {
            assert_eq!(mutated[3], version);
            assert_eq!(&mutated[..3], b"SIG");
            assert_eq!(&mutated[4..], b"\xaa\xbb");
            observed_versions.push(version);
        });
        assert_eq!(observed_versions, vec![0, 2, 9]);

        frame.check_trailing_bytes(b"xy", |extended| {
            assert_eq!(extended, b"SIG\x01\xaa\xbbxy");
        });
    }

    #[test]
    fn subframe_truncates_and_mutates_only_its_target_range() {
        let image = b"HEADSIG\x01\xaaTAIL";
        let frame = FrameSpec::subframe(image, 4..9);
        assert_eq!(frame.bytes(), image);
        assert_eq!(frame.range(), 4..9);

        let mut truncated = Vec::new();
        frame.check_truncated_prefixes(
            |prefix| Err::<(), usize>(prefix.len()),
            |len, err| {
                assert_eq!(err, len);
                truncated.push(len);
            },
        );
        assert_eq!(truncated, vec![4, 5, 6, 7, 8]);

        frame.check_bad_signature(0, b"BAD", |mutated| {
            assert_eq!(mutated, b"HEADBAD\x01\xaaTAIL");
        });

        frame.check_bad_versions(3, [7], |version, mutated| {
            assert_eq!(version, 7);
            assert_eq!(mutated, b"HEADSIG\x07\xaaTAIL");
        });
    }

    #[test]
    fn checksummed_subframe_controls_restamping_and_corrupts_trailing_checksum() {
        let mut structure = b"OHDR\x02\x10".to_vec();
        checksum::append(&mut structure);
        let original_checksum = structure[6..10].to_vec();

        let mut image = b"PREF".to_vec();
        let start = image.len();
        image.extend_from_slice(&structure);
        let end = image.len();
        image.extend_from_slice(b"SUFF");

        let frame = ChecksummedFrame::subframe(&image, start..end);
        assert_eq!(frame.frame(), &FrameSpec::subframe(&image, start..end));
        assert_eq!(frame.bytes(), image.as_slice());
        assert_eq!(frame.range(), start..end);

        frame.check_bad_signature(0, b"BAD!", ChecksumUpdate::Preserve, |mutated| {
            assert_eq!(&mutated[start..start + 4], b"BAD!");
            assert_eq!(&mutated[end - 4..end], original_checksum.as_slice());
            assert_eq!(&mutated[..start], b"PREF");
            assert_eq!(&mutated[end..], b"SUFF");
        });

        frame.check_bad_signature(0, b"BAD!", ChecksumUpdate::Restamp, |mutated| {
            assert_eq!(&mutated[start..start + 4], b"BAD!");
            let expected = checksum::lookup3(&mutated[start..end - 4]).to_le_bytes();
            assert_eq!(&mutated[end - 4..end], &expected);
            assert_eq!(&mutated[..start], b"PREF");
            assert_eq!(&mutated[end..], b"SUFF");
        });

        frame.check_bad_versions(4, [0, 3], ChecksumUpdate::Preserve, |version, mutated| {
            assert_eq!(mutated[start + 4], version);
            assert_eq!(&mutated[end - 4..end], original_checksum.as_slice());
        });

        frame.check_bad_versions(4, [0, 3], ChecksumUpdate::Restamp, |version, mutated| {
            assert_eq!(mutated[start + 4], version);
            let expected = checksum::lookup3(&mutated[start..end - 4]).to_le_bytes();
            assert_eq!(&mutated[end - 4..end], &expected);
        });

        frame.check_bad_checksum(|mutated, corrupted| {
            assert_eq!(corrupted.computed, checksum::lookup3(&structure[..6]));
            assert_eq!(corrupted.stored, corrupted.computed ^ 1);
            assert_eq!(&mutated[end - 4..end], &corrupted.stored.to_le_bytes());
            assert_eq!(&mutated[..start], b"PREF");
            assert_eq!(&mutated[end..], b"SUFF");
        });
    }

    #[test]
    #[should_panic(expected = "frame range 0..0 must be non-empty and within 0 bytes")]
    fn frame_spec_rejects_empty_input() {
        let _frame = FrameSpec::new(&[]);
    }

    #[test]
    #[should_panic(expected = "a checksummed frame is at least 4 bytes long, not 3")]
    fn checksummed_frame_rejects_slice_shorter_than_checksum() {
        let _frame = ChecksummedFrame::new(&[1, 2, 3]);
    }

    #[test]
    #[should_panic(expected = "trailing bytes require a standalone frame")]
    fn subframe_rejects_trailing_bytes_check() {
        let frame = FrameSpec::subframe(b"abcdef", 1..4);
        frame.check_trailing_bytes(b"x", |_| {});
    }

    #[test]
    #[should_panic(expected = "runs past 2 bytes in frame 0..6")]
    fn checksummed_frame_rejects_mutation_overlapping_checksum() {
        let frame = ChecksummedFrame::new(&[0u8; 6]);
        frame.check_bad_versions(2, [1], ChecksumUpdate::Restamp, |_, _| {});
    }

    #[test]
    #[should_panic(expected = "prefix length 3 must fall within frame 4..9")]
    fn subframe_rejects_prefix_length_before_range_start() {
        let frame = FrameSpec::subframe(b"HEADSIG\x01\xaaTAIL", 4..9);
        frame.check_truncated_prefixes_in([3], |_| Err::<(), ()>(()), |_, ()| {});
    }

    #[test]
    #[should_panic(expected = "prefix length 9 must fall within frame 4..9")]
    fn subframe_rejects_prefix_length_at_range_end() {
        let frame = FrameSpec::subframe(b"HEADSIG\x01\xaaTAIL", 4..9);
        frame.check_truncated_prefixes_in([9], |_| Err::<(), ()>(()), |_, ()| {});
    }
}
