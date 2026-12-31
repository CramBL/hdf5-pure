use alloc::vec;

use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _, ReadAt};
use hdf5_pure_core::{FormatError, MetadataBytes, PhysicalAddress, RelativeAddress};
use rstest::rstest;

use super::{
    CorruptOnceReadAt, CountingReadAt, FailingReadAt, NonResidentBytes, ObservedReadAt,
    OriginReadAt, UnreachableReadAt,
};
use crate::FailRule;

#[test]
fn failing_reads_build_source_errors_only_on_matching_metadata_reads() {
    let data = [1, 2, 3];
    let reader = FailingReadAt::with_source_error(
        data.as_slice(),
        FailRule::ExactRange(1, 2),
        "injected read failure",
    )
    .metadata_only();
    let mut buffer = [0; 2];
    reader
        .read_into(PhysicalAddress::new(1), &mut buffer)
        .unwrap();
    assert_eq!(buffer, [2, 3]);
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(0), 2)
            .unwrap(),
        [1, 2]
    );
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(1), 2)
            .unwrap_err(),
        FormatError::Source("injected read failure".into())
    );
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(1), 2)
            .unwrap_err(),
        FormatError::Source("injected read failure".into())
    );
}

#[test]
fn owned_metadata_copies_bytes_and_retains_the_allocation() {
    let data = [1, 2, 3, 4];
    let reader = NonResidentBytes::new(&data).with_owned_metadata();
    assert_eq!(ReadAt::<PhysicalAddress>::resident_bytes(&reader), None);
    assert_eq!(ReadAt::<RelativeAddress>::resident_bytes(&reader), None);
    let bytes = reader.read_metadata(RelativeAddress::new(1), 2).unwrap();
    assert_eq!(bytes.as_ref(), &[2, 3]);
    assert_eq!(bytes.offset(), 1);
    assert_ne!(bytes.as_ptr(), data[1..].as_ptr());
    assert_eq!(bytes.shared().unwrap().as_ptr(), bytes.as_ptr());
    assert_eq!(bytes.clone().as_ptr(), bytes.as_ptr());
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(4), 1)
            .unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4
        }
    );
}

#[test]
fn counted_reads_forward_each_entry_once_and_reset_all_counters() {
    let data = [1, 2, 3, 4];
    let reader = CountingReadAt::new(ObservedReadAt::new(OriginReadAt::new(
        data.as_slice(),
        Ok(PhysicalAddress::new(512)),
    )));
    assert_eq!(reader.len(), 4);
    assert_eq!(reader.resident_bytes(), None);
    assert_eq!(reader.metadata_origin().unwrap(), PhysicalAddress::new(512));
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (0, 0, 0)
    );
    let mut buffer = [0; 3];
    reader
        .read_into(PhysicalAddress::new(1), &mut buffer)
        .unwrap();
    assert_eq!(buffer, [2, 3, 4]);
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 2).unwrap(),
        [1, 2]
    );
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(2), 1)
            .unwrap(),
        [3]
    );
    let metadata = reader.read_metadata(PhysicalAddress::new(1), 2).unwrap();
    assert_eq!(metadata.as_ref(), &[2, 3]);
    assert_eq!(metadata.offset(), 513);
    assert_eq!(metadata.as_ptr(), data[1..].as_ptr());
    assert_eq!(reader.inner().reads(), vec![(1, 3), (0, 2), (2, 1), (1, 2)]);
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (4, 8, 3)
    );
    reader.reset();
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (0, 0, 0)
    );
    reader.read_into(PhysicalAddress::new(0), &mut [0]).unwrap();
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (1, 1, 1)
    );
}

#[test]
fn counted_read_bytes_rejects_invalid_ranges_before_counting() {
    let reader = CountingReadAt::new(NonResidentBytes::new([1, 2]));
    assert_eq!(
        reader.read_bytes(RelativeAddress::new(2), 1).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 3,
            available: 2
        }
    );
    assert_eq!(
        reader
            .read_bytes(RelativeAddress::new(u64::MAX), 1)
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (0, 0, 0)
    );
    let error = FormatError::InvalidLinkType(98);
    let reader = CountingReadAt::new(UnreachableReadAt::new(2, error.clone()));
    assert_eq!(
        reader
            .read_into(RelativeAddress::ZERO, &mut [0; 2])
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata_bytes(RelativeAddress::ZERO, 3)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader.read_metadata(RelativeAddress::ZERO, 1).unwrap_err(),
        error
    );
    assert_eq!(
        (
            reader.read_count(),
            reader.bytes_read(),
            reader.max_read_bytes()
        ),
        (3, 6, 3)
    );
}

#[test]
fn counted_reads_forward_origin_errors_without_counting() {
    let error = FormatError::InvalidLinkType(98);
    let reader = CountingReadAt::new(OriginReadAt::new(
        NonResidentBytes::new([1]),
        Err(error.clone()),
    ));
    assert_eq!(
        ReadAt::<RelativeAddress>::metadata_origin(&reader).unwrap_err(),
        error
    );
    assert_eq!(reader.read_count(), 0);
    assert_eq!(reader.bytes_read(), 0);
    assert_eq!(reader.max_read_bytes(), 0);
}

#[test]
fn non_resident_bytes_reads_both_address_types_and_borrows_metadata() {
    let data = [1, 2, 3, 4];
    let reader = NonResidentBytes::new(&data);
    assert_eq!(ReadAt::<PhysicalAddress>::len(&reader), 4);
    assert_eq!(ReadAt::<RelativeAddress>::resident_bytes(&reader), None);
    assert_eq!(ReadAt::<PhysicalAddress>::resident_bytes(&reader), None);
    assert_eq!(reader.inner().as_ptr(), data.as_ptr());
    assert_eq!(
        reader.read_bytes(RelativeAddress::new(1), 2).unwrap(),
        vec![2, 3]
    );
    let mut buffer = [0; 2];
    reader
        .read_into(PhysicalAddress::new(1), &mut buffer)
        .unwrap();
    assert_eq!(buffer, [2, 3]);
    let bytes = reader.read_metadata(RelativeAddress::new(1), 2).unwrap();
    assert_eq!(bytes.as_ref(), &[2, 3]);
    assert_eq!(bytes.as_ptr(), data[1..].as_ptr());
    assert_eq!(bytes.offset(), 1);
    assert!(bytes.shared().is_none());
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(4), 1).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4
        }
    );
}

#[test]
fn observed_reads_record_each_entry_once_and_forward_origin() {
    let data = [1, 2, 3, 4];
    let reader = ObservedReadAt::new(OriginReadAt::new(
        data.as_slice(),
        Ok(PhysicalAddress::new(512)),
    ));
    assert_eq!(reader.len(), 4);
    assert_eq!(reader.resident_bytes(), None);
    assert_eq!(reader.metadata_origin().unwrap(), PhysicalAddress::new(512));
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(1), 2).unwrap(),
        vec![2, 3]
    );
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(1), 2)
            .unwrap(),
        vec![2, 3]
    );
    let bytes = reader.read_metadata(PhysicalAddress::new(2), 1).unwrap();
    assert_eq!(bytes.as_ref(), &[3]);
    assert_eq!(bytes.offset(), 514);
    assert_eq!(reader.reads(), vec![(1, 2), (1, 2), (2, 1)]);
    assert_eq!(reader.read_count(), 3);
    assert_eq!(reader.reads_at(1), 2);
    assert_eq!(reader.inner().len(), 4);
    reader.clear();
    assert_eq!(reader.reads(), vec![]);
}

#[test]
fn observed_read_bytes_checks_extent_before_recording_and_preserves_guards() {
    let error = FormatError::Source("payload read".into());
    let reader = ObservedReadAt::new([1, 2].as_slice()).reject_read_into("payload read");
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(2), 1).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 3,
            available: 2
        }
    );
    assert_eq!(
        reader
            .read_bytes(PhysicalAddress::new(u64::MAX), 1)
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
    assert_eq!(reader.read_count(), 0);
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 1).unwrap_err(),
        error
    );
    assert_eq!(reader.reads(), vec![(0, 1)]);
}

#[test]
fn observed_metadata_guard_records_rejected_vector_read() {
    let error = FormatError::Source("vector read".into());
    let reader = ObservedReadAt::new([1, 2].as_slice()).reject_metadata_bytes("vector read");
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(0), 1)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(0), 1)
            .unwrap()
            .as_ref(),
        &[1]
    );
    assert_eq!(reader.reads(), vec![(0, 1), (0, 1)]);
}

#[test]
fn origin_replacement_preserves_shared_metadata_allocation() {
    let owner = MetadataBytes::from_vec(0, vec![1, 2, 3]).unwrap();
    let retained = owner.clone();
    let reader = OriginReadAt::new(
        ObservedReadAt::new(SharedMetadata(owner)),
        Ok(PhysicalAddress::new(512)),
    );
    let bytes = reader.read_metadata(PhysicalAddress::new(1), 3).unwrap();
    assert_eq!(
        bytes.range(),
        FileRange::new(PhysicalAddress::new(513), 3).unwrap()
    );
    assert_eq!(bytes.as_ref(), &[1, 2, 3]);
    assert_eq!(bytes.as_ptr(), retained.as_ptr());
    assert_eq!(bytes.shared().unwrap().as_ptr(), retained.as_ptr());
    assert_eq!(reader.inner().reads(), vec![(1, 3)]);
    assert_eq!(reader.resident_bytes(), None);
}

#[test]
fn origin_replacement_preserves_borrowed_metadata_pointer() {
    let data = [1, 2, 3];
    let reader = OriginReadAt::new(
        ObservedReadAt::new(data.as_slice()),
        Ok(PhysicalAddress::new(512)),
    );
    let bytes = reader.read_metadata(PhysicalAddress::new(1), 2).unwrap();
    assert_eq!(bytes.offset(), 513);
    assert_eq!(bytes.as_ref(), &[2, 3]);
    assert_eq!(bytes.as_ptr(), data[1..].as_ptr());
    assert!(bytes.shared().is_none());
    assert_eq!(reader.inner().reads(), vec![(1, 2)]);
}

#[rstest]
#[case::origin_error(
    Err(FormatError::Source("origin".into())), 0, 1, FormatError::Source("origin".into())
)]
#[case::start_overflow(
    Ok(PhysicalAddress::new(u64::MAX)), 1, 0,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 1 }
)]
#[case::end_overflow(
    Ok(PhysicalAddress::new(u64::MAX)), 0, 1,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 1 }
)]
fn origin_replacement_rejects_origin_errors_and_range_overflow_before_reading(
    #[case] origin: Result<PhysicalAddress, FormatError>,
    #[case] address: u64,
    #[case] len: usize,
    #[case] error: FormatError,
) {
    let data = [1, 2, 3];
    let reader = OriginReadAt::new(ObservedReadAt::new(data.as_slice()), origin);
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(address), len)
            .unwrap_err(),
        error
    );
    assert_eq!(reader.inner().read_count(), 0);
}

#[test]
fn origin_replacement_rejects_metadata_length_mismatch() {
    let reader = OriginReadAt::new(
        SharedMetadata(MetadataBytes::from_vec(0, vec![1, 2]).unwrap()),
        Ok(PhysicalAddress::new(512)),
    );
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(0), 1)
            .unwrap_err(),
        FormatError::FileRegionLengthMismatch {
            range_length: 1,
            bytes_length: 2
        }
    );
}

#[rstest]
#[case::empty(0)]
#[case::one_byte(1)]
fn unreachable_reads_return_configured_error_for_empty_and_out_of_bounds_reads(#[case] len: usize) {
    let error = FormatError::Source("unexpected read".into());
    let reader = UnreachableReadAt::new(0, error.clone());
    assert_eq!(ReadAt::<RelativeAddress>::len(&reader), 0);
    assert_eq!(
        reader
            .read_into(RelativeAddress::new(u64::MAX), &mut vec![0; len])
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_bytes(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata_bytes(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
}

#[rstest]
#[case::empty(0)]
#[case::one_byte(1)]
fn unreachable_reads_build_internal_errors_for_empty_and_out_of_bounds_reads(#[case] len: usize) {
    let reader = UnreachableReadAt::with_internal_error(0, "unexpected read");
    let error = FormatError::Internal("unexpected read".into());
    assert_eq!(
        reader
            .read_into(RelativeAddress::new(u64::MAX), &mut vec![0; len])
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_bytes(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata_bytes(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata(RelativeAddress::new(u64::MAX), len)
            .unwrap_err(),
        error
    );
}

#[test]
fn failing_reads_step_after_rule_once_per_entry_and_forward_origin() {
    let error = FormatError::Source("injected".into());
    let data = [1, 2];
    let reader = FailingReadAt::new(
        OriginReadAt::new(data.as_slice(), Ok(PhysicalAddress::new(512))),
        FailRule::After(3),
        error.clone(),
    );
    assert_eq!(reader.resident_bytes(), None);
    assert_eq!(reader.metadata_origin().unwrap(), PhysicalAddress::new(512));
    assert_eq!(reader.inner().len(), 2);
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 1).unwrap(),
        vec![1]
    );
    let metadata = reader.read_metadata(PhysicalAddress::new(1), 1).unwrap();
    assert_eq!(metadata.as_ref(), &[2]);
    assert_eq!(
        metadata.range(),
        FileRange::new(PhysicalAddress::new(513), 1).unwrap()
    );
    assert_eq!(metadata.as_ptr(), data[1..].as_ptr());
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(0), 1)
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(0), 1)
            .unwrap_err(),
        error
    );
}

#[test]
fn failing_read_bytes_checks_extent_before_stepping_rule() {
    let error = FormatError::Source("injected".into());
    let reader = FailingReadAt::new([1].as_slice(), FailRule::After(1), error.clone());
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(1), 1).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 2,
            available: 1
        }
    );
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 1).unwrap(),
        vec![1]
    );
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 1).unwrap_err(),
        error
    );
}

#[test]
fn metadata_only_failures_preserve_payload_reads_and_inject_both_metadata_paths() {
    let error = FormatError::Source("injected".into());
    let reader =
        FailingReadAt::new([1].as_slice(), FailRule::Always, error.clone()).metadata_only();
    assert_eq!(
        reader.read_bytes(PhysicalAddress::new(0), 1).unwrap(),
        vec![1]
    );
    assert_eq!(
        reader
            .read_metadata_bytes(PhysicalAddress::new(0), 1)
            .unwrap_err(),
        error
    );
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(0), 1)
            .unwrap_err(),
        error
    );
}

#[test]
fn consuming_observations_preserves_vector_allocation() {
    let reader = ObservedReadAt::new([1, 2].as_slice());
    reader.read_metadata(PhysicalAddress::new(1), 1).unwrap();
    let pointer = reader.reads.borrow().as_ptr();
    let capacity = reader.reads.borrow().capacity();
    let reads = reader.into_reads();
    assert_eq!(reads, [(1, 1)]);
    assert_eq!(reads.as_ptr(), pointer);
    assert_eq!(reads.capacity(), capacity);
}

#[rstest]
#[case::offset_matches(FailRule::AtOffset(1), 1, 1, Some(FormatError::Source("injected".into())))]
#[case::offset_differs(FailRule::AtOffset(1), 0, 1, None)]
#[case::range_matches(FailRule::ExactRange(1, 1), 1, 1, Some(FormatError::Source("injected".into())))]
#[case::range_offset_differs(FailRule::ExactRange(1, 1), 0, 1, None)]
#[case::range_length_differs(FailRule::ExactRange(1, 1), 1, 2, None)]
fn fault_rules_compare_read_offsets_and_lengths(
    #[case] rule: FailRule,
    #[case] offset: u64,
    #[case] len: usize,
    #[case] expected_error: Option<FormatError>,
) {
    let data = [1, 2, 3];
    let reader = FailingReadAt::new(
        data.as_slice(),
        rule,
        FormatError::Source("injected".into()),
    );
    let result = reader.read_metadata(PhysicalAddress::new(offset), len);
    match expected_error {
        Some(error) => assert_eq!(result.unwrap_err(), error),
        None => {
            let bytes = result.unwrap();
            let start = usize::try_from(offset).unwrap();
            assert_eq!(bytes.as_ref(), &data[start..start + len]);
            assert_eq!(bytes.offset(), offset);
            assert_eq!(bytes.as_ptr(), data[start..].as_ptr());
        }
    }
}

#[test]
fn corrupt_once_flips_one_byte_on_the_first_matching_read_only() {
    let data = [0x11u8, 0x22, 0x33, 0x44];
    let reader = CorruptOnceReadAt::new(data.as_slice(), 2);
    assert!(!reader.flipped());
    assert_eq!(
        reader
            .read_metadata(PhysicalAddress::new(0), 2)
            .unwrap()
            .as_ref(),
        &[0x11, 0x22]
    );
    assert!(!reader.flipped());
    let corrupted = reader.read_metadata(PhysicalAddress::new(1), 3).unwrap();
    assert_eq!(corrupted.offset(), 1);
    assert_eq!(corrupted.as_ref(), &[0x22, 0x33 ^ 0xff, 0x44]);
    assert!(reader.flipped());
    let retry = reader.read_metadata(PhysicalAddress::new(1), 3).unwrap();
    assert_eq!(retry.as_ref(), &[0x22, 0x33, 0x44]);
}

#[derive(Debug)]
struct SharedMetadata(MetadataBytes<'static>);

impl ReadAt<PhysicalAddress> for SharedMetadata {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_into(&self, address: PhysicalAddress, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.0.as_ref().read_into(address, buffer)
    }
    fn read_metadata(
        &self,
        _address: PhysicalAddress,
        _len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        Ok(self.0.clone())
    }
}
