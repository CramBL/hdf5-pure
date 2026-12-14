use alloc::format;
use alloc::vec;

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::{AllocationClass, Extent, ReservationRequest};
use rstest::rstest;

use super::{BlockRequest, EncodingDependency, PlannedBlock};
use crate::error::FormatError;

#[rstest]
#[case::empty(104, 0)]
#[case::partial(104, 16)]
#[case::complete(100, 64)]
fn block_ranges_preserve_complete_owner_and_encoded_subrange(
    #[case] address: u64,
    #[case] encoded: u64,
    #[values(0, 512, u64::MAX - 1_000)] base: u64,
) {
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let request = BlockRequest::new(
        ReservationRequest::new(
            NonZeroByteLength::new(64).unwrap(),
            AllocationClass::Metadata,
        ),
        ByteLength::new(encoded),
        EncodingDependency::Allocation,
    )
    .unwrap();
    let block = PlannedBlock::within(
        addresses,
        Extent::new(RelativeAddress::new(100), ByteLength::new(64)).unwrap(),
        RelativeAddress::new(address),
        request,
    )
    .unwrap();
    assert_eq!(
        block.allocation(),
        FileRange::new(PhysicalAddress::new(base + 100), 64).unwrap()
    );
    assert_eq!(
        block.encoding(),
        FileRange::new(PhysicalAddress::new(base + address), encoded).unwrap()
    );
    assert_eq!(block.request(), request);
    assert_eq!(block.request().dependency(), EncodingDependency::Allocation);
    let bytes = vec![7; usize::try_from(encoded).unwrap()];
    let region = block.region(&bytes).unwrap();
    assert_eq!(
        region.range(),
        FileRange::new(PhysicalAddress::new(base + address), encoded).unwrap()
    );
    assert_eq!(region.bytes(), bytes);
}

#[rstest]
#[case::before(99, 1)]
#[case::after(164, 1)]
#[case::past_end(160, 8)]
fn block_encoding_outside_owned_allocation_is_rejected(#[case] address: u64, #[case] encoded: u64) {
    let request = BlockRequest::new(
        ReservationRequest::new(
            NonZeroByteLength::new(64).unwrap(),
            AllocationClass::Metadata,
        ),
        ByteLength::new(encoded),
        EncodingDependency::Allocation,
    )
    .unwrap();
    let Err(error) = PlannedBlock::within(
        AddressMap::from_effective_base(BaseAddress::ZERO),
        Extent::new(RelativeAddress::new(100), ByteLength::new(64)).unwrap(),
        RelativeAddress::new(address),
        request,
    ) else {
        panic!("expected a block outside its allocation");
    };
    assert_eq!(
        error,
        FormatError::SerializationError(format!(
            "a commit's tail reserved [100, 164) but placed {encoded} bytes at {address}",
        ))
    );
}

#[test]
fn block_request_rejects_encoding_larger_than_allocation() {
    assert_eq!(
        BlockRequest::new(
            ReservationRequest::new(NonZeroByteLength::new(16).unwrap(), AllocationClass::Raw),
            ByteLength::new(17),
            EncodingDependency::Independent,
        )
        .unwrap_err(),
        FormatError::SerializationError("a block reserves 16 bytes but encodes 17".into()),
    );
}

#[test]
fn planned_block_rejects_a_different_placement_request() {
    let reservation = ReservationRequest::new(
        NonZeroByteLength::new(64).unwrap(),
        AllocationClass::Metadata,
    );
    let placement = reservation
        .for_block()
        .place_after(
            RelativeAddress::new(4000),
            Some(hdf5_pure_core::FileSpacePageSize::DEFAULT),
        )
        .unwrap();
    let request = BlockRequest::complete(reservation, EncodingDependency::Allocation);
    let Err(error) = PlannedBlock::placed(
        AddressMap::from_effective_base(BaseAddress::ZERO),
        placement,
        request,
    ) else {
        panic!("expected a different placement request");
    };
    assert_eq!(
        error,
        FormatError::Internal("planned block placement differs from its request".into())
    );
}
