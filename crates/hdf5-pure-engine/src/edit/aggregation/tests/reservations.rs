use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_space::__private::{Extent, ReservationRequest};
use rstest::rstest;
use test_util::disk_log;

use super::super::{AggregateSpace, AllocationClass, WriteEngine};
use crate::FileLocking;
use crate::PersistedFreeSpacePolicy;
use crate::error::Error;
use crate::error::FormatError;
use crate::image::WriteBuffering;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::source::MetadataCacheConfig;
use crate::source::Source as _;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

#[rstest]
#[case::two(OffsetWidth::Two, 65_535)]
#[case::four(OffsetWidth::Four, 4_294_967_295)]
fn narrow_aggregate_capacity_failure_preserves_state_and_free_space(
    #[case] offsets: OffsetWidth,
    #[case] undefined: u64,
    #[values(0, 512)] base: u64,
    #[values(AggregateWindows::Empty, AggregateWindows::Occupied)] windows: AggregateWindows,
) {
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let start = undefined - base - 1024;
    let (mut aggregation, size) = match windows {
        AggregateWindows::Empty => (AggregateSpace::new(RelativeAddress::new(start)), 1),
        AggregateWindows::Occupied => {
            let mut aggregation = AggregateSpace::new(RelativeAddress::new(start - 4096));
            aggregation
                .reserve_with(
                    offsets,
                    addresses,
                    ReservationRequest::new(
                        NonZeroByteLength::new(2000).unwrap(),
                        AllocationClass::Metadata,
                    ),
                    |_, _| panic!("initial metadata reservation releases no spare"),
                )
                .unwrap();
            aggregation
                .reserve_with(
                    offsets,
                    addresses,
                    ReservationRequest::new(
                        NonZeroByteLength::new(64).unwrap(),
                        AllocationClass::Raw,
                    ),
                    |_, _| panic!("initial raw reservation releases no spare"),
                )
                .unwrap();
            assert_eq!(aggregation.eoa().get(), start);
            assert_eq!(
                aggregation.unused().collect::<Vec<_>>(),
                [
                    Extent::new(RelativeAddress::new(start - 2096), ByteLength::new(48)).unwrap(),
                    Extent::new(RelativeAddress::new(start - 1984), ByteLength::new(1984)).unwrap(),
                ]
            );
            (aggregation, 64)
        }
    };
    let before = aggregation;
    let mut control = aggregation;
    let mut released = Vec::new();
    let placement = control
        .reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(
                NonZeroByteLength::new(size).unwrap(),
                AllocationClass::Metadata,
            ),
            |eoa, extent| {
                released.push((eoa, extent));
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(placement.address(), base + start);
    assert_eq!(placement.len(), size);
    assert_eq!(control.eoa().get(), start + 2048);
    assert_eq!(
        released,
        match windows {
            AggregateWindows::Empty => Vec::new(),
            AggregateWindows::Occupied => vec![(
                RelativeAddress::new(start + 2048),
                Extent::new(RelativeAddress::new(start - 2096), ByteLength::new(48)).unwrap()
            )],
        }
    );
    let mut releases = 0;
    let error = aggregation
        .reserve_with(
            offsets,
            addresses,
            ReservationRequest::new(
                NonZeroByteLength::new(size).unwrap(),
                AllocationClass::Metadata,
            ),
            |_, _| {
                releases += 1;
                Ok(true)
            },
        )
        .unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::AddressTooLarge {
        address, offset_size,
    }) if address == undefined + 1024 - base && offset_size == offsets.get()),
        "{error:?}"
    );
    assert_eq!(aggregation, before);
    assert_eq!(releases, 0);
}

#[rstest]
#[case::segregation(
    &[(AllocationClass::Metadata, 64), (AllocationClass::Raw, 64), (AllocationClass::Metadata, 64)],
    &[0, 2048, 64], 4096
)]
#[case::refill(
    &[(AllocationClass::Raw, 1024), (AllocationClass::Raw, 1024), (AllocationClass::Raw, 64)],
    &[0, 1024, 2048], 4096
)]
#[case::large_direct(&[(AllocationClass::Raw, 4096)], &[0], 4096)]
#[case::large_extension(
    &[(AllocationClass::Raw, 64), (AllocationClass::Raw, 4096)], &[0, 64], 6144
)]
fn staged_reservations_use_classic_windows(
    #[case] requests: &[(AllocationClass, usize)],
    #[case] offsets: &[u64],
    #[case] reserved: u64,
    #[values(0, 512, 4096)] userblock: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("windows.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(userblock).unwrap());
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let start = engine.image.len();
    for ((class, length), offset) in requests.iter().zip(offsets) {
        let bytes = vec![19; *length];
        let placement = engine.reserve(*length as u64, *class).unwrap();
        assert_eq!(placement.address(), start + offset);
        let address = engine.place(placement, &bytes).unwrap();
        assert_eq!(
            engine.image().read_exact_at(address, *length).unwrap(),
            bytes
        );
    }
    assert_eq!(engine.image.len(), start + reserved);
    let state = engine.aggregation.unwrap();
    assert_eq!(
        state.eoa(),
        RelativeAddress::new(start + reserved - userblock)
    );
    assert_eq!(
        engine.reusable_space_stats().unwrap().reusable_free_bytes(),
        state.unused().map(|extent| extent.len().get()).sum::<u64>()
    );
}

#[test]
fn aggregate_tail_release_preserves_committed_data() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("close.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::default(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    let mut dataset = DatasetBuilder::new("");
    dataset.with_data::<i32>(&[11; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/values").unwrap(), dataset)
        .unwrap();
    engine.commit().unwrap();
    let before = engine.image.len();
    let tail = engine
        .aggregation
        .unwrap()
        .unused()
        .find(|extent| extent.end() == RelativeAddress::new(before))
        .unwrap();
    disk_log::start_write_ranges(1);
    engine.finalize_persist().unwrap();
    assert_eq!(
        engine.image.len(),
        engine
            .address_map()
            .to_physical(tail.start())
            .unwrap()
            .get()
    );
    assert_eq!(
        engine.context.superblock().eof_address().get(),
        engine
            .address_map()
            .to_physical(tail.start())
            .unwrap()
            .get()
    );
    assert!(engine.aggregation.unwrap().unused().next().is_none());
    let order = disk_log::take_write_ranges();
    assert_eq!(order.last().unwrap().0, engine.context.signature().get());
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().read::<i32>().unwrap(),
        [11; 16]
    );
    assert_eq!(file.persisted_free_sections().unwrap(), None);
}

#[rstest]
fn overflowing_aggregate_reservation_keeps_state(
    #[values(AllocationClass::Metadata, AllocationClass::Raw)] class: AllocationClass,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("overflow.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let state = engine.aggregation;
    let end = engine.image.len();
    let error = engine.reserve(u64::MAX, class).unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::OffsetOverflow { offset, length }) if offset == end && length == u64::MAX),
        "{error:?}"
    );
    assert_eq!(engine.aggregation, state);
    assert_eq!(engine.image.len(), end);
}

#[test]
fn immediate_growth_keeps_previous_reserves_disjoint() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("interleaved.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder
        .create_dataset("append")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_shape(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let mut staged = DatasetBuilder::new("");
    staged.with_data::<i32>(&[41; 16]);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("/first").unwrap(), staged)
        .unwrap();
    engine.commit().unwrap();
    let before = engine.image.len();
    let policy = engine.aggregation.unwrap();
    let raw = policy.policy.unused(AllocationClass::Raw).unwrap();
    engine.append_inplace_i32("append", &[5, 6, 7, 8]).unwrap();
    assert_eq!(engine.image.len(), before);
    let after = engine.aggregation.unwrap();
    assert_eq!(
        after.policy.unused(AllocationClass::Metadata),
        policy.policy.unused(AllocationClass::Metadata)
    );
    assert_eq!(
        after.policy.unused(AllocationClass::Raw).unwrap().start(),
        raw.start().checked_add(16).unwrap()
    );
    engine
        .create_group(&ObjectPathBuf::parse("/second").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let ownership = engine.storage_snapshot();
    assert_eq!(ownership.physical_size, ownership.logical_size);
    engine.finalize_persist().unwrap();
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("append").unwrap().read::<i32>().unwrap(),
        (1..=8).collect::<Vec<_>>()
    );
    assert_eq!(file.root().groups().unwrap(), ["second"]);
}

#[test]
fn unused_metadata_len_reports_remaining_metadata_window_bytes() {
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let mut aggregation = AggregateSpace::new(RelativeAddress::new(512));
    assert_eq!(aggregation.unused_metadata_len(), 0);
    aggregation
        .reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(NonZeroByteLength::new(64).unwrap(), AllocationClass::Raw),
            |_, _| panic!("initial raw reservation releases no spare"),
        )
        .unwrap();
    assert_eq!(aggregation.unused_metadata_len(), 0);
    aggregation
        .reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            ),
            |_, _| panic!("initial metadata reservation releases no spare"),
        )
        .unwrap();
    assert_eq!(aggregation.unused_metadata_len(), 1_984);
    aggregation
        .reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(
                NonZeroByteLength::new(1_984).unwrap(),
                AllocationClass::Metadata,
            ),
            |_, _| panic!("exact metadata refill releases no spare"),
        )
        .unwrap();
    assert_eq!(aggregation.unused_metadata_len(), 0);
}

#[test]
fn synchronize_eoa_advances_or_preserves_aggregate_end() {
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let mut aggregation = AggregateSpace::new(RelativeAddress::new(1_024));
    aggregation.synchronize_eoa(RelativeAddress::new(512));
    assert_eq!(aggregation.eoa(), RelativeAddress::new(1_024));
    aggregation.synchronize_eoa(RelativeAddress::new(4_096));
    assert_eq!(aggregation.eoa(), RelativeAddress::new(4_096));
    let placement = aggregation
        .reserve_with(
            OffsetWidth::Eight,
            addresses,
            ReservationRequest::new(
                NonZeroByteLength::new(64).unwrap(),
                AllocationClass::Metadata,
            ),
            |_, _| panic!("first metadata reservation releases no spare"),
        )
        .unwrap();
    assert_eq!(placement.address(), 4_096);
    assert_eq!(aggregation.eoa(), RelativeAddress::new(6_144));
}

#[rstest]
fn without_spare_clears_aggregate_windows_and_marks_managers_dirty(
    #[values(false, true)] confirmed: bool,
) {
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let mut aggregation = AggregateSpace::new(RelativeAddress::new(512));
    for class in [AllocationClass::Metadata, AllocationClass::Raw] {
        aggregation
            .reserve_with(
                OffsetWidth::Eight,
                addresses,
                ReservationRequest::new(NonZeroByteLength::new(64).unwrap(), class),
                |_, _| panic!("initial reservation releases no spare"),
            )
            .unwrap();
    }
    aggregation.publication_confirmed = confirmed;
    assert_eq!(aggregation.unused().count(), 2);
    assert!(!aggregation.manager_dirty);
    let cleared = aggregation.without_spare();
    assert_eq!(cleared.unused().count(), 0);
    assert_eq!(cleared.unused_metadata_len(), 0);
    assert!(cleared.manager_dirty);
    assert_eq!(cleared.eoa(), aggregation.eoa());
    assert_eq!(cleared.publication_confirmed, confirmed);
}

#[test]
fn place_extends_aggregate_window_in_chunked_writes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("chunked-padding.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::aggr());
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let start = engine.image.len();
    let placement = engine.reserve(64, AllocationClass::Raw).unwrap();
    disk_log::start_write_ranges(1);
    let address = engine.place(placement, &[17; 64]).unwrap();
    let writes = disk_log::take_write_ranges();
    assert_eq!(address, start);
    assert_eq!(engine.image.len(), start + 2_048);
    assert_eq!(writes, vec![(start, 64), (start + 64, 1_984)]);
    assert_eq!(engine.image().read_exact_at(start, 64).unwrap(), [17; 64]);
    assert_eq!(
        engine.image().read_exact_at(start + 64, 1_984).unwrap(),
        vec![0; 1_984]
    );
    drop(engine);
}

#[derive(Clone, Copy, Debug)]
enum AggregateWindows {
    Empty,
    Occupied,
}
