//! Huge-object ownership and read crosschecks against libhdf5.

#![cfg(test)]

use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_engine::__private::reader::FileExt as _;
use hdf5_pure_format::__private::{FormatWidths, FractalHeapHeader, FractalHeapIdLayout};
use test_util_hdf5::heap_allocations::{AllocationKind, Heap};

use crate::access_mode::AccessMode;
use crate::address::RelativeAddress;
use crate::convert::Narrow as _;
use crate::fractal_heap;
use crate::fractal_heap::HeapObjectReader;
use crate::fractal_heap::HeapSource;
use crate::fractal_heap_storage::{self, FractalHeapAllocation};
use crate::source::OriginalSource as _;
use crate::width::{LengthWidth, OffsetWidth};

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest::rstest]
#[case::indirect_zero(false, 0)]
#[case::indirect_relocated(false, 512)]
#[case::direct_zero(true, 0)]
#[case::direct_relocated(true, 512)]
fn c_written_filtered_huge_objects_have_exact_storage_and_contents(
    #[case] direct: bool,
    #[case] base: usize,
) {
    let path = test_util::temp::temp_path("filtered_huge.h5");
    test_util_hdf5::native::fractal_heap::write_filtered_huge(&path, direct);
    let mut bytes = vec![0; base];
    bytes.extend_from_slice(&std::fs::read(&path).unwrap());
    let file = crate::File::from_bytes(bytes.clone()).unwrap();
    let address = file.dataset("heap_address").unwrap().read::<u64>().unwrap()[0];
    let id = file.dataset("heap_id").unwrap().read::<u8>().unwrap();
    let image = &bytes[base..];
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let header = FractalHeapHeader::parse_at(image, address.to_usize().unwrap(), widths).unwrap();
    let inspected = Heap::new(image, address, &header);
    let expected: Vec<_> = inspected
        .allocations
        .iter()
        .map(|item| {
            let (at, length) = item.extent();
            let kind = match item.kind() {
                AllocationKind::Header => FractalHeapAllocation::Header,
                AllocationKind::HugeIndex => FractalHeapAllocation::HugeObjectIndex,
                AllocationKind::HugeObject => FractalHeapAllocation::HugeObject,
                AllocationKind::DirectBlock
                | AllocationKind::IndirectBlock
                | AllocationKind::ManagerHeader
                | AllocationKind::ManagerSectionList => {
                    panic!("unexpected heap allocation: {:?}", item.kind())
                }
            };
            (
                NonEmptyRange::new(RelativeAddress::new(at), NonZeroU64::new(length).unwrap())
                    .unwrap(),
                kind,
            )
        })
        .collect();
    let expected_allocations = expected;
    let expected: Vec<_> = (0..12_000)
        .map(|index| u8::try_from(index % 251).unwrap())
        .collect();
    file.borrow_opened_source(|opened| {
        let physical = opened.physical_view();
        let stored = physical.stored();
        let storage = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &stored,
            RelativeAddress::new(address),
            widths,
        )
        .unwrap();
        assert_eq!(storage.allocations(), expected_allocations);
        let (actual, range) = fractal_heap::read_header_and_range_from_source(
            &HeapSource::new(&stored),
            RelativeAddress::new(address),
            widths,
        )
        .unwrap();
        assert_eq!(actual, header);
        assert_eq!(range.start().get(), base.to_u64() + address);
        let id = FractalHeapIdLayout::new(&header, OffsetWidth::Eight, LengthWidth::Eight)
            .parse(&id)
            .unwrap();
        assert_eq!(
            HeapObjectReader::new(
                HeapSource::new(&stored),
                header.clone(),
                RelativeAddress::new(address),
                AccessMode::ReadOnly,
                widths,
            )
            .read(id)
            .unwrap(),
            expected,
        );
        let resident = opened.physical_view().resident().unwrap().stored().unwrap();
        let storage = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &resident,
            RelativeAddress::new(address),
            widths,
        )
        .unwrap();
        assert_eq!(storage.allocations(), expected_allocations);
        assert_eq!(
            HeapObjectReader::new(
                HeapSource::resident(resident),
                header.clone(),
                RelativeAddress::new(address),
                AccessMode::ReadOnly,
                widths,
            )
            .read(id)
            .unwrap(),
            expected,
        );
    })
    .unwrap();
    file.close().unwrap();
}
