use alloc::format;
use alloc::string::ToString as _;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::NonEmptyRange;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use test_util::fractal_heap;
use test_util_hdf5::heap_allocations::{AllocationKind, Heap};

use crate::address::{AddressMap, BaseAddress, RelativeAddress};
use crate::fractal_heap_storage::{self, FractalHeapAllocation};
use crate::source::{self, BytesSource};
use crate::width::{LengthWidth, OffsetWidth};
use crate::{AttrValue, FileBuilder};

const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

fn allocation(
    start: u64,
    len: u64,
    kind: FractalHeapAllocation,
) -> (NonEmptyRange<RelativeAddress>, FractalHeapAllocation) {
    (
        NonEmptyRange::new(RelativeAddress::new(start), NonZeroU64::new(len).unwrap()).unwrap(),
        kind,
    )
}

#[rstest::rstest]
#[case::direct_root(false)]
#[case::nested_indirect_root(true)]
fn pure_written_managed_heaps_have_exact_allocations(#[case] nested: bool) {
    let mut builder = FileBuilder::new();
    for index in 0..if nested { 12 } else { 9 } {
        let value = if nested {
            AttrValue::AsciiString(
                char::from(b'a' + u8::try_from(index).unwrap())
                    .to_string()
                    .repeat(64_000),
            )
        } else {
            AttrValue::I64(index)
        };
        let attr_name = if nested {
            format!("a{index:04}")
        } else {
            format!("a{index}")
        };
        builder.set_attr(&attr_name, value);
    }
    builder.create_dataset("x").with_data::<f64>(&[1.0]);
    let file = builder.finish().unwrap();
    let heaps = fractal_heap::header_offsets(&file);
    assert_eq!(heaps.len(), 1);
    let address = u64::try_from(heaps[0]).unwrap();
    let header = FractalHeapHeader::parse_at(&file, heaps[0], FORMAT_WIDTHS).unwrap();
    assert!(header.managed_objects_count > 0);
    assert_eq!(header.huge_objects_count, 0);
    assert_eq!(
        header.managed_block_free_space_manager_address.get(),
        u64::MAX
    );
    assert_eq!(header.current_rows_in_root_indirect_block > 0, nested);
    let inspected = Heap::new(&file, address, &header);
    if nested {
        assert!(
            inspected
                .allocations
                .iter()
                .filter(|allocation| allocation.kind() == AllocationKind::IndirectBlock)
                .count()
                >= 2,
            "the fixture contains a nested indirect block"
        );
    }
    let expected = inspected.allocations.iter().map(|item| {
        let (address, length) = item.extent();
        allocation(
            address,
            length,
            match item.kind() {
                AllocationKind::Header => FractalHeapAllocation::Header,
                AllocationKind::DirectBlock => FractalHeapAllocation::DirectBlock,
                AllocationKind::IndirectBlock => FractalHeapAllocation::IndirectBlock,
                kind @ (AllocationKind::HugeIndex
                | AllocationKind::HugeObject
                | AllocationKind::ManagerHeader
                | AllocationKind::ManagerSectionList) => {
                    panic!("unexpected managed fixture allocation: {kind:?}")
                }
            },
        )
    });
    let actual = fractal_heap_storage::collect_fractal_heap_storage_from_source(
        &source::stored_view(
            &BytesSource::new(&file),
            AddressMap::from_effective_base(BaseAddress::ZERO),
        ),
        RelativeAddress::new(address),
        FORMAT_WIDTHS,
    )
    .unwrap();
    assert!(
        actual.allocations().iter().copied().eq(expected),
        "{:?} != {:?}",
        actual.allocations(),
        inspected.allocations
    );
}
