//! Shared ownership proof for version 2 B-tree indexes attached to dense storage.

use alloc::vec::Vec;

use hdf5_pure_core::__private::{NonEmptyRange, ReadAt};
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::FormatWidths;

use crate::btree_v2;

/// One version 2 B-tree identified as part of a dense-storage owner's index set.
#[derive(Clone, Copy)]
pub(crate) struct DenseIndex {
    address: RelativeAddress,
    expected_tree_type: u8,
}

impl DenseIndex {
    /// Pairs an index address with the client type its owner requires.
    pub(crate) const fn new(address: RelativeAddress, expected_tree_type: u8) -> Self {
        Self {
            address,
            expected_tree_type,
        }
    }
}

/// Returns disjoint index allocations in stored-address order.
///
/// Reads each index through [`ReadAt::read_metadata`] and checks its client type.
/// Rejects allocations that contain `heap_header`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeNodeType`] if an index has the wrong client type, and
/// [`FormatError::InvalidBTreeV2Signature`] if allocations overlap or contain `heap_header`.
/// Returns errors from metadata reads, allocation bounds, or B-tree parsing.
pub(crate) fn collect_dense_index_storage_extents_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    heap_header: RelativeAddress,
    indexes: impl IntoIterator<Item = DenseIndex>,
    widths: FormatWidths,
) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError> {
    collect_index_storage(heap_header, indexes, |index| {
        let DenseIndex {
            address,
            expected_tree_type,
        } = index;
        let header = BTreeV2Header::parse_from_source(source, address, widths)?;
        if header.tree_type != expected_tree_type {
            return Err(FormatError::InvalidBTreeNodeType(header.tree_type));
        }
        btree_v2::collect_btree_v2_storage_extents(source, address, widths)
    })
}

/// Returns disjoint index allocations in stored-address order.
///
/// Rejects allocations that contain `heap_header`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidBTreeV2Signature`] if allocations overlap or contain
/// `heap_header`, and errors from `collect`.
fn collect_index_storage(
    heap_header: RelativeAddress,
    indexes: impl IntoIterator<Item = DenseIndex>,
    mut collect: impl FnMut(DenseIndex) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError>,
) -> Result<Vec<NonEmptyRange<RelativeAddress>>, FormatError> {
    let mut extents = Vec::new();
    for index in indexes {
        extents.extend(collect(index)?);
    }

    extents.sort_unstable();
    if extents
        .windows(2)
        .any(|pair| pair[0].end() > pair[1].start())
        || extents
            .iter()
            .any(|extent| extent.start() <= heap_header && heap_header < extent.end())
    {
        return Err(FormatError::InvalidBTreeV2Signature);
    }
    Ok(extents)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::num::NonZeroU64;

    use hdf5_pure_core::__private::BaseAddressExt;
    use hdf5_pure_core::__private::RelativeAddressExt;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_format::__private::Narrow;
    use hdf5_pure_format::__private::{BTREE_V2_LINK_CREATION_ORDER, BTREE_V2_LINK_NAME};
    use test_util::btree::v2 as btree_v2;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::AddressMap;
    use crate::address::ImageFormat;
    use crate::view::PhysicalView;
    use crate::view::StoredView;

    const WIDTHS: Widths = Widths::EIGHT;
    const FORMAT_WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    const NODE_SIZE: u64 = 512;
    const RECORD_SIZE: u16 = 16;

    fn zero_base_view(file: &[u8]) -> StoredView<&[u8]> {
        PhysicalView::with_format(
            file,
            ImageFormat::new(
                FORMAT_WIDTHS,
                AddressMap::from_effective_base(BaseAddress::ZERO),
            ),
        )
        .stored()
    }

    fn place_index_tree(
        file: &mut [u8],
        header_at: usize,
        root_at: usize,
        tree_type: u8,
    ) -> Vec<NonEmptyRange<RelativeAddress>> {
        let record = vec![0; usize::from(RECORD_SIZE)];
        let leaf = btree_v2::leaf(tree_type, &[record]);
        let header =
            btree_v2::Header::new(tree_type, RECORD_SIZE, u64::try_from(root_at).unwrap(), 1)
                .build(WIDTHS);
        file[header_at..header_at + header.len()].copy_from_slice(&header);
        file[root_at..root_at + leaf.len()].copy_from_slice(&leaf);
        vec![
            NonEmptyRange::new(
                RelativeAddress::new(u64::try_from(header_at).unwrap()),
                NonZeroU64::new(u64::try_from(header.len()).unwrap()).unwrap(),
            )
            .unwrap(),
            NonEmptyRange::new(
                RelativeAddress::new(u64::try_from(root_at).unwrap()),
                NonZeroU64::new(NODE_SIZE).unwrap(),
            )
            .unwrap(),
        ]
    }

    #[test]
    fn collects_name_and_creation_order_indexes() {
        let mut file = vec![0; 0x1000];
        let mut expected = place_index_tree(&mut file, 0x100, 0x200, BTREE_V2_LINK_NAME);
        expected.extend(place_index_tree(
            &mut file,
            0x500,
            0x600,
            BTREE_V2_LINK_CREATION_ORDER,
        ));
        expected.sort_unstable();

        let extents = collect_dense_index_storage_extents_from_source(
            &zero_base_view(&file),
            RelativeAddress::new(0x80),
            [
                DenseIndex::new(RelativeAddress::new(0x100), BTREE_V2_LINK_NAME),
                DenseIndex::new(RelativeAddress::new(0x500), BTREE_V2_LINK_CREATION_ORDER),
            ],
            FORMAT_WIDTHS,
        )
        .unwrap();

        assert_eq!(extents, expected);
    }

    #[test]
    fn rejects_an_unexpected_client_type() {
        let mut file = vec![0; 0x800];
        place_index_tree(&mut file, 0x100, 0x200, BTREE_V2_LINK_CREATION_ORDER);

        let err = collect_dense_index_storage_extents_from_source(
            &zero_base_view(&file),
            RelativeAddress::new(0x80),
            [DenseIndex::new(
                RelativeAddress::new(0x100),
                BTREE_V2_LINK_NAME,
            )],
            FORMAT_WIDTHS,
        )
        .unwrap_err();

        assert_eq!(
            err,
            FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_CREATION_ORDER)
        );
    }

    #[test]
    fn rejects_overlapping_index_allocations() {
        let mut file = vec![0; 0x800];
        place_index_tree(&mut file, 0x100, 0x200, BTREE_V2_LINK_NAME);
        let index = DenseIndex::new(RelativeAddress::new(0x100), BTREE_V2_LINK_NAME);

        let err = collect_dense_index_storage_extents_from_source(
            &zero_base_view(&file),
            RelativeAddress::new(0x80),
            [index, index],
            FORMAT_WIDTHS,
        )
        .unwrap_err();

        assert_eq!(err, FormatError::InvalidBTreeV2Signature);
    }

    #[test]
    fn rejects_an_index_containing_the_heap_header() {
        let mut file = vec![0; 0x800];
        place_index_tree(&mut file, 0x100, 0x200, BTREE_V2_LINK_NAME);

        let err = collect_dense_index_storage_extents_from_source(
            &zero_base_view(&file),
            RelativeAddress::new(0x100),
            [DenseIndex::new(
                RelativeAddress::new(0x100),
                BTREE_V2_LINK_NAME,
            )],
            FORMAT_WIDTHS,
        )
        .unwrap_err();

        assert_eq!(err, FormatError::InvalidBTreeV2Signature);
    }

    #[test]
    fn a_truncated_later_index_fails_the_set_atomically() {
        let mut file = vec![0; 0x900];
        place_index_tree(&mut file, 0x100, 0x200, BTREE_V2_LINK_NAME);
        let root_at = 0x880usize;
        let header = btree_v2::Header::new(
            BTREE_V2_LINK_CREATION_ORDER,
            RECORD_SIZE,
            u64::try_from(root_at).unwrap(),
            1,
        )
        .build(WIDTHS);
        file[0x500..0x500 + header.len()].copy_from_slice(&header);
        let available = file.len();

        let err = collect_dense_index_storage_extents_from_source(
            &zero_base_view(&file),
            RelativeAddress::new(0x80),
            [
                DenseIndex::new(RelativeAddress::new(0x100), BTREE_V2_LINK_NAME),
                DenseIndex::new(RelativeAddress::new(0x500), BTREE_V2_LINK_CREATION_ORDER),
            ],
            FORMAT_WIDTHS,
        )
        .unwrap_err();

        assert_eq!(
            err,
            FormatError::UnexpectedSourceEof {
                expected: root_at.to_u64() + NODE_SIZE,
                available: available.to_u64(),
            }
        );
    }
}
