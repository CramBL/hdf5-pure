use rstest::rstest;

use super::{DenseAttrCreationOrder, EncodedDenseAttrs};
use crate::attribute_message::write::AttributeBody;
use crate::codec::Encode as _;
use crate::dense_attribute_write::{
    plan::{DENSE_ATTR_LENGTH_WIDTH, DENSE_ATTR_OFFSET_WIDTH},
    test_support,
};
use crate::error::FormatError;
use crate::width::FormatWidths;

#[rstest]
#[case::missing_index(vec![1], 9, false,
    FormatError::Internal("a tracked attribute set needs one creation index per attribute".into()))]
#[case::extra_index(vec![1, 2, 3], 9, true,
    FormatError::Internal("a tracked attribute set needs one creation index per attribute".into()))]
#[case::duplicate_index(vec![3, 3], 9, true,
    FormatError::DuplicateAttributeCreationIndex(3))]
#[case::duplicate_unindexed(vec![3, 3], 9, false,
    FormatError::DuplicateAttributeCreationIndex(3))]
#[case::counter_equals_index(vec![1, 3], 3, true,
    FormatError::InvalidAttributeCreationCounter { index: 3, next: 3 })]
#[case::counter_below_index(vec![1, 3], 2, false,
    FormatError::InvalidAttributeCreationCounter { index: 3, next: 2 })]
fn encoded_dense_attrs_reject_incoherent_creation_metadata(
    #[case] indices: Vec<u16>,
    #[case] max: u16,
    #[case] indexed: bool,
    #[case] expected: FormatError,
) {
    let attrs = [
        test_support::metadata_attribute("a", 1),
        test_support::metadata_attribute("b", 2),
    ];
    assert_eq!(
        EncodedDenseAttrs::new(
            FormatWidths {
                offsets: DENSE_ATTR_OFFSET_WIDTH,
                lengths: DENSE_ATTR_LENGTH_WIDTH
            },
            &attrs,
            DenseAttrCreationOrder::Tracked {
                indices,
                max,
                indexed
            }
        )
        .unwrap_err(),
        expected,
    );
}

#[rstest]
#[case::tracked_and_indexed(true)]
#[case::tracked_without_index(false)]
fn encoded_dense_attrs_preserve_index_gaps_and_counter(#[case] indexed: bool) {
    let attrs = [
        test_support::metadata_attribute("a", 1),
        test_support::metadata_attribute("b", 2),
    ];
    let encoded = EncodedDenseAttrs::new(
        FormatWidths {
            offsets: DENSE_ATTR_OFFSET_WIDTH,
            lengths: DENSE_ATTR_LENGTH_WIDTH,
        },
        &attrs,
        DenseAttrCreationOrder::Tracked {
            indices: vec![7, 2],
            max: u16::MAX,
            indexed,
        },
    )
    .unwrap();
    assert_eq!(encoded.indexes.next_index, Some(u16::MAX));
    assert_eq!(encoded.indexes.indexed, indexed);
    assert_eq!(
        encoded
            .attributes
            .iter()
            .map(super::EncodedDenseAttribute::creation_index)
            .collect::<Vec<_>>(),
        vec![7, 2]
    );
    assert_eq!(
        encoded
            .attributes
            .iter()
            .map(|a| a.bytes().to_vec())
            .collect::<Vec<_>>(),
        attrs
            .iter()
            .map(|a| {
                AttributeBody::v3(
                    a,
                    FormatWidths {
                        offsets: DENSE_ATTR_OFFSET_WIDTH,
                        lengths: DENSE_ATTR_LENGTH_WIDTH,
                    },
                )
                .unwrap()
                .to_bytes()
                .unwrap()
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        encoded.indexes.corder_order,
        if indexed { vec![1, 0] } else { vec![] }
    );
}

#[test]
fn encoded_dense_attrs_preserve_untracked_positions() {
    let attrs = [
        test_support::metadata_attribute("b", 1),
        test_support::metadata_attribute("a", 2),
    ];
    let encoded = EncodedDenseAttrs::new(
        FormatWidths {
            offsets: DENSE_ATTR_OFFSET_WIDTH,
            lengths: DENSE_ATTR_LENGTH_WIDTH,
        },
        &attrs,
        DenseAttrCreationOrder::Untracked,
    )
    .unwrap();
    assert_eq!(encoded.indexes.next_index, None);
    assert!(!encoded.indexes.indexed);
    assert!(encoded.indexes.corder_order.is_empty());
    assert_eq!(
        encoded
            .attributes
            .iter()
            .map(super::EncodedDenseAttribute::creation_index)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn encoded_dense_attrs_reject_duplicate_names() {
    let attrs = [
        test_support::metadata_attribute("duplicate", 1),
        test_support::metadata_attribute("duplicate", 2),
    ];
    assert_eq!(
        EncodedDenseAttrs::new(
            FormatWidths {
                offsets: DENSE_ATTR_OFFSET_WIDTH,
                lengths: DENSE_ATTR_LENGTH_WIDTH
            },
            &attrs,
            DenseAttrCreationOrder::Untracked
        )
        .unwrap_err(),
        FormatError::DuplicateAttributeName("duplicate".into())
    );
}

#[rstest]
#[case::untracked(DenseAttrCreationOrder::Untracked, None, false)]
#[case::tracked(DenseAttrCreationOrder::Tracked { indices: vec![], max: 17, indexed: true }, Some(17), true)]
fn encoded_dense_attrs_preserve_empty_set_metadata(
    #[case] creation: DenseAttrCreationOrder,
    #[case] next: Option<u16>,
    #[case] indexed: bool,
) {
    let encoded = EncodedDenseAttrs::new(
        FormatWidths {
            offsets: DENSE_ATTR_OFFSET_WIDTH,
            lengths: DENSE_ATTR_LENGTH_WIDTH,
        },
        &[],
        creation,
    )
    .unwrap();
    assert!(encoded.attributes.is_empty());
    assert!(encoded.indexes.order.is_empty());
    assert!(encoded.indexes.corder_order.is_empty());
    assert_eq!(encoded.indexes.next_index, next);
    assert_eq!(encoded.indexes.indexed, indexed);
}
