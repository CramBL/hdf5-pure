use core::cmp::Ordering;
use core::hash::{Hash, Hasher as _};
use std::hash::DefaultHasher;

use hdf5_pure_core::{Dataspace, DataspaceType, FormatError, MaxExtent};
use rstest::rstest;

#[test]
fn max_extent_has_eight_byte_representation() {
    const {
        assert!(size_of::<MaxExtent>() == 8);
    }
    assert_eq!(size_of::<MaxExtent>(), 8);
}

#[test]
fn max_extent_constructors_and_queries_evaluate_in_const() {
    const ZERO_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(0);
    const LARGEST_FINITE_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(u64::MAX - 1);
    const INVALID_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(u64::MAX);
    const UNLIMITED: MaxExtent = MaxExtent::unlimited();
    const UNLIMITED_SIZE: Option<u64> = UNLIMITED.size();
    const UNLIMITED_FLAG: bool = UNLIMITED.is_unlimited();

    const {
        assert!(UNLIMITED_SIZE.is_none());
        assert!(UNLIMITED_FLAG);
    }

    let zero = ZERO_RESULT.unwrap();
    let largest_finite = LARGEST_FINITE_RESULT.unwrap();
    assert_eq!(zero.size(), Some(0));
    assert!(!zero.is_unlimited());
    assert_eq!(largest_finite.size(), Some(u64::MAX - 1));
    assert!(!largest_finite.is_unlimited());
    assert_eq!(UNLIMITED.size(), None);
    assert!(UNLIMITED.is_unlimited());
    assert_eq!(INVALID_RESULT, Err(FormatError::InvalidMaxExtent));
    assert_eq!(
        FormatError::InvalidMaxExtent.to_string(),
        "finite maximum extent equals the unlimited marker"
    );
}

#[rstest]
#[case::zero(0)]
#[case::one(1)]
#[case::u16_max(u64::from(u16::MAX))]
#[case::u32_max(u64::from(u32::MAX))]
#[case::largest_finite(u64::MAX - 1)]
fn max_extent_fixed_accepts_every_finite_size(#[case] size: u64) {
    let extent = MaxExtent::fixed(size).unwrap();
    assert_eq!(extent.size(), Some(size));
    assert!(!extent.is_unlimited());
    assert_eq!(extent.cmp(&MaxExtent::unlimited()), Ordering::Less);
}

#[test]
fn max_extent_orders_every_finite_value_before_unlimited() {
    let ordered = [
        MaxExtent::fixed(0).unwrap(),
        MaxExtent::fixed(1).unwrap(),
        MaxExtent::fixed(10).unwrap(),
        MaxExtent::fixed(u64::MAX - 2).unwrap(),
        MaxExtent::fixed(u64::MAX - 1).unwrap(),
        MaxExtent::unlimited(),
    ];

    for pair in ordered.windows(2) {
        assert_eq!(pair[0].cmp(&pair[1]), Ordering::Less);
        assert_eq!(pair[1].cmp(&pair[0]), Ordering::Greater);
        assert_eq!(pair[0].cmp(&pair[0]), Ordering::Equal);
    }
    assert_eq!(
        MaxExtent::unlimited().cmp(&MaxExtent::unlimited()),
        Ordering::Equal
    );
}

#[test]
fn max_extent_hash_matches_equality() {
    let values = [
        MaxExtent::fixed(0).unwrap(),
        MaxExtent::fixed(7).unwrap(),
        MaxExtent::fixed(u64::MAX - 1).unwrap(),
        MaxExtent::unlimited(),
    ];

    for value in values {
        assert_eq!(value, value);
        assert_eq!(hash_of(value), hash_of(value));
    }
    assert_eq!(
        hash_of(MaxExtent::fixed(7).unwrap()),
        hash_of(MaxExtent::fixed(7).unwrap())
    );
    assert_eq!(
        hash_of(MaxExtent::unlimited()),
        hash_of(MaxExtent::unlimited())
    );
}

#[test]
fn dataspace_scalar_and_null_distinguish_cardinality_and_emptiness() {
    const fn space_type_of(space: &Dataspace) -> DataspaceType {
        space.space_type()
    }

    const SCALAR: Dataspace = Dataspace::scalar();
    const NULL: Dataspace = Dataspace::null();

    assert_eq!(space_type_of(&SCALAR), DataspaceType::Scalar);
    assert_eq!(SCALAR.rank(), 0);
    assert!(SCALAR.dimensions().is_empty());
    assert_eq!(SCALAR.max_dimensions(), None);
    assert_eq!(SCALAR.unlimited_dimensions(), 0);
    assert!(!SCALAR.is_empty());
    assert_eq!(SCALAR.num_elements(), Ok(1));

    assert_eq!(space_type_of(&NULL), DataspaceType::Null);
    assert_eq!(NULL.rank(), 0);
    assert!(NULL.dimensions().is_empty());
    assert_eq!(NULL.max_dimensions(), None);
    assert_eq!(NULL.unlimited_dimensions(), 0);
    assert!(NULL.is_empty());
    assert_eq!(NULL.num_elements(), Ok(0));
}

#[test]
fn dataspace_type_hashes_consistently_with_equality() {
    for kind in [
        DataspaceType::Scalar,
        DataspaceType::Simple,
        DataspaceType::Null,
    ] {
        assert_eq!(kind, kind);
        assert_eq!(hash_of(kind), hash_of(kind));
    }
}

#[rstest]
#[case::scalar_with_rank(DataspaceType::Scalar, vec![1], FormatError::InvalidDataspaceRank { space_type: 0, rank: 1 })]
#[case::null_with_rank(DataspaceType::Null, vec![2, 3], FormatError::InvalidDataspaceRank { space_type: 2, rank: 2 })]
#[case::simple_rank_zero(DataspaceType::Simple, vec![], FormatError::InvalidDataspaceRank { space_type: 1, rank: 0 })]
fn dataspace_new_rejects_mismatched_space_type_and_rank(
    #[case] space_type: DataspaceType,
    #[case] dimensions: Vec<u64>,
    #[case] expected: FormatError,
) {
    assert_eq!(Dataspace::new(space_type, dimensions, None), Err(expected));
}

#[rstest]
#[case::scalar_with_maxima(DataspaceType::Scalar)]
#[case::null_with_maxima(DataspaceType::Null)]
fn dataspace_new_rejects_nonempty_max_dimensions_for_rank_zero(#[case] space_type: DataspaceType) {
    assert_eq!(
        Dataspace::new(space_type, vec![], Some(vec![MaxExtent::unlimited()])),
        Err(FormatError::InvalidDataspaceDimensionCount {
            rank: 0,
            dimensions: 0,
            maximum_dimensions: Some(1),
        })
    );
}

#[test]
fn dataspace_simple_validates_maxima_length_and_bounds() {
    assert_eq!(
        Dataspace::simple(vec![3, 5], Some(vec![MaxExtent::unlimited()])),
        Err(FormatError::InvalidDataspaceDimensionCount {
            rank: 2,
            dimensions: 2,
            maximum_dimensions: Some(1),
        })
    );
    assert_eq!(
        Dataspace::simple(vec![3, u64::MAX], None),
        Err(FormatError::DatasetDimensionUnlimited { dimension: 1 })
    );
    assert_eq!(
        Dataspace::simple(
            vec![3, 5],
            Some(vec![
                MaxExtent::fixed(4).unwrap(),
                MaxExtent::fixed(2).unwrap(),
            ]),
        ),
        Err(FormatError::DataspaceMaximumTooSmall {
            dimension: 1,
            current: 5,
            maximum: 2,
        })
    );

    let space = Dataspace::simple(
        vec![3, 5],
        Some(vec![MaxExtent::unlimited(), MaxExtent::fixed(5).unwrap()]),
    )
    .unwrap();
    assert_eq!(space.space_type(), DataspaceType::Simple);
    assert_eq!(space.rank(), 2);
    assert_eq!(space.dimensions(), &[3, 5]);
    assert_eq!(
        space.max_dimensions(),
        Some(&[MaxExtent::unlimited(), MaxExtent::fixed(5).unwrap()][..])
    );
    assert_eq!(space.unlimited_dimensions(), 1);
    assert!(!space.is_empty());
    assert_eq!(space.num_elements(), Ok(15));
}

#[test]
fn dataspace_simple_accepts_rank_255_and_rejects_rank_256() {
    assert_eq!(Dataspace::simple(vec![1; 255], None).unwrap().rank(), 255);
    assert_eq!(
        Dataspace::simple(vec![1; 256], None).unwrap_err(),
        FormatError::DatasetRankUnsupported {
            rank: 256,
            maximum: 255,
        }
    );
}

#[rstest]
#[case::zero(&[0], 0)]
#[case::finite(&[3, 5], 15)]
#[case::exact_limit(&[u64::MAX / 3, 3], u64::MAX)]
#[case::zero_after_overflow(&[u64::MAX - 1, 2, 0], 0)]
#[case::zero_before_overflow(&[0, u64::MAX - 1, 2], 0)]
fn dataspace_num_elements_preserves_zero_and_exact_products(
    #[case] dimensions: &[u64],
    #[case] expected: u64,
) {
    let space = Dataspace::simple(dimensions.to_vec(), None).unwrap();
    assert_eq!(space.is_empty(), expected == 0);
    assert_eq!(space.num_elements(), Ok(expected));
}

#[test]
fn dataspace_num_elements_reports_first_overflow() {
    let space = Dataspace::simple(vec![1 << 40, 1 << 40, 1 << 40], None).unwrap();
    assert_eq!(
        space.num_elements(),
        Err(FormatError::DataspaceElementCountOverflow {
            count: 1 << 40,
            dimension: 1 << 40,
        })
    );
}

fn hash_of<T: Hash>(value: T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}
