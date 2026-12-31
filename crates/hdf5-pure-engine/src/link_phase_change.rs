//! Checked thresholds for compact and dense group link storage.

use core::num::NonZeroU16;

use hdf5_pure_core::__private::OBJECT_HEADER_MESSAGE_MAX;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::GroupThresholds;
pub use hdf5_pure_format::__private::LinkStorage;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::Parsed;

/// The thresholds for transitions between compact and dense group link storage.
///
/// Compact storage holds links in the object header. Dense storage holds links in a fractal heap.
/// The default thresholds are eight links for compact storage and six for dense storage.
/// libhdf5 configures these thresholds with `H5Pset_link_phase_change`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::LinkPhaseChange;
///
/// const POLICY: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 8>();
/// assert_eq!((POLICY.max_compact(), POLICY.min_dense()), (12, 8));
///
/// const ONE_WAY: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 0>();
/// assert_eq!((ONE_WAY.max_compact(), ONE_WAY.min_dense()), (12, 0));
///
/// let runtime = LinkPhaseChange::new(12, 8)?;
/// assert_eq!(runtime, POLICY);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinkPhaseChange {
    /// Uses dense storage for nonempty groups.
    AlwaysDense,
    /// Uses positive compact thresholds with optional reversion from dense storage.
    Thresholds(LinkThresholds),
}

impl LinkPhaseChange {
    /// Creates a link phase-change policy from constants checked at compile time.
    ///
    /// `MIN` must not exceed `MAX`. Returns [`Self::AlwaysDense`] when both constants are zero,
    /// and [`Self::Thresholds`] with [`CompactReversion::Disabled`] when `MAX` is positive and
    /// `MIN` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::LinkPhaseChange;
    ///
    /// const ALWAYS_DENSE: LinkPhaseChange = LinkPhaseChange::from_constants::<0, 0>();
    /// assert_eq!(ALWAYS_DENSE, LinkPhaseChange::AlwaysDense);
    ///
    /// const POLICY: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 8>();
    /// assert_eq!((POLICY.max_compact(), POLICY.min_dense()), (12, 8));
    /// ```
    ///
    /// The compiler rejects a `MIN` greater than `MAX`:
    ///
    /// ```compile_fail,E0080
    /// use hdf5_pure_engine::LinkPhaseChange;
    ///
    /// const POLICY: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 13>();
    /// ```
    ///
    /// ```compile_fail,E0080
    /// use hdf5_pure_engine::LinkPhaseChange;
    ///
    /// const POLICY: LinkPhaseChange = LinkPhaseChange::from_constants::<0, 1>();
    /// ```
    ///
    /// The compiler rejects constants outside [`u16`]:
    ///
    /// ```compile_fail
    /// use hdf5_pure_engine::LinkPhaseChange;
    ///
    /// const POLICY: LinkPhaseChange = LinkPhaseChange::from_constants::<65_537, 1>();
    /// ```
    pub const fn from_constants<const MAX: u16, const MIN: u16>() -> Self {
        Self::from_phase_change(GroupPhaseChange::from_constants::<MAX, MIN>())
    }

    /// Creates a link phase-change policy with `min_dense` at most `max_compact`.
    ///
    /// Returns [`Self::AlwaysDense`] when both arguments are zero, and [`Self::Thresholds`] with
    /// [`CompactReversion::Disabled`] when `max_compact` is positive and `min_dense` is zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidGroupInfoThresholds`] if `min_dense` exceeds `max_compact`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::FormatError;
    /// use hdf5_pure_engine::LinkPhaseChange;
    ///
    /// assert_eq!(LinkPhaseChange::new(0, 0)?, LinkPhaseChange::AlwaysDense);
    ///
    /// let policy = LinkPhaseChange::new(12, 8)?;
    /// assert_eq!((policy.max_compact(), policy.min_dense()), (12, 8));
    ///
    /// assert_eq!(
    ///     LinkPhaseChange::new(8, 9),
    ///     Err(FormatError::InvalidGroupInfoThresholds {
    ///         max_compact: 8,
    ///         min_dense: 9,
    ///     })
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    pub const fn new(max_compact: u16, min_dense: u16) -> Result<Self, FormatError> {
        match GroupPhaseChange::try_new(max_compact, min_dense) {
            Some(phase_change) => Ok(Self::from_phase_change(phase_change)),
            None => Err(FormatError::InvalidGroupInfoThresholds {
                max_compact,
                min_dense,
            }),
        }
    }

    /// Returns the maximum compact link count, or zero for [`Self::AlwaysDense`].
    pub const fn max_compact(self) -> u16 {
        self.as_group_phase_change().max_compact()
    }

    /// Returns the minimum dense link count, or zero when compact reversion is disabled.
    ///
    /// Returns zero for [`Self::AlwaysDense`] as well.
    pub const fn min_dense(self) -> u16 {
        self.as_group_phase_change().min_dense()
    }

    const fn from_phase_change(value: GroupPhaseChange) -> Self {
        match value.thresholds() {
            Some(thresholds) => Self::Thresholds(LinkThresholds { thresholds }),
            None => Self::AlwaysDense,
        }
    }

    const fn as_group_phase_change(self) -> GroupPhaseChange {
        match self {
            Self::AlwaysDense => GroupPhaseChange::ALWAYS_DENSE,
            Self::Thresholds(thresholds) => {
                GroupPhaseChange::from_thresholds(thresholds.thresholds)
            }
        }
    }

    /// The default maximum compact count of eight and minimum dense count of six.
    pub(crate) const DEFAULT: Self = Self::Thresholds(LinkThresholds {
        thresholds: GroupThresholds::DEFAULT,
    });
}

impl Default for LinkPhaseChange {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Crate-internal conversions and storage-selection operations for [`LinkPhaseChange`].
pub(crate) trait LinkPhaseChangeExt: Sized {
    /// Converts effective Group Info thresholds to a storage policy.
    fn from_group_phase_change(value: GroupPhaseChange) -> Self;

    /// Parses Group Info, excluding version 1 object header padding.
    ///
    /// Retains stored entry estimates independently of the link thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidGroupInfoVersion`], [`FormatError::InvalidGroupInfoFlags`],
    /// [`FormatError::InvalidGroupInfoLength`], or [`FormatError::InvalidGroupInfoThresholds`]
    /// for malformed metadata. Returns [`FormatError::ObjectHeaderMessageTooLarge`] if `bytes`
    /// exceeds the message length range.
    fn stored_group_info(
        bytes: &[u8],
        header_version: ObjectHeaderVersion,
    ) -> Result<GroupInfo, FormatError>;

    /// Builds Group Info for a new group with only non-default thresholds stored.
    fn group_info(self) -> GroupInfo;

    /// Returns the wire-level phase change thresholds for this policy.
    fn group_phase_change(self) -> GroupPhaseChange;

    /// Selects compact or dense storage for a group with `current` storage and `count` links.
    ///
    /// A compact group transitions to [`LinkStorage::Dense`] when `count` exceeds
    /// [`LinkPhaseChange::max_compact`]. A dense group stays in [`LinkStorage::Dense`] while
    /// `count` is at least [`LinkPhaseChange::min_dense`], and reverts to
    /// [`LinkStorage::Compact`] below it.
    fn select(self, current: LinkStorage, count: usize) -> LinkStorage;

    /// Selects the initial storage representation for a new group with `count` links.
    ///
    /// Equivalent to calling [`Self::select`] with [`LinkStorage::Compact`].
    fn select_initial(self, count: usize) -> LinkStorage;
}

impl LinkPhaseChangeExt for LinkPhaseChange {
    fn from_group_phase_change(value: GroupPhaseChange) -> Self {
        Self::from_phase_change(value)
    }

    fn stored_group_info(
        bytes: &[u8],
        header_version: ObjectHeaderVersion,
    ) -> Result<GroupInfo, FormatError> {
        if bytes.len() > OBJECT_HEADER_MESSAGE_MAX {
            return Err(FormatError::ObjectHeaderMessageTooLarge {
                message_type: MessageType::GROUP_INFO.to_u16(),
                size: bytes.len(),
            });
        }
        if header_version == ObjectHeaderVersion::One {
            GroupInfo::decode_prefix(bytes, ()).map(Parsed::into_value)
        } else {
            GroupInfo::decode_frame(bytes, ()).map_err(|error| {
                if let FormatError::TrailingMetadataBytes {
                    consumed,
                    frame_len,
                } = error
                {
                    FormatError::InvalidGroupInfoLength {
                        expected: consumed,
                        actual: frame_len,
                    }
                } else {
                    error
                }
            })
        }
    }

    fn group_info(self) -> GroupInfo {
        let phase_change = self.as_group_phase_change();
        GroupInfo::new(
            (phase_change != GroupPhaseChange::DEFAULT).then_some(phase_change),
            None,
        )
    }

    fn group_phase_change(self) -> GroupPhaseChange {
        self.as_group_phase_change()
    }

    fn select(self, current: LinkStorage, count: usize) -> LinkStorage {
        self.as_group_phase_change().select(current, count)
    }

    fn select_initial(self, count: usize) -> LinkStorage {
        self.as_group_phase_change().select_initial(count)
    }
}

/// A positive compact threshold and a checked compact reversion policy.
///
/// [`LinkThresholds::new`] checks that a [`CompactReversion::Below`] threshold is at most the
/// maximum compact count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinkThresholds {
    thresholds: GroupThresholds,
}

impl LinkThresholds {
    /// Creates checked link thresholds from a positive compact limit and a reversion policy.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidGroupInfoThresholds`] if `compact_reversion` is
    /// [`CompactReversion::Below`] with a count exceeding `max_compact`.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU16;
    ///
    /// use hdf5_pure_core::FormatError;
    /// use hdf5_pure_engine::{CompactReversion, LinkPhaseChange, LinkThresholds};
    ///
    /// let max_compact = NonZeroU16::new(12).unwrap();
    /// let min_dense = NonZeroU16::new(8).unwrap();
    /// let thresholds = LinkThresholds::new(max_compact, CompactReversion::Below(min_dense))?;
    /// assert_eq!(thresholds.max_compact(), max_compact);
    /// assert_eq!(thresholds.compact_reversion(), CompactReversion::Below(min_dense));
    /// assert_eq!(
    ///     LinkPhaseChange::Thresholds(thresholds),
    ///     LinkPhaseChange::from_constants::<12, 8>()
    /// );
    ///
    /// let disabled = LinkThresholds::new(max_compact, CompactReversion::Disabled)?;
    /// assert_eq!(disabled.compact_reversion(), CompactReversion::Disabled);
    ///
    /// assert_eq!(
    ///     LinkThresholds::new(
    ///         NonZeroU16::new(8).unwrap(),
    ///         CompactReversion::Below(NonZeroU16::new(9).unwrap()),
    ///     ),
    ///     Err(FormatError::InvalidGroupInfoThresholds {
    ///         max_compact: 8,
    ///         min_dense: 9,
    ///     })
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    pub const fn new(
        max_compact: NonZeroU16,
        compact_reversion: CompactReversion,
    ) -> Result<Self, FormatError> {
        let min_dense = match compact_reversion {
            CompactReversion::Below(min_dense) => min_dense.get(),
            CompactReversion::Disabled => 0,
        };
        match GroupThresholds::new(max_compact, min_dense) {
            Some(thresholds) => Ok(Self { thresholds }),
            None => Err(FormatError::InvalidGroupInfoThresholds {
                max_compact: max_compact.get(),
                min_dense,
            }),
        }
    }

    /// Returns the largest link count that permits compact storage.
    pub const fn max_compact(self) -> NonZeroU16 {
        self.thresholds.max_compact()
    }

    /// Returns the condition for reverting from dense to compact storage.
    pub const fn compact_reversion(self) -> CompactReversion {
        match NonZeroU16::new(self.thresholds.min_dense()) {
            Some(min_dense) => CompactReversion::Below(min_dense),
            None => CompactReversion::Disabled,
        }
    }
}

/// The condition for reverting from dense to compact group link storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompactReversion {
    /// Reverts when the link count falls below this positive threshold.
    Below(NonZeroU16),
    /// Keeps dense storage regardless of the link count.
    Disabled,
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn oversized_group_info_reports_the_object_message_limit() {
        assert_eq!(
            LinkPhaseChange::stored_group_info(&alloc::vec![0; 65_536], ObjectHeaderVersion::Two)
                .unwrap_err(),
            FormatError::ObjectHeaderMessageTooLarge {
                message_type: MessageType::GROUP_INFO.to_u16(),
                size: 65_536,
            }
        );
    }

    #[rstest]
    #[case::default_compact_at_max(
        LinkPhaseChange::default(),
        LinkStorage::Compact,
        8,
        LinkStorage::Compact
    )]
    #[case::default_dense_above_max(
        LinkPhaseChange::default(),
        LinkStorage::Compact,
        9,
        LinkStorage::Dense
    )]
    #[case::default_dense_at_min(
        LinkPhaseChange::default(),
        LinkStorage::Dense,
        6,
        LinkStorage::Dense
    )]
    #[case::default_compact_below_min(
        LinkPhaseChange::default(),
        LinkStorage::Dense,
        5,
        LinkStorage::Compact
    )]
    #[case::always_dense_empty_compact(
        LinkPhaseChange::AlwaysDense,
        LinkStorage::Compact,
        0,
        LinkStorage::Compact
    )]
    #[case::always_dense_nonempty(
        LinkPhaseChange::AlwaysDense,
        LinkStorage::Compact,
        1,
        LinkStorage::Dense
    )]
    #[case::always_dense_stays_dense(
        LinkPhaseChange::AlwaysDense,
        LinkStorage::Dense,
        0,
        LinkStorage::Dense
    )]
    #[case::one_way_keeps_dense(
        LinkPhaseChange::from_constants::<12, 0>(),
        LinkStorage::Dense,
        0,
        LinkStorage::Dense
    )]
    #[case::one_way_compact_at_max(
        LinkPhaseChange::from_constants::<12, 0>(),
        LinkStorage::Compact,
        12,
        LinkStorage::Compact
    )]
    #[case::one_way_dense_above_max(
        LinkPhaseChange::from_constants::<12, 0>(),
        LinkStorage::Compact,
        13,
        LinkStorage::Dense
    )]
    fn link_storage_selection_follows_phase_change_thresholds(
        #[case] policy: LinkPhaseChange,
        #[case] current: LinkStorage,
        #[case] count: usize,
        #[case] expected: LinkStorage,
    ) {
        let group_phase_change = policy.group_phase_change();
        assert_eq!(policy.select(current, count), expected);
        assert_eq!(group_phase_change.select(current, count), expected);
        if current == LinkStorage::Compact {
            assert_eq!(policy.select_initial(count), expected);
            assert_eq!(group_phase_change.select_initial(count), expected);
        }
    }

    #[rstest]
    #[case::omitted(&[0, 0], LinkPhaseChange::default())]
    #[case::thresholds(&[0, 1, 12, 0, 8, 0], LinkPhaseChange::from_constants::<12, 8>())]
    #[case::always_dense(&[0, 1, 0, 0, 0, 0], LinkPhaseChange::AlwaysDense)]
    #[case::one_way(&[0, 1, 12, 0, 0, 0], LinkPhaseChange::from_constants::<12, 0>())]
    #[case::equal(&[0, 1, 12, 0, 12, 0], LinkPhaseChange::from_constants::<12, 12>())]
    #[case::maximum(&[0, 1, 255, 255, 255, 255], LinkPhaseChange::from_constants::<65_535, 65_535>())]
    #[case::maximum_one_way(&[0, 1, 255, 255, 0, 0], LinkPhaseChange::from_constants::<65_535, 0>())]
    #[case::minimum_positive(&[0, 1, 1, 0, 1, 0], LinkPhaseChange::from_constants::<1, 1>())]
    #[case::minimum_one_way(&[0, 1, 1, 0, 0, 0], LinkPhaseChange::from_constants::<1, 0>())]
    fn parsed_group_info_converts_to_effective_policy(
        #[case] bytes: &[u8],
        #[case] expected: LinkPhaseChange,
    ) {
        let phase_change = GroupInfo::decode_frame(bytes, ()).unwrap().phase_change();
        let policy = LinkPhaseChange::from_group_phase_change(phase_change);
        assert_eq!(policy, expected);
        assert_eq!(policy.group_phase_change(), phase_change);
    }
}
