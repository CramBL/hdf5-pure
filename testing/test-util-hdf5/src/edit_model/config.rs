use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::FileCreateProperties;
use hdf5_pure_engine::LibVer;
use hdf5_pure_engine::LinkPhaseChange;
use proptest::prelude::BoxedStrategy;
use proptest::prelude::Strategy as _;
use proptest::sample;

use crate::session::EditFixture;
use crate::userblock;
use crate::userblock::Userblock;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FileSpacePreset {
    Aggr,
    Default,
    FsmAggrNonPersistent,
    FsmAggrPersistent,
    None,
    PageNonPersistent,
    PagePersistent,
}

impl FileSpacePreset {
    pub const fn settings(self) -> Option<FileSpaceSettings> {
        match self {
            Self::Aggr => Some(FileSpaceSettings::aggr()),
            Self::Default => None,
            Self::FsmAggrNonPersistent => Some(
                FileSpaceSettings::fsm_aggr()
                    .with_persistence(false)
                    .build(),
            ),
            Self::FsmAggrPersistent => {
                Some(FileSpaceSettings::fsm_aggr().with_persistence(true).build())
            }
            Self::None => Some(FileSpaceSettings::none()),
            Self::PageNonPersistent => Some(
                FileSpaceSettings::page()
                    .with_page_size(FileSpacePageSize::DEFAULT)
                    .with_persistence(false)
                    .build(),
            ),
            Self::PagePersistent => Some(
                FileSpaceSettings::page()
                    .with_page_size(FileSpacePageSize::DEFAULT)
                    .with_persistence(true)
                    .build(),
            ),
        }
    }

    pub const fn is_paged(self) -> bool {
        matches!(self, Self::PageNonPersistent | Self::PagePersistent)
    }

    pub const fn is_persistent(self) -> bool {
        matches!(self, Self::FsmAggrPersistent | Self::PagePersistent)
    }

    pub const ALL: [Self; 7] = [
        Self::Aggr,
        Self::Default,
        Self::FsmAggrNonPersistent,
        Self::FsmAggrPersistent,
        Self::None,
        Self::PageNonPersistent,
        Self::PagePersistent,
    ];
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InitialConfig {
    pub file_space: FileSpacePreset,
    pub libver_low: LibVer,
    pub offset_width: OffsetWidth,
    pub length_width: LengthWidth,
    pub userblock_size: Option<UserblockSize>,
    pub root_link_phase_change: LinkPhaseChange,
}

impl InitialConfig {
    pub fn build_file_builder(&self) -> FileBuilder {
        let Self {
            file_space,
            libver_low,
            offset_width,
            length_width,
            userblock_size,
            root_link_phase_change,
        } = *self;
        let mut properties = FileCreateProperties::new()
            .with_libver_bounds(libver_low, LibVer::LATEST)
            .with_offset_width(offset_width)
            .with_length_width(length_width)
            .with_root_group_link_phase_change(root_link_phase_change);
        if let Some(settings) = file_space.settings() {
            properties = properties.with_file_space_settings(settings);
        }
        if let Some(size) = userblock_size {
            properties = properties.with_userblock(size);
        }
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        builder
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper panics on fixture creation errors"
    )]
    #[track_caller]
    pub fn write_fixture(&self, name: &str) -> (EditFixture, Option<Userblock>) {
        let builder = self.build_file_builder();
        let Some(size) = self.userblock_size else {
            let fixture = EditFixture::write_with(name, |path| {
                builder.write(path).unwrap();
            });
            return (fixture, None);
        };
        let len = usize::try_from(size.get()).unwrap();
        let mut stamped = None;
        let fixture = EditFixture::write_with(name, |path| {
            stamped = Some(userblock::write(path, builder, len, USERBLOCK_MARKER));
        });
        (fixture, stamped)
    }
}

#[expect(
    clippy::missing_panics_doc,
    reason = "FileSpacePageSize::DEFAULT is a valid userblock size"
)]
pub fn initial_config_strategy() -> BoxedStrategy<InitialConfig> {
    let widths = sample::select(vec![
        (OffsetWidth::Four, LengthWidth::Four),
        (OffsetWidth::Four, LengthWidth::Eight),
        (OffsetWidth::Eight, LengthWidth::Eight),
    ]);
    let paged_userblock = UserblockSize::try_from(FileSpacePageSize::DEFAULT.get()).unwrap();
    sample::select(FileSpacePreset::ALL.to_vec())
        .prop_flat_map(move |file_space| {
            let libver_low = if file_space == FileSpacePreset::Default {
                sample::select(vec![LibVer::V18, LibVer::V110])
            } else {
                sample::select(vec![LibVer::V110])
            };
            let userblock_size = if file_space.is_paged() {
                sample::select(vec![None, Some(paged_userblock)])
            } else {
                sample::select(vec![None, Some(UserblockSize::MIN)])
            };
            (libver_low, widths.clone(), userblock_size).prop_map(
                move |(libver_low, (offset_width, length_width), userblock_size)| InitialConfig {
                    file_space,
                    libver_low,
                    offset_width,
                    length_width,
                    userblock_size,
                    root_link_phase_change: LOW_LINK_PHASE_CHANGE,
                },
            )
        })
        .boxed()
}

pub(super) const LOW_LINK_PHASE_CHANGE: LinkPhaseChange = LinkPhaseChange::builder()
    .max_compact::<2>()
    .min_dense::<1>()
    .build();

const USERBLOCK_MARKER: &[u8] = b"edit-model-userblock";

#[cfg(test)]
mod tests {
    use hdf5_pure_core::FileSpacePageSize;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::UserblockSize;
    use hdf5_pure_engine::LibVer;
    use proptest::prelude::Strategy as _;
    use proptest::test_runner::TestRunner;

    use super::FileSpacePreset;
    use super::InitialConfig;
    use super::LOW_LINK_PHASE_CHANGE;

    #[test]
    fn initial_config_strategy_produces_valid_writable_files() {
        let mut runner = TestRunner::deterministic();
        let strategy = super::initial_config_strategy();
        let paged_size = UserblockSize::try_from(FileSpacePageSize::DEFAULT.get()).unwrap();
        for index in 0..16 {
            let config = strategy.new_tree(&mut runner).unwrap().current();
            if config.file_space.is_paged() {
                assert!(
                    config.userblock_size.is_none() || config.userblock_size == Some(paged_size)
                );
                assert_eq!(config.libver_low, LibVer::V110);
            } else if config.file_space != FileSpacePreset::Default {
                assert_eq!(config.libver_low, LibVer::V110);
            }
            let (fixture, userblock) = config.write_fixture(&format!("config_{index}.h5"));
            if let Some(expected) = userblock {
                expected.assert_unchanged(fixture.path());
            }
            let file = fixture.reopen();
            assert_eq!(file.superblock().offset_size(), config.offset_width);
            assert_eq!(file.superblock().length_size(), config.length_width);
            file.close().unwrap();
        }
    }

    #[test]
    fn paged_and_classic_configs_write_expected_userblock_alignment() {
        let classic = InitialConfig {
            file_space: FileSpacePreset::FsmAggrPersistent,
            libver_low: LibVer::V110,
            offset_width: OffsetWidth::Four,
            length_width: LengthWidth::Four,
            userblock_size: Some(UserblockSize::MIN),
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        };
        let (fixture, userblock) = classic.write_fixture("classic_ub.h5");
        userblock.unwrap().assert_unchanged(fixture.path());
        let file = fixture.reopen();
        assert_eq!(
            file.superblock().base_address().get(),
            UserblockSize::MIN.get()
        );
        file.close().unwrap();

        let paged_size = UserblockSize::try_from(FileSpacePageSize::DEFAULT.get()).unwrap();
        let paged = InitialConfig {
            file_space: FileSpacePreset::PagePersistent,
            libver_low: LibVer::V110,
            offset_width: OffsetWidth::Eight,
            length_width: LengthWidth::Eight,
            userblock_size: Some(paged_size),
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        };
        let (fixture, userblock) = paged.write_fixture("paged_ub.h5");
        userblock.unwrap().assert_unchanged(fixture.path());
        let file = fixture.reopen();
        assert_eq!(
            file.superblock().base_address().get(),
            FileSpacePageSize::DEFAULT.get()
        );
        file.close().unwrap();
    }
}
