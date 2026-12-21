//! Builds file-space settings for a strategy chosen at runtime.

use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::ManagedFileSpaceSettings;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FileSpaceConfiguration {
    FsmAggrPersistent,
    None,
    PagePersistent,
}

impl FileSpaceConfiguration {
    pub const fn settings(self) -> FileSpaceSettings {
        match self {
            Self::None => FileSpaceSettings::none(),
            Self::FsmAggrPersistent => FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
            Self::PagePersistent => FileSpaceSettings::page().with_persistence(true).build(),
        }
    }

    pub const ALL: [Self; 3] = [Self::None, Self::FsmAggrPersistent, Self::PagePersistent];
}

/// Returns the settings for `strategy`, applying `configure_managed` to strategies with
/// free-space managers.
///
/// Does not call `configure_managed` for [`FileSpaceStrategy::Aggr`] and
/// [`FileSpaceStrategy::None`], which have no managers.
pub fn build_settings(
    strategy: FileSpaceStrategy,
    configure_managed: impl FnOnce(ManagedFileSpaceSettings) -> ManagedFileSpaceSettings,
) -> FileSpaceSettings {
    match strategy {
        FileSpaceStrategy::FsmAggr => configure_managed(FileSpaceSettings::fsm_aggr()).build(),
        FileSpaceStrategy::Page => configure_managed(FileSpaceSettings::page()).build(),
        FileSpaceStrategy::Aggr => FileSpaceSettings::aggr(),
        FileSpaceStrategy::None => FileSpaceSettings::none(),
    }
}
