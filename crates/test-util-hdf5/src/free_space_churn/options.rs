//! Userblock, strategy, and session-lifecycle options for the churn workload.

use std::fs;
use std::path::Path;

use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_engine::ReusableSpaceStats;

use crate::session;
use crate::userblock;

/// The userblock configuration for a churn file.
///
/// Reports subtract the userblock length from physical and logical file sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    /// Reserves a page for a stamped userblock.
    Userblock,
    /// Starts the HDF5 superblock at the beginning of the file.
    Zero,
}

impl Base {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Userblock => "userblock",
            Self::Zero => "zero",
        }
    }

    pub(super) const fn userblock(self) -> u64 {
        match self {
            Self::Userblock => USERBLOCK_BYTES,
            Self::Zero => 0,
        }
    }

    pub(super) fn write(
        self,
        path: &Path,
        mut builder: FileBuilder,
    ) -> Option<userblock::Userblock> {
        match self {
            Self::Userblock => {
                builder.with_userblock(UserblockSize::try_from(USERBLOCK_BYTES).unwrap());
                Some(userblock::write(
                    path,
                    builder,
                    usize::try_from(USERBLOCK_BYTES).unwrap(),
                    b"churn",
                ))
            }
            Self::Zero => {
                builder.write(path).unwrap();
                None
            }
        }
    }

    pub(super) fn open(self, path: &Path) -> File {
        let file = session::open_rw(path).unwrap();
        assert_eq!(file.superblock().base_address().get(), self.userblock());
        file
    }

    pub(super) fn image_size(self, path: &Path) -> u64 {
        fs::metadata(path).unwrap().len() - self.userblock()
    }

    pub(super) fn logical_size(self, stats: &ReusableSpaceStats) -> u64 {
        stats.logical_size() - self.userblock()
    }
}

/// The persistent allocation strategy used by the churn workload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Strategy {
    /// Uses free-space managers with aggregation.
    FsmAggr,
    /// Uses paged aggregation with persistent free-space managers.
    Page,
}

impl Strategy {
    /// Returns `name` for free-space aggregation, or appends `_page` for paged aggregation.
    pub fn snapshot(self, name: &str) -> String {
        match self {
            Self::FsmAggr => name.to_owned(),
            Self::Page => format!("{name}_page"),
        }
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::FsmAggr => "fsm-aggr",
            Self::Page => "page",
        }
    }

    pub(super) fn configure(self, builder: &mut FileBuilder) {
        match self {
            Self::FsmAggr => {
                builder.with_file_space_settings(
                    FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true),
                );
            }
            Self::Page => {
                builder.with_file_space_settings(
                    FileSpaceSettings::new(FileSpaceStrategy::Page)
                        .with_persistence(true)
                        .with_page_size(FileSpacePageSize::try_from(PAGE_BYTES).unwrap()),
                );
            }
        }
    }
}

/// The points at which the churn workload closes and reopens its editing session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    /// Keeps one editing session open through the final data checks.
    ContinuousOpen,
    /// Reopens once before the final data checks.
    ReopenBeforeFinalCheck,
    /// Reopens during initial filling and after each deletion wave.
    ReopenFrequently,
}

impl Lifecycle {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::ContinuousOpen => "continuous-open",
            Self::ReopenBeforeFinalCheck => "reopen-before-final-check",
            Self::ReopenFrequently => "reopen-frequently",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReopenReason {
    DeletionWave,
    FinalCheck,
    InitialFill,
}

impl ReopenReason {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::InitialFill => "initial-fill",
            Self::DeletionWave => "deletion-wave",
            Self::FinalCheck => "final-check",
        }
    }
}

const USERBLOCK_BYTES: u64 = PAGE_BYTES;
const PAGE_BYTES: u64 = 4096;
