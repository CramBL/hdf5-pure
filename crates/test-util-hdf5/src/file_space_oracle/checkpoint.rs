//! Paired free-space checkpoints, creation properties, and file-size checks.

use std::fs;
use std::path::Path;

use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_engine::File;
use hdf5_pure_format::__private::DEFAULT_THRESHOLD;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5_sys::{h5f, h5p};

use super::inspect;
use super::section_map::{self, OracleError, SectionMap};
use crate::file_space;

/// Checks persisted sections, creation properties, and file sizes through both libraries.
///
/// The caller must close all writing sessions before observation. `case` and `step` identify the
/// workload and checkpoint in the returned report and diagnostics.
///
/// # Panics
///
/// Panics if either library reports an error, metadata is invalid, observations disagree, or
/// the file bytes change during observation.
pub fn observe(path: &Path, case: &str, step: &str) -> FreeSpaceOracleCheckpoint {
    inspect::assert_persisted_sections(path);
    let observation = FreeSpaceOracleCheckpoint::observe(path, case, step)
        .unwrap_or_else(|error| panic!("{case}/{step}: {error:?}"));
    observation.assert_equal();
    observation
}

/// The persisted free-space maps, creation properties, and file sizes for one closed file.
#[derive(Debug)]
pub struct FreeSpaceOracleCheckpoint {
    /// The workload and creation settings used to identify the file.
    pub case: String,
    /// The close or reopen checkpoint within the workload.
    pub step: String,
    /// The sections decoded by [`File::persisted_free_sections`].
    pub rust: SectionMap,
    /// The sections enumerated by libhdf5 through `H5Fget_free_sections`.
    pub c: SectionMap,
    /// The byte total reported separately by `H5Fget_freespace`.
    pub c_reported_freespace: u64,
    /// The absolute end-of-file position stored in the superblock, in bytes.
    pub rust_logical_size: u64,
    /// The file length reported by `H5Fget_filesize`, including the userblock.
    pub c_file_size: u64,
    /// The physical file length in bytes.
    pub physical_file_size: u64,
    /// The base address at the end of the userblock, or zero.
    pub base: u64,
    pub(super) properties: CreationProperties,
}

impl FreeSpaceOracleCheckpoint {
    /// Opens a closed file with each library and records its persisted sections.
    ///
    /// The caller must close all writing sessions before calling this method. The observer opens
    /// the file read-only with each library and compares creation properties. It compares the
    /// complete file bytes before and after observation.
    ///
    /// # Errors
    ///
    /// Returns [`OracleError::Io`], [`OracleError::Rust`], or [`OracleError::C`] if an operation
    /// fails. Returns [`OracleError::Allocation`] if the section buffer cannot be allocated,
    /// [`OracleError::Enumeration`] if the enumeration count changes, or [`OracleError::Extent`]
    /// if either section map is invalid. Returns [`OracleError::Properties`] if creation settings
    /// disagree, [`OracleError::Size`] if a size is inconsistent with the base or physical length,
    /// or [`OracleError::ChangedBytes`] if observation changes the file.
    pub fn observe(path: &Path, case: &str, step: &str) -> Result<Self, OracleError> {
        let before = fs::read(path).map_err(OracleError::Io)?;
        let reader = File::open(path).map_err(OracleError::Rust)?;
        let base = reader.superblock().base_address().get();
        let rust_logical_size = reader.superblock().eof_address().get();
        let physical_file_size =
            u64::try_from(before.len()).map_err(|_error| OracleError::Size {
                base,
                rust: rust_logical_size,
                c: 0,
                physical: u64::MAX,
            })?;
        let boundary = rust_logical_size
            .checked_sub(base)
            .ok_or(OracleError::Size {
                base,
                rust: rust_logical_size,
                c: 0,
                physical: physical_file_size,
            })?;
        let rust = SectionMap::new(
            "hdf5-pure",
            reader
                .persisted_free_sections()
                .map_err(OracleError::Rust)?
                .as_ref()
                .map(|report| inspect::section_pairs(report.sections()))
                .unwrap_or_default(),
            boundary,
        )?;
        let info = reader.file_space_info().map_err(OracleError::Rust)?;
        reader.close().map_err(OracleError::Rust)?;
        let file = libhdf5::File::open(path).map_err(|source| OracleError::C {
            operation: "H5Fopen",
            source,
        })?;
        let c = SectionMap::new(
            "libhdf5",
            file_space::libhdf5_free_sections(&file)?,
            boundary,
        )?;
        let (c_reported_freespace, c_file_size) = inspect::c_sizes(&file)?;
        let properties = file.create_plist().map_err(|source| OracleError::C {
            operation: "H5Fget_create_plist",
            source,
        })?;
        let c_strategy = properties
            .get_file_space_strategy()
            .map_err(|source| OracleError::C {
                operation: "H5Pget_file_space_strategy",
                source,
            })?;
        let page = properties
            .get_file_space_page_size()
            .map_err(|source| OracleError::C {
                operation: "H5Pget_file_space_page_size",
                source,
            })?;
        let c_base = properties
            .get_userblock()
            .map_err(|source| OracleError::C {
                operation: "H5Pget_userblock",
                source,
            })?;
        let (c_persist, c_threshold) = libhdf5::sync::sync(|| {
            let mut strategy = h5f::H5F_FSPACE_STRATEGY_FSM_AGGR;
            let mut persist = 0;
            let mut threshold = 0;
            // SAFETY: The property list remains live, the outputs are writable and the library
            // lock serializes access to the C library.
            if unsafe {
                h5p::H5Pget_file_space_strategy(
                    properties.id(),
                    &mut strategy,
                    &mut persist,
                    &mut threshold,
                )
            } < 0
            {
                return Err(section_map::c_error("H5Pget_file_space_strategy"));
            }
            Ok((persist != 0, threshold))
        })?;
        let expected = match info
            .as_ref()
            .map(FileSpaceInfo::strategy)
            .unwrap_or(FileSpaceStrategy::FsmAggr)
        {
            FileSpaceStrategy::FsmAggr | FileSpaceStrategy::Page => CStrategy::FreeSpaceManager {
                paged: info
                    .as_ref()
                    .is_some_and(|i| i.strategy() == FileSpaceStrategy::Page),
                persist: info.as_ref().is_some_and(FileSpaceInfo::persist),
                threshold: info
                    .as_ref()
                    .map_or(DEFAULT_THRESHOLD, FileSpaceInfo::threshold),
            },
            FileSpaceStrategy::Aggr => CStrategy::PageAggregation,
            FileSpaceStrategy::None => CStrategy::None,
        };
        if info
            .as_ref()
            .is_some_and(|i| i.persist() != c_persist || i.threshold() != c_threshold)
            || expected != c_strategy
            || c_base != base
            || info
                .as_ref()
                .is_some_and(|i| i.settings().page_size().get() != page)
        {
            return Err(OracleError::Properties {
                rust: format!(
                    "{expected:?}/page={:?}/base={base}",
                    info.as_ref().map(|i| i.settings().page_size().get())
                ),
                c: format!(
                    "{c_strategy:?}/persist={c_persist}/threshold={c_threshold}/page={page}/base={c_base}"
                ),
            });
        }
        let properties = CreationProperties {
            rust: PropertyValues {
                strategy: strategy_name(&expected),
                persist: info.as_ref().is_some_and(FileSpaceInfo::persist),
                threshold: info
                    .as_ref()
                    .map_or(DEFAULT_THRESHOLD, FileSpaceInfo::threshold),
                page_size: info.as_ref().map(|i| i.settings().page_size().get()),
                base,
            },
            c: PropertyValues {
                strategy: strategy_name(&c_strategy),
                persist: c_persist,
                threshold: c_threshold,
                page_size: Some(page),
                base: c_base,
            },
        };
        file.close().map_err(|source| OracleError::C {
            operation: "H5Fclose",
            source,
        })?;
        if c_file_size != physical_file_size || rust_logical_size > physical_file_size {
            return Err(OracleError::Size {
                base,
                rust: rust_logical_size,
                c: c_file_size,
                physical: physical_file_size,
            });
        }
        if before != fs::read(path).map_err(OracleError::Io)? {
            return Err(OracleError::ChangedBytes);
        }
        Ok(Self {
            case: case.to_owned(),
            step: step.to_owned(),
            rust,
            c,
            c_reported_freespace,
            rust_logical_size,
            c_file_size,
            physical_file_size,
            base,
            properties,
        })
    }

    /// Requires exact section boundaries and equal C section and free-space totals.
    ///
    /// On a map mismatch, prints the first differing index, complete missing and extra section
    /// lists, and the paired report. The total-byte assertion applies to settled read-only
    /// checkpoints.
    ///
    /// # Panics
    ///
    /// Panics if the maps differ or `H5Fget_freespace` differs from the C section-byte sum.
    #[track_caller]
    pub fn assert_equal(&self) {
        if let Err(error) = self.rust.compare(&self.c) {
            panic!("{}/{}, {error:?}\n{}", self.case, self.step, self.render());
        }
        assert_eq!(
            self.c_reported_freespace,
            self.c.bytes(),
            "settled read-only free-space total; {}/{}",
            self.case,
            self.step
        );
    }
}

/// The file-space creation properties observed through both libraries.
#[derive(Debug)]
pub(super) struct CreationProperties {
    pub(super) rust: PropertyValues,
    pub(super) c: PropertyValues,
}

/// File-space settings from one library, with an optional page size.
#[derive(Debug)]
pub(super) struct PropertyValues {
    pub(super) strategy: &'static str,
    pub(super) persist: bool,
    pub(super) threshold: u64,
    pub(super) page_size: Option<u64>,
    pub(super) base: u64,
}

fn strategy_name(strategy: &CStrategy) -> &'static str {
    match strategy {
        CStrategy::FreeSpaceManager { paged: true, .. } => "PAGE",
        CStrategy::FreeSpaceManager { paged: false, .. } => "FSM_AGGR",
        CStrategy::PageAggregation => "AGGR",
        CStrategy::None => "NONE",
    }
}
