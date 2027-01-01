//! File-creation properties as one reusable value, mirroring HDF5's `fcpl`.

#[cfg(doc)]
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
#[cfg(doc)]
use hdf5_pure_core::FileSpaceStrategy;
#[cfg(doc)]
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
#[cfg(doc)]
use hdf5_pure_core::MetadataCacheConfig;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::UserblockSize;
#[cfg(doc)]
use hdf5_pure_core::VlenStringReadOptions;
use hdf5_pure_format::__private::FormatWidths;

use crate::creation_order::CreationOrder;
use crate::libver::LibVer;
use crate::link_phase_change::LinkPhaseChange;

/// File-creation properties applied when writing a new HDF5 file.
///
/// This is the `hdf5-pure` analogue of an HDF5 **file creation property list**
/// (`fcpl`): one value carrying every creation-time setting, so application code
/// can define a file layout once and reuse it everywhere it writes without
/// repeating a builder call chain.
///
/// The `Properties` suffix marks a type that models one whole HDF5 property
/// list, so every setting on it has a C counterpart to look up. It is a plain
/// `Copy` value, with no handle to create or close, no
/// runtime property registry, and no setter that can fail. `fcpl` and each
/// `H5Pset_*` it models are doc aliases, so a search for either lands here.
///
/// The root group's link thresholds and creation-order policy correspond to the group-creation
/// properties `H5Pset_link_phase_change` and `H5Pset_link_creation_order`. Configure them on
/// [`FileCreateProperties`](Self) with
/// [`with_root_group_link_phase_change`](Self::with_root_group_link_phase_change) and
/// [`with_root_group_link_creation_order`](Self::with_root_group_link_creation_order), or on
/// [`FileBuilder`](crate::FileBuilder) with
/// [`FileBuilder::with_root_group_link_phase_change`](crate::FileBuilder::with_root_group_link_phase_change)
/// and
/// [`FileBuilder::with_root_group_link_creation_order`](crate::FileBuilder::with_root_group_link_creation_order).
///
/// `H5Pset_libver_bounds` is officially a
/// *file access* property, but this crate checks the bound as the file is
/// written, so [`with_libver_bounds`](Self::with_libver_bounds) lives here with
/// the other write-time settings, outside `FileAccessProperties`.
///
/// Pass it to [`FileBuilder::with_create_properties`](crate::FileBuilder::with_create_properties)
/// or `File::create_with_options`, and read an open file's stored creation properties with
/// [`File::create_properties`](crate::File::create_properties) (`H5Fget_create_plist`), which leaves
/// [`libver_bounds`](Self::libver_bounds) as `None`. The equivalent
/// [`FileBuilder`](crate::FileBuilder) methods set the same fields one at a time and interoperate
/// freely with this.
///
/// Address and length widths are independent and default to eight bytes each. The typed setters
/// support 2, 4, or 8 bytes. The writer reports an error if file content or allocation cannot fit
/// the selected widths. Object and dataset-region reference creation, and variable-length data
/// providers, require eight-byte addresses.
///
/// Userblock and page sizes are checked when [`UserblockSize`] and
/// [`FileSpacePageSize`] are constructed. Constraints between settings
/// are checked when writing.
///
/// # Supported properties
///
/// HDF5 configures a file through property lists: a file-creation property list (`fcpl`, passed to
/// `H5Fcreate`), a file-access property list (`fapl`, passed to `H5Fcreate` and `H5Fopen`), a
/// dataset-creation property list (`dcpl`, passed to `H5Dcreate`), and a dataset-access property
/// list (`dapl`, passed to `H5Dopen`). The crate exposes no property-list handles, and models all
/// four as plain reusable values: [`FileCreateProperties`](Self),
/// `FileAccessProperties`,
/// `DatasetCreateProperties`, and
/// `DatasetAccessProperties`. Build one once and pass it to
/// `FileBuilder::with_create_properties` /
/// `File::create_with_options`, to any `*_with_options` open,
/// to `DatasetBuilder::with_create_properties`, or
/// to `File::dataset_with_options`. The equivalent
/// `FileBuilder` and `DatasetBuilder` methods set
/// the same creation properties one at a time.
///
/// ## The `Properties` suffix
///
/// A `*Properties` type models one whole HDF5 property list, so every setting on it is looked up
/// in the type's table, the few with no C counterpart at all included
/// (`FileAccessProperties::with_sync_policy`), which the tables mark as
/// such. Four types end in that suffix: [`FileCreateProperties`](Self) (`fcpl`),
/// `FileAccessProperties` (`fapl`),
/// `DatasetCreateProperties` (`dcpl`), and
/// `DatasetAccessProperties` (`dapl`). Where a setting belongs to
/// a different HDF5 class than the table it appears in, that table labels it with its real class in
/// parentheses.
///
/// Modeling a list is not covering it: each of the four models a subset of its list's properties,
/// and the tables give the whole picture by listing what is unsupported beside what works.
///
/// The suffix is a positive claim only. A `*Options` or `*Config` type is silent either way, and
/// some of them do map to C properties:
///
/// - `ChunkCacheConfig` holds the `rdcc_*` values that both
///   `H5Pset_cache` (an `fapl` property) and `H5Pset_chunk_cache` (a `dapl` property) take, so it
///   belongs to no single list.
/// - [`MetadataCacheConfig`] is the analogue of the
///   `H5AC_cache_config_t` struct that one `fapl` property accepts, and not of a list.
/// - `RepackOptions`,
///   [`VlenStringReadOptions`] and
///   `mat::Options` have no HDF5 counterpart at all.
///
/// The `*_with_options` constructors take a different suffix. It marks the
/// explicit-configuration variant of an open, in the ordinary Rust sense of
/// `std::fs::OpenOptions`, and the type it takes is visible in the signature.
///
/// The file-space strategy guide has the file-space details behind
/// the table below, and the editing and streaming guides cover the read-write access modes.
///
/// ## Status legend
///
/// | Status | Meaning |
/// |---|---|
/// | **Genuine** | The property changes the on-disk result exactly as HDF5 specifies, verified against libhdf5. |
/// | **Recorded** | Stored in metadata with no effect on storage placement |
/// | **Read-only** | Honored when a file is read, with no write-side effect. |
/// | **Behavioral** | Changes how the crate operates on the file, its memory and its durability, without changing a byte of the result. There is nothing on disk to verify against the C library. |
/// | **Assertion** | Validated on write, and cannot change the emitted format. |
/// | **Unsupported** | No equivalent: the property is absent, or a file requiring it is rejected up front. |
/// | **N/A** | Not meaningful for the on-disk format this crate emits. |
///
/// ## File-creation properties
///
/// Set through `FileBuilder` before `FileBuilder::write` or
/// `FileBuilder::finish`, one at a time or all at once with
/// `FileBuilder::with_create_properties`.
/// `File::create_with_options(path, fcpl, fapl)` applies them
/// on the owned-handle path, mirroring `H5Fcreate(name, flags, fcpl_id, fapl_id)`. It returns an
/// open read-write handle. The constructor rejects incompatible page-buffer combinations before
/// writing, including a page buffer with `SyncPolicy::Always`,
/// nonpersistent paged settings, or a lower bound below [`LibVer::V110`]. The
/// editor preserves the selected address and length widths.
///
/// [`FileSpaceSettings`] configures the file-space rows below. Apply the value with
/// [`with_file_space_settings`](Self::with_file_space_settings). The writer uses separate metadata
/// and raw aggregates under [`FsmAggr`](FileSpaceStrategy::FsmAggr) and
/// [`Aggr`](FileSpaceStrategy::Aggr). With persistence enabled under `FsmAggr`, it records
/// eligible unused aggregate space from creation. Under [`Page`](FileSpaceStrategy::Page),
/// it allocates within pages of the configured size and persists tracked page tails when enabled.
/// Under `Aggr` and [`None`](FileSpaceStrategy::None), persistence is disabled and the
/// threshold is 1. Page size is recorded under every strategy and affects allocation under `Page`.
/// The page-size row distinguishes paged allocation from recording under the other strategies.
///
/// | HDF5 property (C API) | `hdf5-pure` | Status | Behavior |
/// |---|---|---|---|
/// | `H5Pset_sizes` | [`with_offset_width`](Self::with_offset_width), [`with_length_width`](Self::with_length_width) | **Genuine** (2 / 4 / 8 bytes) | Independent address and length widths, defaulting to 8 / 8. Sixteen-byte widths are unsupported. |
/// | `H5Pset_file_space_strategy` | [`fsm_aggr`][space-fsm], [`page`][space-page], [`aggr`][space-aggr], [`none`][space-none] | **Genuine** | Allocation strategy |
/// | `persist` flag | [`with_persistence`][space-persist] | **Genuine** | Manager persistence |
/// | `threshold` | [`with_threshold`][space-threshold] | **Genuine** | Section admission |
/// | `H5Pset_file_space_page_size` | [`with_page_size`][page] | **Genuine/Recorded** | Paging |
/// | `H5Pset_userblock` | [`with_userblock`](Self::with_userblock) | **Genuine** | Reserves a zero-filled prefix with a [`UserblockSize`]. Under [`Page`](FileSpaceStrategy::Page), the writer requires a whole number of pages. `FileBuilder::with_userblock_content` supplies its contents on every output path. |
/// | `H5Pset_libver_bounds` (`fapl`) | [`with_libver_bounds`](Self::with_libver_bounds) | **Genuine** (1.8 / 1.10) | A format selector between the two the writer emits: the writer picks the superblock from `low`, as the C library does: the v2 (HDF5 1.8) one for `Earliest` or `V18`, where the C library writes version 0 for `Earliest`, and the v3 (1.10) one for `V110` or newer. Content that needs the 1.10 format, such as a chunked dataset, uses it for its own object while `high` allows it, and the writer rejects it under a `high` older than `V110`. The writer rejects native complex datatypes under a `high` older than `V200`. An upper bound older than 1.8, or below the lower bound, is rejected with [`FormatError::LibverBoundsUnsatisfiable`]. HDF5 classes this as a file-access property, and it sits here because this crate resolves the bound at write time. |
/// | `H5Pset_fill_value` / `H5Pset_fill_time` (`dcpl`) | `DatasetBuilder::with_fill_value`, `DatasetBuilder::with_fill_time` | **Genuine** (per dataset) | Encodes the fill value and fill time in a v3 Fill Value message, and `Dataset::fill_value` and `Dataset::fill_time` read them back, from this crate's files and the C library's. |
/// | `H5Pset_obj_track_times` (`ocpl`) | none | **Unsupported** | Every object is written with times untracked, which is equivalent to `false`, and tracking cannot be enabled. |
/// | `H5Pset_sym_k` / `H5Pset_istore_k` | none | **N/A** | The v3 superblock omits these fields, and every group is new-style, with link messages and a v2 object header. |
/// | `H5Pset_link_phase_change` (`gcpl`) | [`with_root_group_link_phase_change`](Self::with_root_group_link_phase_change) | **Genuine** | Sets root link thresholds. [`FileBuilder::with_root_group_link_phase_change`](crate::FileBuilder::with_root_group_link_phase_change) sets the same root policy on the builder, [`GroupBuilder::with_link_phase_change`](crate::GroupBuilder::with_link_phase_change) sets each nested group's thresholds when creating a file, and [`StagedGroup::with_link_phase_change`](crate::StagedGroup::with_link_phase_change) sets them when editing in place. |
/// | `H5Pset_link_creation_order` (`gcpl`) | [`with_root_group_link_creation_order`](Self::with_root_group_link_creation_order) | **Genuine** | Sets root link creation-order tracking and indexing. [`FileBuilder::with_root_group_link_creation_order`](crate::FileBuilder::with_root_group_link_creation_order) sets the same root policy on the builder, [`GroupBuilder::with_link_creation_order`](crate::GroupBuilder::with_link_creation_order) sets each nested group's policy when creating a file, and [`StagedGroup::with_link_creation_order`](crate::StagedGroup::with_link_creation_order) sets it when editing in place. |
/// | `H5Pset_est_link_info` (`gcpl`) | none | **Unsupported** | New groups use default entry estimates. |
///
/// [space-fsm]: FileSpaceSettings::fsm_aggr
/// [space-page]: FileSpaceSettings::page
/// [space-aggr]: FileSpaceSettings::aggr
/// [space-none]: FileSpaceSettings::none
/// [space-persist]: hdf5_pure_core::ManagedFileSpaceSettings::with_persistence
/// [space-threshold]: hdf5_pure_core::ManagedFileSpaceSettings::with_threshold
/// [page]: FileSpaceSettings::with_page_size
///
/// ## Compliance and known limits
///
/// The paged and persistent-free-space paths are exercised by C-library crosschecks
/// (`testing/crosscheck/tests/main/file_space/`, `testing/crosscheck/tests/main/bounded_append.rs`): the
/// reference library recovers the strategy, `H5Fget_freespace` equals the crate's tracked total
/// exactly, and the C library reopens a paged file read-write and re-paginates it. The crate also
/// reads and bounded-mutates genuine C-created paged and persisted files. Compliance here means
/// page alignment and structural validity, and it stops short of reproducing the C allocator's
/// intra-page packing byte for byte.
///
/// The limits that come with it:
///
/// - Persistent paged files support staged commits and immediate appends, subject to the
///   access-mode restrictions. Nonpersistent paged files support eligible staged commits, with
///   new allocations in fresh pages. Immediate appends are unsupported. The
///   editing guide gives the attribute-storage and object-reference
///   restrictions.
/// - Persisted free sections and session-reusable space have separate inspection methods:
///   `File::persisted_free_sections` and
///   `File::reusable_free_sections`. Their sections and
///   coordinate systems can differ.
/// - The reader supports File Space Info message versions 0 and 1. The writer emits version 1.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings, FormatError};
/// use hdf5_pure_engine::FileCreateProperties;
///
/// let settings = FileSpaceSettings::page()
///     .with_persistence(true)
///     .with_threshold(128)
///     .with_page_size(FileSpacePageSize::try_from(8192)?)
///     .build();
/// let properties = FileCreateProperties::new().with_file_space_settings(settings);
/// assert_eq!(properties.file_space_settings(), Some(settings));
/// # Ok::<(), FormatError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(alias = "fcpl")]
pub struct FileCreateProperties {
    widths: FormatWidths,
    userblock: UserblockSize,
    libver_bounds: Option<(LibVer, LibVer)>,
    file_space_settings: Option<FileSpaceSettings>,
    root_group_link_phase_change: LinkPhaseChange,
    root_group_link_creation_order: CreationOrder,
}

impl FileCreateProperties {
    /// Constructs properties that reserve zero prefix bytes and leave format and file-space
    /// settings unset, with default root link thresholds, untracked root link creation order, and
    /// eight-byte addresses and lengths.
    pub const fn new() -> Self {
        Self {
            widths: FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: LengthWidth::Eight,
            },
            userblock: UserblockSize::NONE,
            libver_bounds: None,
            file_space_settings: None,
            root_group_link_phase_change: LinkPhaseChange::DEFAULT,
            root_group_link_creation_order: CreationOrder::Untracked,
        }
    }

    /// Selects the superblock's "Size of Offsets" value independently of length fields.
    ///
    /// The default is [`OffsetWidth::Eight`]. libhdf5 configures this property with `H5Pset_sizes`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{LengthWidth, OffsetWidth};
    /// use hdf5_pure_engine::FileCreateProperties;
    ///
    /// let properties = FileCreateProperties::new()
    ///     .with_offset_width(OffsetWidth::Two)
    ///     .with_length_width(LengthWidth::Eight);
    /// assert_eq!(properties.offset_width(), OffsetWidth::Two);
    /// assert_eq!(properties.length_width(), LengthWidth::Eight);
    /// ```
    #[doc(alias = "H5Pset_sizes")]
    #[must_use]
    pub const fn with_offset_width(mut self, width: OffsetWidth) -> Self {
        self.widths.offsets = width;
        self
    }

    /// Selects the superblock's "Size of Lengths" value independently of addresses.
    ///
    /// The default is [`LengthWidth::Eight`]. At 2 and 4 bytes, the writer stores an unlimited
    /// maximum as the largest length the width holds. See
    /// `DatasetBuilder::with_maxshape`. libhdf5
    /// configures this property with `H5Pset_sizes`.
    #[doc(alias = "H5Pset_sizes")]
    #[must_use]
    pub const fn with_length_width(mut self, width: LengthWidth) -> Self {
        self.widths.lengths = width;
        self
    }

    /// Sets the size of the reserved prefix before the HDF5 signature.
    ///
    /// Pass [`UserblockSize::NONE`] to reserve zero bytes. The writer fills the prefix with
    /// zeros, or with bytes passed to
    /// `FileBuilder::with_userblock_content`.
    #[doc(alias = "H5Pset_userblock")]
    #[must_use]
    pub const fn with_userblock(mut self, size: UserblockSize) -> Self {
        self.userblock = size;
        self
    }

    /// Sets bounds on the superblock and layout profile and emitted content.
    ///
    /// The writer selects its 1.8 profile when `low` is [`LibVer::Earliest`] or [`LibVer::V18`]
    /// and its 1.10 profile when `low` is [`LibVer::V110`] or newer. It rejects content
    /// requiring a newer library than `high` with
    /// [`FormatError::LibverTooOldForContent`]
    /// before output. Native complex datatypes require a `high` of [`LibVer::V200`] or omitted
    /// bounds. See `FileBuilder::with_libver_bounds`
    /// for content requirements.
    ///
    /// The writer rejects inverted bounds and an upper bound of [`LibVer::Earliest`] with
    /// [`FormatError::LibverBoundsUnsatisfiable`].
    #[doc(alias = "H5Pset_libver_bounds")]
    #[must_use]
    pub const fn with_libver_bounds(mut self, low: LibVer, high: LibVer) -> Self {
        self.libver_bounds = Some((low, high));
        self
    }

    /// Sets the file-space configuration recorded in the superblock extension.
    ///
    /// Replaces the configured strategy, persistence flag, threshold, and page size together.
    /// Passing [`FileSpaceSettings::default`] requests a recorded File Space Info message.
    /// The writer omits this message when the settings are left unset by [`Self::new`].
    ///
    /// Call [`ManagedFileSpaceSettings::build`](hdf5_pure_core::ManagedFileSpaceSettings::build)
    /// on settings from [`FileSpaceSettings::fsm_aggr`] or [`FileSpaceSettings::page`] first, since
    /// this method is `const` and takes the built value.
    ///
    /// Under library-version bounds, the writer requires a `high` of [`LibVer::V110`] or newer
    /// when settings are configured, and the superblock still follows `low`. It checks the
    /// format bound and constraints between settings when writing.
    #[must_use]
    #[doc(alias = "H5Pset_file_space_strategy")]
    #[doc(alias = "H5Pset_file_space_page_size")]
    pub const fn with_file_space_settings(mut self, settings: FileSpaceSettings) -> Self {
        self.file_space_settings = Some(settings);
        self
    }

    /// Sets the root group's compact and dense link storage thresholds.
    ///
    /// The default is [`LinkPhaseChange::default`]. Nested groups have their own policies, set
    /// through [`GroupBuilder::with_link_phase_change`](crate::GroupBuilder::with_link_phase_change)
    /// when creating a file or
    /// [`StagedGroup::with_link_phase_change`](crate::StagedGroup::with_link_phase_change) when
    /// editing in place.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{FileCreateProperties, LinkPhaseChange};
    ///
    /// let properties = FileCreateProperties::new()
    ///     .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense);
    /// assert_eq!(
    ///     properties.root_group_link_phase_change(),
    ///     LinkPhaseChange::AlwaysDense
    /// );
    /// ```
    #[doc(alias = "H5Pset_link_phase_change")]
    #[must_use]
    pub const fn with_root_group_link_phase_change(mut self, policy: LinkPhaseChange) -> Self {
        self.root_group_link_phase_change = policy;
        self
    }

    /// Sets the root group's link creation-order tracking and indexing policy.
    ///
    /// The default is [`CreationOrder::Untracked`]. Nested groups have their own policies, set
    /// through [`GroupBuilder::with_link_creation_order`](crate::GroupBuilder::with_link_creation_order)
    /// when creating a file or
    /// [`StagedGroup::with_link_creation_order`](crate::StagedGroup::with_link_creation_order) when
    /// editing in place.
    ///
    /// When tracking is enabled, the writer assigns zero-based creation-order values in the order
    /// links are attached to the root group.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{CreationOrder, FileCreateProperties};
    ///
    /// let properties = FileCreateProperties::new()
    ///     .with_root_group_link_creation_order(CreationOrder::Indexed);
    /// assert_eq!(
    ///     properties.root_group_link_creation_order(),
    ///     CreationOrder::Indexed
    /// );
    /// ```
    #[must_use]
    #[doc(alias = "H5Pset_link_creation_order")]
    pub const fn with_root_group_link_creation_order(mut self, order: CreationOrder) -> Self {
        self.root_group_link_creation_order = order;
        self
    }

    /// Returns the configured address width, defaulting to [`OffsetWidth::Eight`].
    pub const fn offset_width(&self) -> OffsetWidth {
        self.widths.offsets
    }

    /// Returns the configured length width, defaulting to [`LengthWidth::Eight`].
    pub const fn length_width(&self) -> LengthWidth {
        self.widths.lengths
    }

    /// Returns the root group's configured thresholds, including the default policy when unset.
    pub const fn root_group_link_phase_change(&self) -> LinkPhaseChange {
        self.root_group_link_phase_change
    }

    /// Returns the root group's configured link creation-order policy, defaulting to
    /// [`CreationOrder::Untracked`].
    pub const fn root_group_link_creation_order(&self) -> CreationOrder {
        self.root_group_link_creation_order
    }

    /// Returns the effective file-space configuration, or `None` if it is unset.
    ///
    /// Explicit default settings are returned as `Some`. The values are normalized as described
    /// by [`FileSpaceSettings`], including under strategies without free-space managers.
    pub const fn file_space_settings(&self) -> Option<FileSpaceSettings> {
        self.file_space_settings
    }

    /// Returns the reserved prefix size, with [`UserblockSize::NONE`] for zero bytes.
    pub const fn userblock(&self) -> UserblockSize {
        self.userblock
    }

    /// Returns the configured library-version bounds, if any.
    pub const fn libver_bounds(&self) -> Option<(LibVer, LibVer)> {
        self.libver_bounds
    }
}

impl Default for FileCreateProperties {
    fn default() -> Self {
        Self::new()
    }
}

/// Internal accessors of [`FileCreateProperties`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait FileCreatePropertiesExt {
    /// Returns the configured offset and length widths together.
    fn widths(&self) -> FormatWidths;
}

impl FileCreatePropertiesExt for FileCreateProperties {
    fn widths(&self) -> FormatWidths {
        self.widths
    }
}
