use alloc::vec::Vec;
use core::fmt;

use crate::DecodedRelativeAddress;
use crate::FormatError;
use crate::quantity::ByteLength;

/// The effective file-space management configuration.
///
/// Combines a strategy, persistence flag, free-section threshold, and checked page size.
/// [`FileSpaceStrategy::Aggr`] and [`FileSpaceStrategy::None`] have no free-space managers,
/// so their persistence flag is always `false` and their threshold is always 1.
///
/// Each strategy has a constructor. [`FileSpaceSettings::aggr`] and [`FileSpaceSettings::none`]
/// return the settings, which have no persistence or threshold setter.
/// [`FileSpaceSettings::fsm_aggr`] and [`FileSpaceSettings::page`] return a
/// [`ManagedFileSpaceSettings`] with a setter for each.
///
/// libhdf5 configures these properties with `H5Pset_file_space_strategy` and
/// `H5Pset_file_space_page_size`. [`FileSpaceInfo`] provides the raw on-disk message fields.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct FileSpaceSettings {
    strategy: FileSpaceStrategy,
    persist: bool,
    threshold: ByteLength,
    page_size: FileSpacePageSize,
}

impl FileSpaceSettings {
    /// Returns a [`ManagedFileSpaceSettings`] for [`FileSpaceStrategy::FsmAggr`], the default
    /// strategy.
    ///
    /// The settings start with persistence disabled, threshold 1, and
    /// [`FileSpacePageSize::DEFAULT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FileSpaceSettings, FileSpaceStrategy};
    ///
    /// let settings = FileSpaceSettings::fsm_aggr()
    ///     .with_persistence(true)
    ///     .with_threshold(64)
    ///     .build();
    /// assert_eq!(settings.strategy(), FileSpaceStrategy::FsmAggr);
    /// assert!(settings.persist());
    /// assert_eq!(settings.threshold(), 64);
    /// ```
    #[must_use]
    pub const fn fsm_aggr() -> ManagedFileSpaceSettings {
        ManagedFileSpaceSettings(Self::with_defaults(FileSpaceStrategy::FsmAggr))
    }

    /// Returns a [`ManagedFileSpaceSettings`] for [`FileSpaceStrategy::Page`].
    ///
    /// The settings start with persistence disabled, threshold 1, and
    /// [`FileSpacePageSize::DEFAULT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy, FormatError};
    ///
    /// let settings = FileSpaceSettings::page()
    ///     .with_persistence(true)
    ///     .with_page_size(FileSpacePageSize::try_from(8192)?)
    ///     .build();
    /// assert_eq!(settings.strategy(), FileSpaceStrategy::Page);
    /// assert_eq!(settings.page_size().get(), 8192);
    /// # Ok::<(), FormatError>(())
    /// ```
    #[must_use]
    pub const fn page() -> ManagedFileSpaceSettings {
        ManagedFileSpaceSettings(Self::with_defaults(FileSpaceStrategy::Page))
    }

    /// Returns settings for [`FileSpaceStrategy::Aggr`].
    ///
    /// The strategy has no free-space managers, so the settings have persistence disabled and
    /// threshold 1, and no setter changes either. [`with_page_size`](Self::with_page_size)
    /// records a page size.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings, FileSpaceStrategy};
    ///
    /// let settings = FileSpaceSettings::aggr().with_page_size(FileSpacePageSize::MAX);
    /// assert_eq!(settings.strategy(), FileSpaceStrategy::Aggr);
    /// assert!(!settings.persist());
    /// assert_eq!(settings.threshold(), 1);
    /// ```
    ///
    /// Persistence is not available:
    ///
    /// ```compile_fail,E0599
    /// use hdf5_pure_core::FileSpaceSettings;
    ///
    /// let settings = FileSpaceSettings::aggr().with_persistence(true);
    /// ```
    #[must_use]
    pub const fn aggr() -> Self {
        Self::with_defaults(FileSpaceStrategy::Aggr)
    }

    /// Returns settings for [`FileSpaceStrategy::None`].
    ///
    /// Like [`aggr`](Self::aggr), the settings have persistence disabled and threshold 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FileSpaceSettings, FileSpaceStrategy};
    ///
    /// let settings = FileSpaceSettings::none();
    /// assert_eq!(settings.strategy(), FileSpaceStrategy::None);
    /// assert!(!settings.persist());
    /// assert_eq!(settings.threshold(), 1);
    /// ```
    #[must_use]
    pub const fn none() -> Self {
        Self::with_defaults(FileSpaceStrategy::None)
    }

    /// Sets the recorded page size, which affects allocation under [`FileSpaceStrategy::Page`].
    ///
    /// Retains `size` under every strategy.
    #[must_use]
    pub const fn with_page_size(mut self, size: FileSpacePageSize) -> Self {
        self.page_size = size;
        self
    }

    /// Returns the strategy for managing file space.
    #[must_use]
    pub const fn strategy(&self) -> FileSpaceStrategy {
        self.strategy
    }

    /// Returns whether free-space managers persist their sections across file close.
    #[must_use]
    pub const fn persist(&self) -> bool {
        self.persist
    }

    /// Returns the minimum free-section size for manager tracking, in bytes.
    #[must_use]
    pub const fn threshold(&self) -> u64 {
        self.threshold.get()
    }

    /// Returns the recorded page size, including under strategies that allocate without pages.
    #[must_use]
    pub const fn page_size(&self) -> FileSpacePageSize {
        self.page_size
    }

    const fn with_defaults(strategy: FileSpaceStrategy) -> Self {
        Self {
            strategy,
            persist: false,
            threshold: Self::DEFAULT_THRESHOLD,
            page_size: FileSpacePageSize::DEFAULT,
        }
    }

    /// The threshold for newly constructed settings and strategies without managers.
    const DEFAULT_THRESHOLD: ByteLength = ByteLength::new(1);
}

impl Default for FileSpaceSettings {
    /// Returns [`Self::fsm_aggr`] built with default settings.
    fn default() -> Self {
        Self::fsm_aggr().build()
    }
}

impl fmt::Debug for FileSpaceSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            strategy,
            persist,
            threshold,
            page_size,
        } = self;
        f.debug_struct("FileSpaceSettings")
            .field("strategy", strategy)
            .field("persist", persist)
            .field("threshold", &threshold.get())
            .field("page_size", page_size)
            .finish()
    }
}

/// Settings for a strategy with free-space managers, before they are built.
///
/// [`FileSpaceSettings::fsm_aggr`] and [`FileSpaceSettings::page`] return this type, the only one
/// with persistence and threshold setters. [`build`](Self::build) returns the
/// [`FileSpaceSettings`]. A function that takes `impl Into<FileSpaceSettings>` accepts this value
/// without `build`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::FileSpaceSettings;
///
/// let managed = FileSpaceSettings::fsm_aggr().with_persistence(true);
/// let settings: FileSpaceSettings = managed.into();
/// assert_eq!(settings, managed.build());
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ManagedFileSpaceSettings(FileSpaceSettings);

impl ManagedFileSpaceSettings {
    /// Sets whether free-space managers persist their sections across file close.
    #[must_use]
    pub const fn with_persistence(mut self, persist: bool) -> Self {
        self.0.persist = persist;
        self
    }

    /// Sets the minimum free-section size, in bytes, for manager tracking.
    ///
    /// Accepts zero.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: u64) -> Self {
        self.0.threshold = ByteLength::new(threshold);
        self
    }

    /// Sets the recorded page size, which affects allocation under [`FileSpaceStrategy::Page`].
    #[must_use]
    pub const fn with_page_size(mut self, size: FileSpacePageSize) -> Self {
        self.0.page_size = size;
        self
    }

    /// Returns the [`FileSpaceSettings`] with the values set so far.
    #[must_use]
    pub const fn build(self) -> FileSpaceSettings {
        self.0
    }
}

impl From<ManagedFileSpaceSettings> for FileSpaceSettings {
    fn from(settings: ManagedFileSpaceSettings) -> Self {
        settings.build()
    }
}

/// Provides the manager tracking threshold as a byte quantity.
pub trait FileSpaceSettingsExt {
    /// Returns the minimum free-section size for manager tracking.
    fn threshold_length(&self) -> ByteLength;
}

impl FileSpaceSettingsExt for FileSpaceSettings {
    fn threshold_length(&self) -> ByteLength {
        self.threshold
    }
}

/// File-space management strategy, mirroring HDF5's `H5F_fspace_strategy_t`
/// (set with `H5Pset_file_space_strategy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileSpaceStrategy {
    /// Free-space managers, aggregators, and the virtual file driver, the
    /// HDF5 default. `H5F_FSPACE_STRATEGY_FSM_AGGR`.
    FsmAggr,
    /// Paged aggregation backed by free-space managers.
    /// `H5F_FSPACE_STRATEGY_PAGE`.
    Page,
    /// Aggregators and the virtual file driver only, no free-space managers.
    /// `H5F_FSPACE_STRATEGY_AGGR`.
    Aggr,
    /// No free-space tracking: allocation only ever appends.
    /// `H5F_FSPACE_STRATEGY_NONE`.
    None,
}

impl fmt::Display for FileSpaceStrategy {
    /// Formats the strategy as `fsm-aggr`, `page`, `aggr`, or `none`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::FsmAggr => "fsm-aggr",
            Self::Page => "page",
            Self::Aggr => "aggr",
            Self::None => "none",
        })
    }
}

/// The raw fields of a File Space Info message in the superblock extension.
///
/// This format-inspection view includes manager addresses and placement metadata. Use
/// [`FileSpaceSettings`] for the effective configuration. `hdf5_pure::File::file_space_info`
/// parses this message, and `hdf5_pure::File::persisted_free_sections` reads its stored free
/// sections.
///
/// A version 0 message has no page size, page-end metadata threshold, or EOA field for
/// self-referential managers, so [`page_size`](Self::page_size),
/// [`page_end_meta_threshold`](Self::page_end_meta_threshold), and
/// [`eoa_pre_fsm`](Self::eoa_pre_fsm) return `None`. Persistent version 0 messages have six
/// manager slots, while version 1 has twelve. The message layouts are defined in "The File Space
/// Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FileSpaceInfo {
    strategy: FileSpaceStrategy,
    persist: bool,
    threshold: u64,
    version_1: Option<FileSpaceInfoVersion1Fields>,
    manager_addrs: Vec<DecodedRelativeAddress>,
}

impl FileSpaceInfo {
    /// Returns the strategy the message stores.
    #[must_use]
    pub const fn strategy(&self) -> FileSpaceStrategy {
        self.strategy
    }

    /// Returns whether the message requests that free space persist across file close.
    ///
    /// A version 1 message can set the flag under [`FileSpaceStrategy::Aggr`] and
    /// [`FileSpaceStrategy::None`], which have no managers. [`settings`](Self::settings) reports
    /// `false` for those strategies.
    #[must_use]
    pub const fn persist(&self) -> bool {
        self.persist
    }

    /// Returns the smallest free-section size the managers track, in bytes.
    ///
    /// For a version 0 message under [`FileSpaceStrategy::Aggr`] or [`FileSpaceStrategy::None`],
    /// the parser supplies 1 in place of the stored threshold.
    /// [`settings`](Self::settings) reports 1 under both strategies for every version.
    #[must_use]
    pub const fn threshold(&self) -> u64 {
        self.threshold
    }

    /// Returns the page size, or `None` for a version 0 message, which stores none.
    #[must_use]
    pub const fn page_size(&self) -> Option<FileSpacePageSize> {
        match self.version_1 {
            Some(fields) => Some(fields.page_size),
            None => None,
        }
    }

    /// Returns the smallest free-section size, in bytes, at the end of a page that the managers
    /// track under paged aggregation, or `None` for a version 0 message.
    #[must_use]
    pub const fn page_end_meta_threshold(&self) -> Option<u16> {
        match self.version_1 {
            Some(fields) => Some(fields.page_end_meta_threshold),
            None => None,
        }
    }

    /// Returns the end of allocation before the self-referential managers allocate their header
    /// and section info, or `None` for a version 0 message.
    #[must_use]
    pub const fn eoa_pre_fsm(&self) -> Option<DecodedRelativeAddress> {
        match self.version_1 {
            Some(fields) => Some(fields.eoa_pre_fsm),
            None => None,
        }
    }

    /// Returns the free-space manager header addresses of a persisting message.
    ///
    /// A version 0 message stores six slots and a version 1 message twelve, with
    /// [`DecodedRelativeAddress::Undefined`] in an unused slot. A message that does not persist
    /// stores none.
    #[must_use]
    pub fn manager_addrs(&self) -> &[DecodedRelativeAddress] {
        &self.manager_addrs
    }

    /// Returns the effective settings of the message.
    ///
    /// Under [`FileSpaceStrategy::Aggr`] and [`FileSpaceStrategy::None`] the settings have
    /// persistence disabled and threshold 1, whatever the message stores. A version 0 message
    /// has [`FileSpacePageSize::DEFAULT`] as its page size.
    #[must_use]
    pub const fn settings(&self) -> FileSpaceSettings {
        let page_size = match self.version_1 {
            Some(fields) => fields.page_size,
            None => FileSpacePageSize::DEFAULT,
        };
        match self.strategy {
            FileSpaceStrategy::FsmAggr => FileSpaceSettings::fsm_aggr()
                .with_persistence(self.persist)
                .with_threshold(self.threshold)
                .with_page_size(page_size)
                .build(),
            FileSpaceStrategy::Page => FileSpaceSettings::page()
                .with_persistence(self.persist)
                .with_threshold(self.threshold)
                .with_page_size(page_size)
                .build(),
            FileSpaceStrategy::Aggr => FileSpaceSettings::aggr().with_page_size(page_size),
            FileSpaceStrategy::None => FileSpaceSettings::none().with_page_size(page_size),
        }
    }
}

impl From<&FileSpaceInfo> for FileSpaceSettings {
    fn from(info: &FileSpaceInfo) -> Self {
        info.settings()
    }
}

/// The message fields a workspace crate supplies to construct a [`FileSpaceInfo`].
///
/// Supply the recorded strategy parameters and manager addresses. Use [`FileSpaceSettings`]
/// for the effective configuration.
#[derive(Clone, Debug)]
pub struct FileSpaceInfoFields {
    pub strategy: FileSpaceStrategy,
    /// Whether the free-space managers persist their sections across file close.
    pub persist: bool,
    /// The smallest free section the managers track, in bytes.
    pub threshold: u64,
    /// The fields that only a version 1 message has, or `None` for a version 0 message.
    pub version_1: Option<FileSpaceInfoVersion1Fields>,
    /// The free-space manager header addresses when [`Self::persist`] is true.
    ///
    /// Use [`DecodedRelativeAddress::Undefined`] for unused slots.
    pub manager_addrs: Vec<DecodedRelativeAddress>,
}

impl FileSpaceInfoFields {
    /// Constructs a [`FileSpaceInfo`], retaining the recorded parameters and manager addresses.
    #[must_use]
    pub fn build(self) -> FileSpaceInfo {
        let Self {
            strategy,
            persist,
            threshold,
            version_1,
            manager_addrs,
        } = self;
        FileSpaceInfo {
            strategy,
            persist,
            threshold,
            version_1,
            manager_addrs,
        }
    }
}

impl From<FileSpaceInfo> for FileSpaceInfoFields {
    fn from(info: FileSpaceInfo) -> Self {
        let FileSpaceInfo {
            strategy,
            persist,
            threshold,
            version_1,
            manager_addrs,
        } = info;
        Self {
            strategy,
            persist,
            threshold,
            version_1,
            manager_addrs,
        }
    }
}

/// The fields of a File Space Info message that only version 1 has.
///
/// A [`FileSpaceInfoFields`] holds these in [`version_1`](FileSpaceInfoFields::version_1).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileSpaceInfoVersion1Fields {
    /// The page size the message stores under every strategy.
    pub page_size: FileSpacePageSize,
    /// The smallest page-end free section the managers track under paged aggregation, in bytes.
    pub page_end_meta_threshold: u16,
    /// The end of allocation before allocating metadata for self-referential managers.
    pub eoa_pre_fsm: DecodedRelativeAddress,
}

/// Internal accessor of [`FileSpaceInfo`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait FileSpaceInfoExt {
    /// Returns the version 1 fields, or `None` for a version 0 message.
    fn version_1(&self) -> Option<FileSpaceInfoVersion1Fields>;
}

impl FileSpaceInfoExt for FileSpaceInfo {
    fn version_1(&self) -> Option<FileSpaceInfoVersion1Fields> {
        self.version_1
    }
}

/// A file space page size in bytes, from 512 bytes to 1 GiB.
///
/// A version 1 File Space Info message stores a page size under every strategy, and under
/// [`FileSpaceStrategy::Page`] every allocation is aligned to it. A version 0 message stores none.
/// The field is defined in "The File Space Info Message" of the [format specification, version
/// 4.0][spec].
///
/// libhdf5 sets this value with `H5Pset_file_space_page_size`, which rejects a page size
/// outside the same range (`H5Pfcpl.c`, HDF5 2.2.0).
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::FileSpacePageSize;
/// use hdf5_pure_core::FormatError;
///
/// let page_size = FileSpacePageSize::try_from(8192)?;
/// assert_eq!(page_size.get(), 8192);
/// assert_eq!(
///     FileSpacePageSize::try_from(256),
///     Err(FormatError::InvalidFileSpacePageSize(256))
/// );
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FileSpacePageSize(u64);

impl FileSpacePageSize {
    /// Returns the page size in bytes.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The smallest page size, 512 bytes.
    ///
    /// libhdf5 calls this value `H5F_FILE_SPACE_PAGE_SIZE_MIN`.
    pub const MIN: Self = Self(512);

    /// The largest page size, 1 GiB.
    ///
    /// libhdf5 calls this value `H5F_FILE_SPACE_PAGE_SIZE_MAX`.
    pub const MAX: Self = Self(1 << 30);

    /// The default page size, 4096 bytes.
    ///
    /// libhdf5 calls this value `H5F_FILE_SPACE_PAGE_SIZE_DEF`.
    pub const DEFAULT: Self = Self(4096);
}

impl TryFrom<u64> for FileSpacePageSize {
    type Error = FormatError;

    /// Converts a page size in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFileSpacePageSize`] if `page_size` is less than 512 bytes or
    /// more than 1 GiB.
    fn try_from(page_size: u64) -> Result<Self, FormatError> {
        if (Self::MIN.get()..=Self::MAX.get()).contains(&page_size) {
            Ok(Self(page_size))
        } else {
            Err(FormatError::InvalidFileSpacePageSize(page_size))
        }
    }
}

impl From<FileSpacePageSize> for u64 {
    fn from(size: FileSpacePageSize) -> Self {
        size.0
    }
}

impl fmt::Display for FileSpacePageSize {
    /// Formats the page size as a decimal byte count.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl Default for FileSpacePageSize {
    /// Returns [`FileSpacePageSize::DEFAULT`], 4096 bytes.
    fn default() -> Self {
        Self::DEFAULT
    }
}
