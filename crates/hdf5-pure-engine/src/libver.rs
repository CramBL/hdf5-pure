//! Library-version boundaries for output format selection.
//!
//! The writer takes the superblock and layout profile from the lower bound, between
//! [`LibVer::WRITER_OLDEST`] and [`LibVer::WRITER_DEFAULT`], and uses [`LibVer::WRITER_DEFAULT`]
//! without bounds. Content that needs a newer format than the profile, such as a chunked dataset
//! or a native complex datatype, uses it for its own object while the upper bound allows it.

use hdf5_pure_core::Datatype;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private::LayoutVersion;

/// A library-version boundary, mirroring HDF5's `H5F_libver_t`.
///
/// Variants are ordered oldest to newest. A later variant understands strictly
/// more of the format than an earlier one. `LibVer` derives `Ord` on that
/// ordering, so bounds can be compared directly.
///
/// Non-exhaustive: the reference library keeps adding boundaries as the format
/// grows, so match with a `_` arm and read the newest supported variant
/// from [`LATEST`](Self::LATEST).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
// `mat::Options` carries a `LibVer` and is itself serializable, so a persisted
// set of MAT options can record which on-disk format it writes.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LibVer {
    /// The earliest format (HDF5 1.0+): version 0/1 superblock, v1
    /// symbol-table groups. Readable by every released HDF5 library.
    Earliest,
    /// HDF5 1.8: version 2 superblock and the "new style" (version 2) object
    /// headers, dense link/attribute storage, and the v2 B-tree indices. The
    /// oldest format this crate's writer emits. See
    /// [`WRITER_OLDEST`](Self::WRITER_OLDEST).
    V18,
    /// HDF5 1.10: version 3 superblock, plus SWMR and the extensible/fixed
    /// array chunk indices. The writer's default superblock and layout profile is
    /// [`WRITER_DEFAULT`](Self::WRITER_DEFAULT).
    V110,
    /// HDF5 1.12.
    V112,
    /// HDF5 1.14.
    V114,
    /// HDF5 2.0: the native complex datatype. This variant is [`LATEST`](Self::LATEST).
    V200,
}

impl LibVer {
    /// The newest library-version boundary represented by this enum, [`V200`](Self::V200).
    ///
    /// Under this upper bound the writer allows all content, native complex datatypes included.
    /// Under this lower bound it uses [`WRITER_DEFAULT`](Self::WRITER_DEFAULT) for the superblock
    /// and layout profile.
    pub const LATEST: Self = Self::V200;

    /// The default superblock and layout profile, introduced in HDF5 1.10.
    ///
    /// `FileBuilder` writes a version 3 superblock and version 4 contiguous layout messages under
    /// this profile. It applies without bounds and under a lower bound of [`V110`](Self::V110) or
    /// newer. Without bounds, the writer allows native complex datatypes, which require HDF5 2.0.
    /// The oldest supported profile is [`WRITER_OLDEST`](Self::WRITER_OLDEST).
    pub const WRITER_DEFAULT: Self = Self::V110;

    /// The oldest superblock and layout profile the writer supports.
    ///
    /// Under this HDF5 1.8 profile, the writer uses a version 2 superblock and version 3
    /// contiguous layout messages. The writer uses it under a lower bound of
    /// [`Earliest`](Self::Earliest) or [`V18`](Self::V18). An upper bound of
    /// [`Earliest`](Self::Earliest) is rejected with [`FormatError::LibverBoundsUnsatisfiable`].
    pub const WRITER_OLDEST: Self = Self::V18;

    /// Returns the minimum library version required by a superblock version.
    ///
    /// Returns [`Earliest`](Self::Earliest) for versions 0 and 1, [`V18`](Self::V18) for version 2,
    /// and [`V110`](Self::V110) for version 3.
    pub fn from_superblock_version(version: SuperblockVersion) -> Self {
        match version {
            SuperblockVersion::Zero | SuperblockVersion::One => Self::Earliest,
            SuperblockVersion::Two => Self::V18,
            SuperblockVersion::Three => Self::V110,
        }
    }

    /// A short, stable label for diagnostics (e.g. error messages).
    pub fn name(self) -> &'static str {
        match self {
            Self::Earliest => "earliest",
            Self::V18 => "v1.8",
            Self::V110 => "v1.10",
            Self::V112 => "v1.12",
            Self::V114 => "v1.14",
            Self::V200 => "v2.0",
        }
    }
}

/// Internal profile-resolution operations of [`LibVer`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait LibVerExt: Sized {
    /// Returns the superblock and layout profile the writer uses for `bounds`.
    ///
    /// The profile is the lower bound, no older than [`LibVer::WRITER_OLDEST`] and no newer than
    /// [`LibVer::WRITER_DEFAULT`], and [`LibVer::WRITER_DEFAULT`] without bounds. The `require_*`
    /// methods of [`WritableTarget`] check content against the upper bound.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverBoundsUnsatisfiable`] if the bounds are inverted or the upper
    /// bound is [`LibVer::Earliest`].
    fn resolve_writable(bounds: Option<(Self, Self)>) -> Result<Self, FormatError>;
}

impl LibVerExt for LibVer {
    fn resolve_writable(bounds: Option<(Self, Self)>) -> Result<Self, FormatError> {
        let Some((low, high)) = bounds else {
            return Ok(Self::WRITER_DEFAULT);
        };
        if low > high || high < Self::WRITER_OLDEST {
            return Err(FormatError::LibverBoundsUnsatisfiable {
                writes: Self::WRITER_DEFAULT.name(),
                requested_low: low.name(),
                requested_high: high.name(),
            });
        }
        Ok(low.clamp(Self::WRITER_OLDEST, Self::WRITER_DEFAULT))
    }
}

/// A parsed output target: the superblock and layout profile and the upper bound on content.
///
/// [`Self::parse`] derives the profile from the lower bound and stores the upper bound. The writer
/// calls the `require_*` methods before emission, one for each kind of content that needs a newer
/// format than the profile.
#[derive(Clone, Copy, Debug)]
pub struct WritableTarget {
    profile: LibVer,
    ceiling: Option<LibVer>,
}

impl WritableTarget {
    /// Parses bounds and selects the superblock and layout profile.
    ///
    /// # Errors
    ///
    /// Returns
    /// [`FormatError::LibverBoundsUnsatisfiable`]
    /// if the bounds are inverted or their upper bound is [`LibVer::Earliest`].
    pub fn parse(bounds: Option<(LibVer, LibVer)>) -> Result<Self, FormatError> {
        Ok(Self {
            profile: LibVer::resolve_writable(bounds)?,
            ceiling: bounds.map(|(_, high)| high),
        })
    }

    /// Returns the profile used for superblock and layout versions.
    pub fn profile(self) -> LibVer {
        self.profile
    }

    /// Checks recursive datatype requirements against this target.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`]
    /// if the upper bound is older than [`LibVer::V200`] and a datatype contains native complex
    /// content.
    pub fn require_datatypes<'a>(
        self,
        datatypes: impl IntoIterator<Item = &'a Datatype>,
    ) -> Result<(), FormatError> {
        if datatypes.into_iter().any(contains_complex) {
            // H5Tcomplex_create introduces native complex in H5Tcomplex.c, HDF5 2.0.0.
            return self.require("a native complex datatype", LibVer::V200);
        }
        Ok(())
    }

    /// Checks that the upper bound allows a chunked, filtered, or resizable dataset.
    ///
    /// The writer writes such a dataset with a version 4 layout message and a 1.10 chunk index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if the upper bound is older than
    /// [`LibVer::V110`].
    pub fn require_chunked_storage(self) -> Result<(), FormatError> {
        self.require("a chunked, filtered, or resizable dataset", LibVer::V110)
    }

    /// Checks that the upper bound allows file-space settings.
    ///
    /// A File Space Info message records them.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if the upper bound is older than
    /// [`LibVer::V110`].
    pub fn require_file_space_settings(self) -> Result<(), FormatError> {
        self.require("a file-space setting", LibVer::V110)
    }

    /// Checks that the upper bound allows a data layout message of `version`.
    ///
    /// The upper bound always allows version 3, and version 4 needs [`LibVer::V110`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if the upper bound is older than the
    /// library version of `version`.
    pub fn require_layout_version(self, version: LayoutVersion) -> Result<(), FormatError> {
        match version {
            LayoutVersion::Three => Ok(()),
            LayoutVersion::Four => self.require("a version 4 data layout message", LibVer::V110),
        }
    }

    fn require(self, content: &'static str, needs: LibVer) -> Result<(), FormatError> {
        match self.ceiling {
            Some(ceiling) if ceiling < needs => Err(FormatError::LibverTooOldForContent {
                content,
                needs: needs.name(),
                writing: ceiling.name(),
            }),
            _ => Ok(()),
        }
    }
}

fn contains_complex(datatype: &Datatype) -> bool {
    match datatype {
        Datatype::Complex(_) => true,
        Datatype::Array(array) => contains_complex(array.base_type()),
        Datatype::Enumeration(datatype) => contains_complex(datatype.base_type()),
        Datatype::Compound(compound) => compound
            .members()
            .iter()
            .any(|member| contains_complex(member.datatype())),
        Datatype::VariableLength(kind) => contains_complex(kind.base_type()),
        Datatype::FixedPoint(_)
        | Datatype::FloatingPoint(_)
        | Datatype::Time(_)
        | Datatype::String(_)
        | Datatype::BitField(_)
        | Datatype::Opaque(_)
        | Datatype::Reference(_)
        | _ => false,
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::FormatError;

    use super::{LibVer, LibVerExt as _};

    #[rstest::rstest]
    #[case::unbounded(None, LibVer::V110)]
    #[case::earliest_to_v18(Some((LibVer::Earliest, LibVer::V18)), LibVer::V18)]
    #[case::earliest_to_latest(Some((LibVer::Earliest, LibVer::LATEST)), LibVer::V18)]
    #[case::v18_only(Some((LibVer::V18, LibVer::V18)), LibVer::V18)]
    #[case::v18_to_latest(Some((LibVer::V18, LibVer::LATEST)), LibVer::V18)]
    #[case::v110_only(Some((LibVer::V110, LibVer::V110)), LibVer::V110)]
    #[case::v110_to_latest(Some((LibVer::V110, LibVer::LATEST)), LibVer::V110)]
    #[case::v112_only(Some((LibVer::V112, LibVer::V112)), LibVer::V110)]
    #[case::latest_only(Some((LibVer::LATEST, LibVer::LATEST)), LibVer::V110)]
    fn the_lower_bound_selects_the_written_format(
        #[case] bounds: Option<(LibVer, LibVer)>,
        #[case] expected: LibVer,
    ) {
        assert_eq!(LibVer::resolve_writable(bounds).unwrap(), expected);
    }

    #[rstest::rstest]
    #[case::earliest_only(LibVer::Earliest, LibVer::Earliest, "earliest", "earliest")]
    #[case::latest_below_v18(LibVer::LATEST, LibVer::V18, "v2.0", "v1.8")]
    #[case::v114_below_v110(LibVer::V114, LibVer::V110, "v1.14", "v1.10")]
    #[case::latest_below_v112(LibVer::LATEST, LibVer::V112, "v2.0", "v1.12")]
    #[case::v112_below_v110(LibVer::V112, LibVer::V110, "v1.12", "v1.10")]
    #[case::v110_below_v18(LibVer::V110, LibVer::V18, "v1.10", "v1.8")]
    fn bounds_admitting_no_format_this_crate_writes_are_rejected(
        #[case] low: LibVer,
        #[case] high: LibVer,
        #[case] requested_low: &'static str,
        #[case] requested_high: &'static str,
    ) {
        assert_eq!(
            LibVer::resolve_writable(Some((low, high))).unwrap_err(),
            FormatError::LibverBoundsUnsatisfiable {
                writes: "v1.10",
                requested_low,
                requested_high,
            }
        );
    }
}
