//! Library-version boundaries for output format selection.
//!
//! [`LibVer::WRITER_DEFAULT`] is the default superblock and layout profile. Datatypes can
//! require a newer library than these structures. During file creation, the writer constrains
//! emitted content according to the bounds configured through
//! `FileBuilder::with_libver_bounds`.

use hdf5_pure_core::Datatype;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::SuperblockVersion;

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
    pub const LATEST: LibVer = LibVer::V200;

    /// The default superblock and layout profile, introduced in HDF5 1.10.
    ///
    /// `FileBuilder` writes a version 3 superblock under this profile.
    /// Emitted datatypes can require a newer library version. Without explicit bounds, the
    /// writer permits native complex datatypes, which require HDF5 2.0.
    /// `FileBuilder::with_libver_bounds` selects a
    /// profile and constrains emitted content. The oldest supported profile is
    /// [`WRITER_OLDEST`](Self::WRITER_OLDEST).
    pub const WRITER_DEFAULT: LibVer = LibVer::V110;

    /// The oldest superblock and layout profile the writer supports.
    ///
    /// Under this HDF5 1.8 profile, the writer uses a version 2 superblock and version 3
    /// layout messages. An upper bound of [`Earliest`](Self::Earliest) is rejected with
    /// [`FormatError::LibverBoundsUnsatisfiable`].
    pub const WRITER_OLDEST: LibVer = LibVer::V18;

    /// Returns the minimum library version required by a superblock version.
    ///
    /// Returns [`Earliest`](Self::Earliest) for versions 0 and 1, [`V18`](Self::V18) for version 2,
    /// and [`V110`](Self::V110) for version 3.
    pub fn from_superblock_version(version: SuperblockVersion) -> LibVer {
        match version {
            SuperblockVersion::Zero | SuperblockVersion::One => LibVer::Earliest,
            SuperblockVersion::Two => LibVer::V18,
            SuperblockVersion::Three => LibVer::V110,
        }
    }

    /// A short, stable label for diagnostics (e.g. error messages).
    pub fn name(self) -> &'static str {
        match self {
            LibVer::Earliest => "earliest",
            LibVer::V18 => "v1.8",
            LibVer::V110 => "v1.10",
            LibVer::V112 => "v1.12",
            LibVer::V114 => "v1.14",
            LibVer::V200 => "v2.0",
        }
    }
}

/// Internal profile-resolution operations of [`LibVer`] shared across workspace crates.
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait LibVerExt: Sized {
    /// Returns the newest supported superblock and layout profile permitted by `bounds`.
    ///
    /// Uses [`LibVer::WRITER_DEFAULT`] when bounds are omitted or when the lower bound exceeds
    /// that profile. [`WritableTarget::require_datatypes`] checks datatype requirements against the
    /// explicit upper bound.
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
            return Ok(LibVer::WRITER_DEFAULT);
        };
        if low > high {
            return Err(FormatError::LibverBoundsUnsatisfiable {
                writes: LibVer::WRITER_DEFAULT.name(),
                requested_low: low.name(),
                requested_high: high.name(),
            });
        }
        let effective_low = low.min(LibVer::WRITER_DEFAULT);
        for candidate in [LibVer::WRITER_DEFAULT, LibVer::WRITER_OLDEST] {
            if candidate >= effective_low && candidate <= high {
                return Ok(candidate);
            }
        }
        Err(FormatError::LibverBoundsUnsatisfiable {
            writes: LibVer::WRITER_DEFAULT.name(),
            requested_low: low.name(),
            requested_high: high.name(),
        })
    }
}

/// A parsed output target with a superblock and layout profile and an optional feature ceiling.
///
/// The parser retains the explicit upper bound separately from the selected profile. The writer
/// checks datatype requirements through [`Self::require_datatypes`] before emission.
#[derive(Clone, Copy)]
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
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use hdf5_pure_core::FormatError;

    use super::{LibVer, LibVerExt};

    /// Unbounded, and any bound admitting the 1.10 format, resolve to it.
    #[test]
    fn bounds_admitting_the_default_format_resolve_to_it() {
        assert_eq!(LibVer::resolve_writable(None).unwrap(), LibVer::V110);
        for (low, high) in [
            (LibVer::Earliest, LibVer::LATEST),
            (LibVer::Earliest, LibVer::V110),
            (LibVer::V110, LibVer::V110),
        ] {
            assert_eq!(
                LibVer::resolve_writable(Some((low, high))).unwrap(),
                LibVer::V110,
                "bounds [{}, {}]",
                low.name(),
                high.name()
            );
        }
    }

    /// A lower bound newer than the 1.10 format this crate writes permits
    /// newer encodings without requiring them, so it resolves to the 1.10 format
    /// written.
    #[test]
    fn a_lower_bound_above_the_default_format_is_satisfied_by_it() {
        for (low, high) in [
            (LibVer::LATEST, LibVer::LATEST),
            (LibVer::V112, LibVer::LATEST),
            (LibVer::V112, LibVer::V112),
            (LibVer::V114, LibVer::V114),
        ] {
            assert_eq!(
                LibVer::resolve_writable(Some((low, high))).unwrap(),
                LibVer::V110,
                "bounds [{}, {}]",
                low.name(),
                high.name()
            );
        }
    }

    /// An upper bound of 1.8 selects the older format, since `high` is what picks
    /// between the two. Only a lower bound the 1.8 format satisfies gets there:
    /// `(V110, V18)` is inverted and rejected.
    #[test]
    fn an_upper_bound_of_1_8_selects_the_older_format() {
        for (low, high) in [(LibVer::Earliest, LibVer::V18), (LibVer::V18, LibVer::V18)] {
            assert_eq!(
                LibVer::resolve_writable(Some((low, high))).unwrap(),
                LibVer::V18,
                "bounds [{}, {}]",
                low.name(),
                high.name()
            );
        }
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
