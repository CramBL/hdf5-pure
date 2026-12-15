use core::fmt;
use core::num::NonZeroU32;

/// A reference datatype with a positive element size and a target kind.
///
/// Class 7 of the datatype message is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceType {
    size: NonZeroU32,
    kind: ReferenceKind,
}

impl ReferenceType {
    /// Constructs a reference datatype with the supplied byte size and target kind.
    #[must_use]
    pub const fn new(size: NonZeroU32, kind: ReferenceKind) -> Self {
        Self { size, kind }
    }

    /// Returns the size of one reference element in bytes.
    #[must_use]
    pub const fn size(self) -> NonZeroU32 {
        self.size
    }

    /// Returns the kind of target this reference identifies.
    #[must_use]
    pub const fn kind(self) -> ReferenceKind {
        self.kind
    }
}

/// The kind of target a reference identifies.
///
/// The format also defines attribute references in "The Datatype Message" of
/// the [format specification, version 4.0][spec], so this enum is non-exhaustive.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferenceKind {
    /// Refers to an object in the file.
    Object,
    /// Refers to a region of a dataset.
    DatasetRegion,
}

impl fmt::Display for ReferenceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Object => "object_ref",
            Self::DatasetRegion => "region_ref",
        })
    }
}
