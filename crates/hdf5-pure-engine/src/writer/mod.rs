//! Builders for creating HDF5 files and groups.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
#[cfg(feature = "std")]
use std::io::{BufWriter, Write};
#[cfg(feature = "fs")]
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::SoftLink;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::AttributeMessage;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::FileOutput;
use hdf5_pure_io::__private::ByteWriter;
use hdf5_pure_io::__private::EmissionError;
#[cfg(feature = "std")]
use hdf5_pure_io::__private::IoWriter;

use crate::creation_order::CreationOrder;
use crate::error::{Error, FormatError};
use crate::file_create_properties::FileCreateProperties;
use crate::file_writer::FileWriter as FormatWriter;
use crate::libver::LibVer;
use crate::link_phase_change::LinkPhaseChange;
use crate::object_path::ObjectTarget;
use crate::type_builders::{
    DatasetBuilder as FormatDatasetBuilder, GroupBuilder as FormatGroupBuilder,
};

/// Builder for creating a new HDF5 file.
///
/// Staged attribute names are parsed before output by [`Self::finish`], `Self::finish_to`, and
/// `Self::write`. These methods return [`Error::Format`] with
/// [`FormatError::InvalidAttributeName`] for empty names or embedded null bytes, and
/// [`FormatError::AttributeFieldTooLong`] if a name and its null terminator exceed [`u16::MAX`]
/// bytes. Slashes, dots, and whitespace are permitted.
///
/// Link names within each group, including the root group, must be unique across datasets,
/// subgroups, committed datatypes, soft links, and external links. [`Self::finish`],
/// `Self::finish_to`, and `Self::write` return [`Error::Format`] with
/// [`FormatError::DuplicateLinkName`] if two children in the same group share a name.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::AttrValue;
/// use hdf5_pure_engine::FileBuilder;
///
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("data").with_data(&[1.0, 2.0, 3.0]);
/// builder.set_attr("version", AttrValue::I64(1));
/// let bytes = builder.finish()?;
/// assert_eq!(&bytes[..4], b"\x89HDF");
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
pub struct FileBuilder {
    writer: FormatWriter,
}

impl FileBuilder {
    /// Creates an empty file builder.
    pub fn new() -> Self {
        Self {
            writer: FormatWriter::new(),
        }
    }

    /// Creates a dataset in the root group under `name`, and returns the builder that
    /// configures its data, shape, and attributes.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The write reports [`FormatError::InvalidLinkName`] for a name that is not a component
    /// of an object path, and [`FormatError::DuplicateLinkName`] if another child in the root
    /// group has the same name.
    pub fn create_dataset(&mut self, name: &str) -> &mut FormatDatasetBuilder {
        self.writer.root_mut().create_dataset(name)
    }

    /// Creates and attaches a group in the root group under `name`, and returns a builder for
    /// configuring its children, attributes, and link policies.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// When producing output, [`Self::finish`], `Self::finish_to`, and `Self::write` return
    /// [`Error::Format`] with [`FormatError::InvalidLinkName`] for a name that is not a
    /// component of an object path, and [`FormatError::DuplicateLinkName`] if another child in
    /// the root group has the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut builder = FileBuilder::new();
    /// let sensors = builder.create_group("sensors");
    /// sensors.create_dataset("pressure").with_data(&[101.3_f32, 101.5]);
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_group(&mut self, name: &str) -> &mut FormatGroupBuilder {
        self.writer.root_mut().create_group(name)
    }

    /// Configures and attaches a group in the root group under `name`.
    ///
    /// Calls `configure` once with a temporary builder, then attaches the finished group to the
    /// root group. The writer attaches the group under `name`, including when `configure` replaces
    /// the builder. If `name` is empty, is `.`, or contains `/` or a NUL byte, the writer skips
    /// `configure` and [`Self::finish`], `Self::finish_to`, and `Self::write` return
    /// [`Error::Format`] with [`FormatError::InvalidLinkName`].
    ///
    /// If `configure` panics, the writer leaves this file's staged groups unchanged. When producing
    /// output, the writer checks link-name uniqueness, staged datasets, and attributes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_group_with("run", |run| {
    ///     run.set_attr("version", AttrValue::I32(1));
    ///     run.create_dataset("time").with_data(&[0.0, 1.0]);
    ///     run.create_group_with("sensor", |sensor| {
    ///         sensor.create_dataset("values").with_data(&[12, 15]);
    ///     });
    /// });
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), Error>(())
    /// ```
    pub fn create_group_with(
        &mut self,
        name: &str,
        configure: impl FnOnce(&mut FormatGroupBuilder),
    ) -> &mut Self {
        self.writer.root_mut().create_group_with(name, configure);
        self
    }

    /// Stages a named datatype in the root group for datasets and attributes to share.
    ///
    /// `name` must be a nonempty object-path component other than `.`. When producing output, the
    /// writer returns [`FormatError::InvalidLinkName`] for an invalid component and
    /// [`FormatError::DuplicateLinkName`] if another child in the root group has the same name.
    ///
    /// Reference the datatype with
    /// [`DatasetBuilder::with_committed_datatype`](crate::DatasetBuilder::with_committed_datatype),
    /// [`DatasetBuilder::set_attr_committed`](crate::DatasetBuilder::set_attr_committed),
    /// [`GroupBuilder::set_attr_committed`](crate::GroupBuilder::set_attr_committed), or
    /// [`Self::set_attr_committed`]. The writer rejects unresolved references and datatypes that
    /// disagree with the referring dataset or attribute.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::Datatype;
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut b = FileBuilder::new();
    /// b.commit_datatype("mytype", Datatype::i32());
    /// b.create_dataset("d")
    ///     .with_data(&[1, 2, 3])
    ///     .with_committed_datatype("mytype");
    /// let bytes = b.finish().unwrap();
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// ```
    pub fn commit_datatype(&mut self, name: &str, datatype: Datatype) -> &mut Self {
        self.writer.root_mut().commit_datatype(name, datatype);
        self
    }

    /// Stages a soft link to `target` in the root group under `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The writer stores `target` without resolving it, so dangling soft links are permitted. When
    /// producing output, [`Self::finish`], `Self::finish_to`, and `Self::write` return
    /// [`Error::Format`] with [`FormatError::InvalidLinkName`] for an invalid component and
    /// [`FormatError::DuplicateLinkName`] if another child in the root group has the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::SoftLink;
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("values").with_data(&[1_i32, 2, 3]);
    /// builder.create_soft_link("alias", SoftLink::new("/values")?);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("alias")?.read::<i32>()?, [1, 2, 3]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_soft_link(&mut self, name: &str, target: SoftLink) -> &mut Self {
        self.writer.root_mut().create_soft_link(name, target);
        self
    }

    /// Stages an external link to `target` in the root group under `name`.
    ///
    /// `name` is one link name: not empty, not `.`, and containing neither `/` nor a NUL byte.
    /// The writer stores `target` without opening the external file. When producing output,
    /// [`Self::finish`], `Self::finish_to`, and `Self::write` return [`Error::Format`] with
    /// [`FormatError::InvalidLinkName`] for an invalid component and
    /// [`FormatError::DuplicateLinkName`] if another child in the root group has the same name.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{ExternalLink, LinkTarget};
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// let target = ExternalLink::new("other.h5", "/group/data")?;
    /// builder.create_external_link("external", target.clone());
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let link = file.root().link("external")?;
    /// assert_eq!(
    ///     link.as_ref().map(|link| link.target()),
    ///     Some(&LinkTarget::External(target)),
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn create_external_link(&mut self, name: &str, target: ExternalLink) -> &mut Self {
        self.writer.root_mut().create_external_link(name, target);
        self
    }

    /// Stages a root-group attribute using the committed datatype at `path`.
    ///
    /// The datatype implied by `value` must match the datatype committed at `path`.
    /// When producing output, the writer returns [`Error::Format`] with
    /// [`FormatError::InvalidLinkName`] if any component of `path` contains a NUL byte.
    /// See [`Self::commit_datatype`] for committed types and [`Self::set_attr`] for replacement
    /// and ordering.
    pub fn set_attr_committed(&mut self, name: &str, value: AttrValue, path: &str) -> &mut Self {
        self.writer.root_mut().set_attr_committed(name, value, path);
        self
    }

    /// Replaces every file-creation property, including the root group's link policy.
    ///
    /// The writer resets properties left unset in `properties` to their defaults, including
    /// library-version bounds and both file widths. Apply a shared [`FileCreateProperties`] first,
    /// then override individual properties for this file with setters.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{LengthWidth, OffsetWidth, UserblockSize};
    /// use hdf5_pure_engine::{FileBuilder, FileCreateProperties, LibVer};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    /// builder.with_offset_width(OffsetWidth::Two).with_length_width(LengthWidth::Four);
    /// // Reset the format bounds and both widths.
    /// builder.with_create_properties(
    ///     FileCreateProperties::new().with_userblock(UserblockSize::MIN),
    /// );
    /// builder.create_dataset("values").with_data(&[1.0]);
    ///
    /// let bytes = builder.finish()?;
    /// assert_eq!(bytes[512 + 8], 3); // version 3 superblock after the userblock
    /// assert_eq!(bytes[512 + 9], 8); // 8-byte offsets
    /// assert_eq!(bytes[512 + 10], 8); // 8-byte lengths
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "fcpl")]
    pub fn with_create_properties(&mut self, properties: FileCreateProperties) -> &mut Self {
        self.writer.apply_create_properties(&properties);
        self
    }

    /// Sets the address width, independently of the length width.
    ///
    /// The default is [`OffsetWidth::Eight`]. See [`FileCreateProperties::with_offset_width`]
    /// for supported widths and [`Self::with_create_properties`] for replacement behavior.
    pub fn with_offset_width(&mut self, width: OffsetWidth) -> &mut Self {
        self.writer.with_offset_width(width);
        self
    }

    /// Sets the length width, independently of the address width.
    ///
    /// The default is [`LengthWidth::Eight`]. See [`FileCreateProperties::with_length_width`]
    /// for dataspace limits and [`Self::with_create_properties`] for replacement behavior.
    pub fn with_length_width(&mut self, width: LengthWidth) -> &mut Self {
        self.writer.with_length_width(width);
        self
    }

    /// Sets the size of the reserved prefix before the HDF5 signature.
    ///
    /// Use [`UserblockSize::MIN`] for 512 bytes and [`UserblockSize::try_from`] to check a raw
    /// byte count. Pass [`UserblockSize::NONE`] to reserve zero bytes.
    ///
    /// The writer fills the prefix with zeros unless content is supplied through
    /// [`with_userblock_content`](Self::with_userblock_content). Paged output requires a
    /// userblock aligned to the file-space page size.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::UserblockSize;
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_userblock(UserblockSize::MIN);
    /// let raw_size = 1024;
    /// builder.with_userblock(UserblockSize::try_from(raw_size)?);
    /// builder.create_dataset("data").with_data(&[1, 2, 3]);
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[1024..1028], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn with_userblock(&mut self, size: UserblockSize) -> &mut Self {
        self.writer.with_userblock(size);
        self
    }

    /// Sets the bytes at the start of the reserved userblock.
    ///
    /// The writer writes `content`, then fills the remaining prefix with zeros.
    /// [`finish`](Self::finish), `finish_to`, and `write`
    /// return [`Error::Format`] with [`FormatError::UserblockContentTooLarge`] if the content
    /// exceeds the size set by [`with_userblock`](Self::with_userblock).
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::UserblockSize;
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_userblock(UserblockSize::MIN);
    /// builder.with_userblock_content(b"my wrapper format's header");
    /// builder.create_dataset("x").with_data(&[1.0, 2.0]);
    ///
    /// let bytes = builder.finish().unwrap();
    /// assert_eq!(&bytes[..26], b"my wrapper format's header");
    /// // The rest of the region is zero-filled, and the HDF5 signature follows it.
    /// assert!(bytes[26..512].iter().all(|&b| b == 0));
    /// assert_eq!(&bytes[512..516], b"\x89HDF");
    /// ```
    pub fn with_userblock_content(&mut self, content: &[u8]) -> &mut Self {
        self.writer.with_userblock_content(content);
        self
    }

    /// Sets bounds on the superblock and layout profile and emitted content.
    ///
    /// The writer emits the 1.8 and 1.10 formats and picks one from `low`. Under a `low` of
    /// [`LibVer::Earliest`] or [`LibVer::V18`], it writes a version 2 superblock and version 3
    /// layout messages. Under a `low` of [`LibVer::V110`] or newer, it writes a version 3
    /// superblock and version 4 layout messages. Without bounds, the writer uses
    /// [`LibVer::WRITER_DEFAULT`], the 1.10 format.
    ///
    /// The writer writes content that needs the 1.10 format in it and the rest of the file in
    /// the format of `low`. Under a `low` of [`LibVer::V18`], a 1.8 library opens the file and
    /// reads the other objects. That content is a chunked, filtered, or resizable dataset and explicit file-space settings.
    /// Under a `high` of [`LibVer::V18`] the writer rejects it with [`Error::Format`] containing
    /// [`FormatError::LibverTooOldForContent`]. When producing output, it rejects inverted
    /// bounds and a `high` of [`LibVer::Earliest`] with [`Error::Format`] containing
    /// [`FormatError::LibverBoundsUnsatisfiable`].
    /// `File::open_swmr_writer` requires a version 3 superblock, so a file for it needs a `low`
    /// of [`LibVer::V110`] or newer.
    ///
    /// Native complex datatypes require HDF5 2.0, including when nested in compounds, arrays,
    /// or variable-length sequences. The writer rejects these datatypes in dataset definitions,
    /// committed datatypes, and attributes under a `high` older than [`LibVer::V200`]. It
    /// returns [`Error::Format`] containing [`FormatError::LibverTooOldForContent`] before
    /// output. Native complex output is allowed under a `high` of [`LibVer::V200`] and when
    /// bounds are omitted.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{FileBuilder, LibVer};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    /// builder.create_dataset("values").with_data(&[1.0, 2.0, 3.0]);
    /// let bytes = builder.finish().unwrap();
    /// assert_eq!(bytes[8], 2); // version 2 superblock
    /// ```
    ///
    /// Under a `high` that allows a chunked dataset, the superblock stays in the format of
    /// `low`:
    ///
    /// ```
    /// use hdf5_pure_engine::{FileBuilder, LibVer};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_libver_bounds(LibVer::V18, LibVer::LATEST);
    /// builder.create_dataset("plain").with_data(&[1.0, 2.0, 3.0]);
    /// builder.create_dataset("chunked").with_data(&[1.0, 2.0, 3.0]).with_chunks(&[2]);
    /// let bytes = builder.finish().unwrap();
    /// assert_eq!(bytes[8], 2); // version 2 superblock
    /// ```
    ///
    /// The writer checks a dataset's datatype against the bound even when storage is unallocated:
    ///
    /// ```
    /// use hdf5_pure_core::{
    ///     ComplexType, Datatype, DatatypeByteOrder, FloatingPointType, FormatError,
    /// };
    /// use hdf5_pure_engine::{Error, FileBuilder, LibVer};
    ///
    /// let component = FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian);
    /// let datatype = Datatype::Complex(ComplexType::new(component)?);
    /// let mut builder = FileBuilder::new();
    /// builder.with_libver_bounds(LibVer::Earliest, LibVer::V114);
    /// builder.create_dataset("z").with_unallocated_storage(datatype, &[1]);
    ///
    /// let Error::Format(error) = builder.finish().unwrap_err() else {
    ///     panic!("expected incompatible content");
    /// };
    /// assert_eq!(error, FormatError::LibverTooOldForContent {
    ///     content: "a native complex datatype",
    ///     needs: "v2.0",
    ///     writing: "v1.14",
    /// });
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn with_libver_bounds(&mut self, low: LibVer, high: LibVer) -> &mut Self {
        self.writer.with_libver_bounds(low, high);
        self
    }

    /// Sets the file-space configuration recorded in the superblock extension.
    ///
    /// Applies the same setting as [`FileCreateProperties::with_file_space_settings`], replacing
    /// the strategy, persistence flag, threshold, and page size together. Explicit default
    /// settings request a recorded File Space Info message. Under library-version bounds they
    /// need a `high` of [`LibVer::V110`] or newer, and the superblock still follows `low`.
    ///
    /// [`Self::with_create_properties`] replaces all creation properties, including clearing this
    /// setting when the supplied properties leave it unset.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FileSpacePageSize, FileSpaceSettings};
    /// use hdf5_pure_engine::{FileBuilder, FileCreateProperties};
    ///
    /// let user_input = 3000;
    /// let size = FileSpacePageSize::try_from(user_input)?;
    /// let settings = FileSpaceSettings::default().with_page_size(size);
    /// let properties = FileCreateProperties::new().with_file_space_settings(settings);
    /// assert_eq!(properties.file_space_settings(), Some(settings));
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_create_properties(properties);
    /// builder.with_file_space_settings(settings.with_page_size(FileSpacePageSize::DEFAULT));
    /// let bytes = builder.finish()?;
    /// assert_eq!(&bytes[..4], b"\x89HDF");
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn with_file_space_settings(
        &mut self,
        settings: impl Into<FileSpaceSettings>,
    ) -> &mut Self {
        self.writer.with_file_space_settings(settings);
        self
    }

    /// Sets the root group's compact and dense link storage thresholds.
    ///
    /// Applies the same policy as [`FileCreateProperties::with_root_group_link_phase_change`].
    /// The writer stores links compactly through the policy's maximum and uses dense storage
    /// above it, using compact storage for an empty root group even under
    /// [`LinkPhaseChange::AlwaysDense`].
    ///
    /// [`Self::with_create_properties`] replaces all creation properties, resetting this policy
    /// to [`LinkPhaseChange::default`] when the supplied properties leave it at the default.
    /// Configure nested groups through
    /// [`GroupBuilder::with_link_phase_change`](crate::GroupBuilder::with_link_phase_change).
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder, LinkPhaseChange};
    ///
    /// let policy = LinkPhaseChange::from_constants::<2, 1>();
    /// let mut builder = FileBuilder::new();
    /// builder.with_root_group_link_phase_change(policy);
    /// for index in 0..3 {
    ///     builder
    ///         .create_dataset(&format!("value_{index}"))
    ///         .with_data(&[index]);
    /// }
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.root().link_phase_change()?, policy);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_phase_change")]
    pub fn with_root_group_link_phase_change(&mut self, policy: LinkPhaseChange) -> &mut Self {
        self.writer.root_mut().set_link_phase_change(policy);
        self
    }

    /// Sets the root group's link creation-order tracking and indexing policy.
    ///
    /// Applies the same policy as [`FileCreateProperties::with_root_group_link_creation_order`].
    /// The default is [`CreationOrder::Untracked`]. When tracking is enabled, the writer assigns
    /// zero-based creation-order values in the order links are attached to the root group across
    /// [`Self::create_dataset`], [`Self::commit_datatype`], [`Self::create_group`],
    /// [`Self::create_group_with`], [`Self::create_soft_link`], and
    /// [`Self::create_external_link`].
    ///
    /// [`Self::with_create_properties`] replaces all creation properties, resetting this policy
    /// when the supplied properties leave it untracked. Configure nested groups through
    /// [`GroupBuilder::with_link_creation_order`](crate::GroupBuilder::with_link_creation_order).
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{CreationOrder, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.with_root_group_link_creation_order(CreationOrder::Indexed);
    /// builder.create_dataset("second").with_data(&[2]);
    /// builder.create_dataset("first").with_data(&[1]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.root().link_creation_order()?, CreationOrder::Indexed);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    #[doc(alias = "H5Pset_link_creation_order")]
    pub fn with_root_group_link_creation_order(&mut self, order: CreationOrder) -> &mut Self {
        self.writer.root_mut().set_link_creation_order(order);
        self
    }

    /// Stages an attribute for the root group.
    ///
    /// The writer replaces a staged attribute with the same name and preserves its first insertion
    /// position. The replacement includes its value and datatype information.
    pub fn set_attr(&mut self, name: &str, value: AttrValue) -> &mut Self {
        self.writer.root_mut().set_attr(name, value);
        self
    }

    /// Serializes the staged file into memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the staged content cannot be serialized, including a
    /// variable-length element count greater than [`u32::MAX`], a field that exceeds the
    /// configured address or length width, [`FormatError::InvalidLinkName`] for an invalid link
    /// name or target path component, [`FormatError::DuplicateLinkName`] if two children in the
    /// same group share a name, [`FormatError::DatasetRawDataDatatypeUnsupported`] for raw bytes
    /// of a datatype that contains variable-length data or references,
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] for a datatype that does not fit
    /// staged variable-length strings, or [`FormatError::DatasetReferenceTargetMismatch`] for
    /// path references at positions other than those of the datatype's object references.
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        Ok(self.writer.finish()?)
    }

    /// Serializes the file directly to a [`Write`] sink, without first buffering
    /// the whole file in memory.
    ///
    /// Produces byte-for-byte the same file as [`finish`](Self::finish). For datasets staged
    /// with [`DatasetBuilder::with_data_producer`](crate::DatasetBuilder::with_data_producer),
    /// emits one block at a time from a reusable buffer. For datasets staged with verbatim chunk
    /// providers, reads and writes one encoded chunk at a time. The writer retains file metadata
    /// and supplied dataset buffers during layout planning.
    ///
    /// The writer plans addresses before output and writes forward without seeking. On failure,
    /// bytes already written remain in the sink.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] with the original write or flush error if output fails, or
    /// [`Error::Format`] if the settings or data cannot be serialized, including
    /// [`FormatError::InvalidLinkName`] for an invalid link name or target path component,
    /// [`FormatError::DuplicateLinkName`] for duplicate link names within a group,
    /// [`FormatError::DatasetRawDataDatatypeUnsupported`] for raw bytes of a datatype that
    /// contains variable-length data or references,
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] for a datatype that does not fit
    /// staged variable-length strings, and [`FormatError::DatasetReferenceTargetMismatch`] for
    /// path references at positions other than those of the datatype's object references.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::FileBuilder;
    ///
    /// let build = || {
    ///     let mut b = FileBuilder::new();
    ///     b.create_dataset("x").with_data(&[1.0, 2.0, 3.0]);
    ///     b
    /// };
    ///
    /// let mut streamed: Vec<u8> = Vec::new();
    /// build().finish_to(&mut streamed).unwrap();
    /// assert_eq!(build().finish().unwrap(), streamed);
    /// ```
    #[cfg(feature = "std")]
    pub fn finish_to<W: Write>(self, w: W) -> Result<(), Error> {
        let mut writer = IoWriter::new(BufWriter::new(w));
        self.finish_to_writer(&mut writer)
            .map_err(|error| match error {
                EmissionError::Format(error) => Error::Format(error),
                EmissionError::Writer(error) => Error::Io(error),
            })?;
        writer.into_inner().flush().map_err(Error::Io)
    }

    /// Serializes the file to `path`, replacing any file there.
    ///
    /// The writer opens `path` when the first byte is ready, takes an exclusive lock on it, and
    /// then truncates it. A rejection before output, including incompatible format bounds or
    /// userblock settings, or a lock that another handle holds, leaves an existing file at `path`
    /// unchanged. A failure after the truncation leaves a partial file and loses the previous
    /// contents, as [`finish_to`](Self::finish_to) describes.
    ///
    /// The `HDF5_USE_FILE_LOCKING` environment variable applies as
    /// [`FileLocking`](crate::FileLocking) describes. A device and a pipe are written without a
    /// lock, and so is a file on a filesystem without locks unless the variable enables locking.
    ///
    /// # Errors
    ///
    /// Returns [`Error::FileLocked`] if another handle holds a conflicting lock on `path`, such as
    /// the shared lock of [`File::open`](crate::File::open),
    /// [`Error::Io`] for other storage errors, or [`Error::Format`] if the settings or data are
    /// invalid, including [`FormatError::InvalidLinkName`] for an invalid link name or target
    /// path component, [`FormatError::DuplicateLinkName`] for duplicate link names within a
    /// group, [`FormatError::DatasetRawDataDatatypeUnsupported`] for raw bytes of a datatype
    /// that contains variable-length data or references,
    /// [`FormatError::DatasetVariableLengthDatatypeMismatch`] for a datatype that does not fit
    /// staged variable-length strings, and [`FormatError::DatasetReferenceTargetMismatch`] for
    /// path references at positions other than those of the datatype's object references.
    #[cfg(feature = "fs")]
    pub fn write<P: AsRef<Path>>(self, path: P) -> Result<(), Error> {
        let mut output = FileOutput::new(path.as_ref(), None);
        self.finish_to_writer(&mut output)
            .map_err(|error| match error {
                EmissionError::Format(error) => Error::Format(error),
                EmissionError::Writer(error) => Error::from(error),
            })?;
        Ok(output.finish()?)
    }
}

/// Internal root-group and streaming operations of [`FileBuilder`] shared across workspace crates.
pub trait FileBuilderExt: Sized {
    /// Attaches a detached group to the root group.
    fn add_group(&mut self, group: FormatGroupBuilder);

    /// Attaches an encoded attribute message to the root group, written as given except for its
    /// datatype location.
    ///
    /// See [`FileBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::Verbatim`](crate::type_builders::AttrSpec::Verbatim) for
    /// preserved metadata and supported datatypes.
    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    );

    /// Attaches a variable-length string attribute to the root group with the datatype and
    /// dataspace of `message`, staging `strings` into a heap of this file's own.
    ///
    /// See [`FileBuilder::set_attr`] for replacement and ordering. When
    /// `committed_datatype_target` is set, the writer resolves that target to its destination
    /// address. See [`AttrSpec::VerbatimVarLen`](crate::type_builders::AttrSpec::VerbatimVarLen).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if a string exceeds [`u32::MAX`]
    /// bytes.
    fn set_attr_var_len_verbatim(
        &mut self,
        message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError>;

    /// Serializes the staged file directly to `writer` in ascending-address order.
    ///
    /// # Errors
    ///
    /// Returns [`EmissionError::Format`] if planning or serialization fails, including capacity
    /// errors from [`ByteWriter::reserve`]. Returns [`EmissionError::Writer`] with the original
    /// output error if a write fails. Either kind of failure can leave partially written output.
    fn finish_to_writer<W: ByteWriter>(self, writer: &mut W)
    -> Result<(), EmissionError<W::Error>>;
}

impl FileBuilderExt for FileBuilder {
    fn add_group(&mut self, group: FormatGroupBuilder) {
        self.writer.root_mut().add_group(group);
    }

    fn set_attr_verbatim(
        &mut self,
        message: AttributeMessage,
        committed_datatype_target: Option<ObjectTarget>,
    ) {
        self.writer
            .root_mut()
            .set_attr_verbatim(message, committed_datatype_target);
    }

    fn set_attr_var_len_verbatim(
        &mut self,
        message: AttributeMessage,
        strings: Vec<String>,
        committed_datatype_target: Option<ObjectTarget>,
    ) -> Result<(), FormatError> {
        self.writer.root_mut().set_attr_var_len_verbatim(
            message,
            strings,
            committed_datatype_target,
        )
    }

    fn finish_to_writer<W: ByteWriter>(
        self,
        writer: &mut W,
    ) -> Result<(), EmissionError<W::Error>> {
        self.writer.finish_to_writer(writer)
    }
}

impl Default for FileBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FileBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.writer, f)
    }
}

#[cfg(test)]
mod tests;
