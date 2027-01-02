use alloc::boxed::Box;
use alloc::string::String;
use core::fmt;
use core::str::{self, Utf8Error};

use crate::CharacterSet;
use crate::FormatError;
use crate::display::{self, EscapedName, QuotedBytes};
use crate::fallible_alloc;

/// A decoded link in an HDF5 group.
///
/// Stores the link name, target, optional creation-order index, and name character set.
/// "The Link Message" of the [format specification, version 4.0][spec] defines these fields.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Link {
    name: LinkName,
    target: LinkTarget,
    creation_order: Option<u64>,
    charset: CharacterSet,
}

impl Link {
    /// Returns the link's name.
    #[must_use]
    pub const fn name(&self) -> &LinkName {
        &self.name
    }

    /// Consumes the link and returns its name.
    #[must_use]
    pub fn into_name(self) -> LinkName {
        self.name
    }

    /// Returns the link's target.
    #[must_use]
    pub const fn target(&self) -> &LinkTarget {
        &self.target
    }

    /// Consumes the link and returns its target.
    #[must_use]
    pub fn into_target(self) -> LinkTarget {
        self.target
    }

    /// Returns the link's creation-order index, if recorded.
    #[must_use]
    pub const fn creation_order(&self) -> Option<u64> {
        self.creation_order
    }

    /// Returns the character set for the link's name.
    #[must_use]
    pub const fn charset(&self) -> CharacterSet {
        self.charset
    }
}

/// The target of an HDF5 link.
///
/// The link classes are defined in "The Link Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinkTarget {
    /// A hard link to an object in the same file.
    Hard,
    /// A soft link storing an internal path.
    Soft(SoftLink),
    /// An external link naming another HDF5 file and an object path within it.
    External(ExternalLink),
    /// A user-defined link storing a kind code and opaque payload.
    UserDefined(UserDefinedLink),
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<LinkTarget>() == 24);

/// A single HDF5 link-name component.
///
/// A link name is nonempty, is not `"."`, and does not contain a NUL byte or `'/'`.
/// Names are compared and hashed by their raw bytes, which may include non-UTF-8 bytes
/// decoded from a file. Use [`as_str`](Self::as_str) to borrow the name as UTF-8.
///
/// [`Display`](fmt::Display) escapes control characters and non-UTF-8 bytes and truncates
/// long names. [`Debug`](fmt::Debug) quotes the complete name.
#[derive(Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LinkName(Box<[u8]>);

impl LinkName {
    /// Validates and stores a UTF-8 link-name component.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkName`] if `name` is empty, equals `"."`, or contains a
    /// NUL byte or `'/'`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FormatError, LinkName};
    ///
    /// let name = LinkName::new("dataset")?;
    /// assert_eq!(name.as_str(), Ok("dataset"));
    /// assert!(matches!(LinkName::new("a/b"), Err(FormatError::InvalidLinkName(_))));
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn new(name: &str) -> Result<Self, FormatError> {
        if !is_valid_link_name(name.as_bytes()) {
            return Err(FormatError::InvalidLinkName(String::from(name)));
        }
        Ok(Self(name.as_bytes().into()))
    }

    /// Returns the stored name bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Borrows the link name as UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`Utf8Error`] from [`str::from_utf8`] if the stored bytes are not valid UTF-8.
    pub fn as_str(&self) -> Result<&str, Utf8Error> {
        str::from_utf8(self.as_bytes())
    }
}

impl AsRef<[u8]> for LinkName {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Display for LinkName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_escaped_bytes(f, self.as_bytes())
    }
}

impl fmt::Debug for LinkName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_debug_bytes(f, self.as_bytes())
    }
}

/// The target path of an HDF5 soft link.
///
/// The stored path is nonempty and contains no NUL bytes. Its two-byte length fits in
/// [`u16::MAX`] bytes, as defined in "The Link Message" of the [format specification,
/// version 4.0][spec]. Decoded soft links preserve any non-UTF-8 bytes.
///
/// [`Display`](fmt::Display) escapes control characters and non-UTF-8 bytes and truncates
/// long paths. [`Debug`](fmt::Debug) formats the complete escaped target inside `SoftLink(...)`.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Eq, PartialEq)]
pub struct SoftLink(Box<[u8]>);

impl SoftLink {
    /// Validates and stores a soft-link target path.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkTarget`] if `target` is empty or contains a NUL byte, or
    /// [`FormatError::LengthTooLarge`] if `target` exceeds [`u16::MAX`] bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::SoftLink;
    ///
    /// let link = SoftLink::new("/group/dataset")?;
    /// assert_eq!(link.as_str(), Ok("/group/dataset"));
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn new(target: &str) -> Result<Self, FormatError> {
        soft_link_from_bytes(target.as_bytes())
    }

    /// Returns the stored target path bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Borrows the target path as UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`Utf8Error`] from [`str::from_utf8`] if the stored bytes are not valid UTF-8.
    pub fn as_str(&self) -> Result<&str, Utf8Error> {
        str::from_utf8(self.as_bytes())
    }
}

impl fmt::Display for SoftLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_escaped_bytes(f, self.as_bytes())
    }
}

impl fmt::Debug for SoftLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SoftLink")
            .field(&DebugBytes(self.as_bytes()))
            .finish()
    }
}

/// The target of an HDF5 external link, pairing a file name with an object path.
///
/// Both parts are nonempty and contain no NUL bytes. Together with the one-byte
/// version-and-flags prefix and two NUL terminators defined in "The Link Message" of the
/// [format specification, version 4.0][spec], the encoded value fits in [`u16::MAX`] bytes.
/// Decoded external links preserve any non-UTF-8 bytes.
///
/// [`Display`](fmt::Display) formats the link as `<filename>:<object_path>` with control
/// characters and non-UTF-8 bytes escaped.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Eq, PartialEq)]
pub struct ExternalLink(Box<[u8]>);

impl ExternalLink {
    /// Validates and stores an external link target.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkTarget`] if `filename` or `object_path` is empty or
    /// contains a NUL byte, [`FormatError::LengthTooLarge`] if the encoded external link value
    /// exceeds [`u16::MAX`] bytes, [`FormatError::LinkMessageLengthOverflow`] if computing the
    /// encoded length overflows [`usize`], or [`FormatError::AllocationFailed`] if reserving memory
    /// fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::ExternalLink;
    ///
    /// let link = ExternalLink::new("other.h5", "/group/dataset")?;
    /// assert_eq!(link.filename(), Ok("other.h5"));
    /// assert_eq!(link.object_path(), Ok("/group/dataset"));
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn new(filename: &str, object_path: &str) -> Result<Self, FormatError> {
        external_link_from_bytes(filename.as_bytes(), object_path.as_bytes())
    }

    /// Returns the target file name bytes.
    #[must_use]
    pub fn filename_bytes(&self) -> &[u8] {
        self.split_parts().0
    }

    /// Borrows the target file name as UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`Utf8Error`] from [`str::from_utf8`] if the file name bytes are not valid UTF-8.
    pub fn filename(&self) -> Result<&str, Utf8Error> {
        str::from_utf8(self.filename_bytes())
    }

    /// Returns the target object path bytes within the external file.
    #[must_use]
    pub fn object_path_bytes(&self) -> &[u8] {
        self.split_parts().1
    }

    /// Borrows the target object path as UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`Utf8Error`] from [`str::from_utf8`] if the object path bytes are not valid UTF-8.
    pub fn object_path(&self) -> Result<&str, Utf8Error> {
        str::from_utf8(self.object_path_bytes())
    }

    fn split_parts(&self) -> (&[u8], &[u8]) {
        #[expect(
            clippy::indexing_slicing,
            reason = "constructors store a two-byte little-endian filename length followed by filename and object_path bytes"
        )]
        {
            let filename_len = usize::from(u16::from_le_bytes([self.0[0], self.0[1]]));
            let rest = &self.0[EXTERNAL_FILENAME_LEN_PREFIX..];
            (&rest[..filename_len], &rest[filename_len..])
        }
    }
}

impl fmt::Display for ExternalLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (filename, object_path) = self.split_parts();
        write_escaped_bytes(f, filename)?;
        f.write_str(":")?;
        write_escaped_bytes(f, object_path)
    }
}

impl fmt::Debug for ExternalLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (filename, object_path) = self.split_parts();
        f.debug_struct("ExternalLink")
            .field("filename", &DebugBytes(filename))
            .field("object_path", &DebugBytes(object_path))
            .finish()
    }
}

/// The kind code and opaque payload of a user-defined HDF5 link.
///
/// User-defined links store a [`UserLinkKind`] and up to [`u16::MAX`] arbitrary payload bytes,
/// as defined in "The Link Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Eq, PartialEq)]
pub struct UserDefinedLink(Box<[u8]>);

impl UserDefinedLink {
    /// Creates a user-defined link value from a kind code and opaque payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if `bytes` exceeds [`u16::MAX`] bytes, or
    /// [`FormatError::AllocationFailed`] if reserving memory fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{UserDefinedLink, UserLinkKind};
    ///
    /// let kind = UserLinkKind::new(65)?;
    /// let link = UserDefinedLink::new(kind, b"\x01\x02")?;
    /// assert_eq!(link.kind(), kind);
    /// assert_eq!(link.as_bytes(), b"\x01\x02");
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn new(kind: UserLinkKind, bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.len() > usize::from(u16::MAX) {
            return Err(FormatError::LengthTooLarge {
                length: bytes.len() as u64,
                length_size: VALUE_LENGTH_SIZE,
            });
        }
        let mut storage =
            fallible_alloc::vec_with_exact_capacity(USER_DEFINED_KIND_PREFIX + bytes.len())?;
        storage.push(kind.get());
        storage.extend_from_slice(bytes);
        debug_assert_eq!(storage.len(), storage.capacity());
        Ok(Self(storage.into_boxed_slice()))
    }

    /// Returns the user-defined link kind code.
    #[must_use]
    pub fn kind(&self) -> UserLinkKind {
        #[expect(
            clippy::indexing_slicing,
            reason = "UserDefinedLink::new stores the validated UserLinkKind byte at index 0"
        )]
        UserLinkKind(self.0[0])
    }

    /// Returns the opaque payload bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        #[expect(
            clippy::indexing_slicing,
            reason = "UserDefinedLink::new stores the validated UserLinkKind byte at index 0"
        )]
        &self.0[USER_DEFINED_KIND_PREFIX..]
    }
}

impl fmt::Debug for UserDefinedLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UserDefinedLink")
            .field("kind", &self.kind())
            .field("bytes", &self.as_bytes())
            .finish()
    }
}

/// A user-defined HDF5 link type code in `65..=255`.
///
/// Codes 0 through 64 identify built-in and reserved HDF5 link classes, while codes 65
/// through 255 are available for user-defined link classes in "The Link Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct UserLinkKind(u8);

impl UserLinkKind {
    /// Validates that `kind` is in the user-defined range `65..=255`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkType`] if `kind` is less than [`Self::MIN`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{FormatError, UserLinkKind};
    ///
    /// let kind = UserLinkKind::new(65)?;
    /// assert_eq!(kind.get(), 65);
    /// assert_eq!(UserLinkKind::new(64), Err(FormatError::InvalidLinkType(64)));
    /// # Ok::<(), FormatError>(())
    /// ```
    pub const fn new(kind: u8) -> Result<Self, FormatError> {
        if kind < Self::MIN {
            return Err(FormatError::InvalidLinkType(kind));
        }
        Ok(Self(kind))
    }

    /// Returns the stored link type code.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    /// The smallest valid user-defined link type code (`65`).
    pub const MIN: u8 = USER_LINK_MIN;
}

impl TryFrom<u8> for UserLinkKind {
    type Error = FormatError;

    /// Validates that `kind` is in the user-defined range `65..=255`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLinkType`] if `kind` is less than [`UserLinkKind::MIN`].
    fn try_from(kind: u8) -> Result<Self, FormatError> {
        Self::new(kind)
    }
}

impl From<UserLinkKind> for u8 {
    fn from(kind: UserLinkKind) -> Self {
        kind.get()
    }
}

impl fmt::Display for UserLinkKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The traversal order for links in a group.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum IterationOrder {
    /// Orders links by creation order.
    CreationOrder,
    /// Orders links by link name.
    Name,
    /// Uses the group's native storage order.
    #[default]
    Native,
}

#[must_use]
pub const fn link_from_parts(
    name: LinkName,
    target: LinkTarget,
    creation_order: Option<u64>,
    charset: CharacterSet,
) -> Link {
    Link {
        name,
        target,
        creation_order,
        charset,
    }
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private wire decoder helper behind #[doc(hidden)] __private"
)]
pub fn link_name_from_bytes(bytes: &[u8]) -> Result<LinkName, FormatError> {
    if !is_valid_link_name(bytes) {
        return Err(FormatError::InvalidLinkNameBytes(
            fallible_alloc::copy_slice(bytes)?,
        ));
    }
    Ok(LinkName(bytes.into()))
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private wire decoder helper behind #[doc(hidden)] __private"
)]
pub fn soft_link_from_bytes(bytes: &[u8]) -> Result<SoftLink, FormatError> {
    if !is_valid_symbolic_link_path(bytes) {
        return Err(FormatError::InvalidLinkTarget);
    }
    if bytes.len() > usize::from(u16::MAX) {
        return Err(FormatError::LengthTooLarge {
            length: bytes.len() as u64,
            length_size: VALUE_LENGTH_SIZE,
        });
    }
    Ok(SoftLink(bytes.into()))
}

#[expect(
    clippy::missing_errors_doc,
    reason = "workspace-private wire decoder helper behind #[doc(hidden)] __private"
)]
pub fn external_link_from_bytes(
    filename: &[u8],
    object_path: &[u8],
) -> Result<ExternalLink, FormatError> {
    if !is_valid_symbolic_link_path(filename) || !is_valid_symbolic_link_path(object_path) {
        return Err(FormatError::InvalidLinkTarget);
    }
    let encoded_len = filename
        .len()
        .checked_add(object_path.len())
        .and_then(|len| len.checked_add(EXTERNAL_FRAMING_LEN))
        .ok_or(FormatError::LinkMessageLengthOverflow)?;
    if encoded_len > usize::from(u16::MAX) {
        return Err(FormatError::LengthTooLarge {
            length: encoded_len as u64,
            length_size: VALUE_LENGTH_SIZE,
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "encoded_len fits in u16 and exceeds filename.len()"
    )]
    let filename_len = filename.len() as u16;
    let mut storage = fallible_alloc::vec_with_exact_capacity(
        EXTERNAL_FILENAME_LEN_PREFIX + filename.len() + object_path.len(),
    )?;
    storage.extend_from_slice(&filename_len.to_le_bytes());
    storage.extend_from_slice(filename);
    storage.extend_from_slice(object_path);
    debug_assert_eq!(storage.len(), storage.capacity());
    Ok(ExternalLink(storage.into_boxed_slice()))
}

#[must_use]
pub fn is_valid_link_name(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes != b"." && !bytes.contains(&0) && !bytes.contains(&b'/')
}

#[must_use]
pub fn is_valid_symbolic_link_path(bytes: &[u8]) -> bool {
    !bytes.is_empty() && !bytes.contains(&0)
}

struct DebugBytes<'a>(&'a [u8]);

impl fmt::Debug for DebugBytes<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_debug_bytes(f, self.0)
    }
}

fn write_escaped_bytes(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    if let Ok(text) = str::from_utf8(bytes) {
        return fmt::Display::fmt(&EscapedName(text), f);
    }
    display::write_escaped_name(
        f,
        bytes
            .iter()
            .flat_map(|&byte| core::ascii::escape_default(byte).map(char::from)),
    )
}

fn write_debug_bytes(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    match str::from_utf8(bytes) {
        Ok(text) => fmt::Debug::fmt(text, f),
        Err(_) => fmt::Display::fmt(&QuotedBytes(bytes), f),
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_link`, version 4.0:
// link types 65 through 255 are available for user-defined link classes.
const USER_LINK_MIN: u8 = 65;

// Section `subsubsec_fmt4_dataobject_hdr_msg_link`, version 4.0:
// soft, external, and user-defined link values are prefixed by a two-byte length field.
const VALUE_LENGTH_SIZE: u8 = 2;

// Section `subsubsec_fmt4_dataobject_hdr_msg_link`, version 4.0:
// external link values encode a one-byte version and flags prefix plus two NUL terminators.
const EXTERNAL_FRAMING_LEN: usize = 3;

const EXTERNAL_FILENAME_LEN_PREFIX: usize = 2;
const USER_DEFINED_KIND_PREFIX: usize = 1;
