//! Creation-order tracking and indexing policies for group links and object attributes.

use alloc::format;

use hdf5_pure_core::FormatError;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_format::__private::LinkCreationPolicy;
use hdf5_pure_format::__private::LinkInfoMessage;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::Narrow as _;

/// The creation-order tracking and indexing policy for links in a group or attributes on an
/// object.
///
/// For links, the writer stores this policy in the flags of the group's version 0 Link Info
/// message, defined in "The Link Info Message" of the [format specification, version 4.0][link-info].
/// [`Group::link_creation_order`][read-links] reads it from an open group, and
/// [`File::create_properties`](crate::File::create_properties) includes the root group's policy in
/// the returned [`FileCreateProperties`](crate::FileCreateProperties). When tracking is enabled,
/// the writer assigns each link a zero-based creation-order value in the order links are attached
/// to the group and stores that value in its version 1 Link message, defined in "The Link
/// Message" of the [format specification, version 4.0][link].
///
/// Configure the root group's link policy with
/// [`FileBuilder::with_root_group_link_creation_order`](crate::FileBuilder::with_root_group_link_creation_order)
/// or [`FileCreateProperties::with_root_group_link_creation_order`][root], and each nested group
/// with [`GroupBuilder::with_link_creation_order`][nested] when creating a file or
/// [`StagedGroup::with_link_creation_order`][staged] when editing in place.
///
/// For attributes, a version 2 object header stores this policy in its prefix flags, defined in
/// "Version 2 Data Object Header Prefix" of the [format specification, version 4.0][v2-header],
/// and in any version 0 Attribute Info message, defined in "The Attribute Info Message" of the
/// [format specification, version 4.0][attr-info].
/// [`Group::attribute_creation_order`][read-group-attrs] and
/// [`Dataset::attribute_creation_order`][read-dataset-attrs] read an object's attribute
/// creation-order policy.
///
/// libhdf5 configures these policies with `H5Pset_link_creation_order` and
/// `H5Pset_attr_creation_order`, and reads them with `H5Pget_link_creation_order` and
/// `H5Pget_attr_creation_order`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_engine::{CreationOrder, File, FileBuilder, FileCreateProperties};
///
/// let properties = FileCreateProperties::new()
///     .with_root_group_link_creation_order(CreationOrder::Indexed);
/// let mut builder = FileBuilder::new();
/// builder.with_create_properties(properties);
/// builder.create_dataset("second").with_data(&[2]);
/// builder.create_group_with("nested", |group| {
///     group.with_link_creation_order(CreationOrder::Tracked);
///     group.create_dataset("first").with_data(&[1]);
/// });
/// let file = File::from_bytes(builder.finish()?)?;
/// assert_eq!(file.root().link_creation_order()?, CreationOrder::Indexed);
/// assert_eq!(file.group("nested")?.link_creation_order()?, CreationOrder::Tracked);
/// # Ok::<(), hdf5_pure_engine::Error>(())
/// ```
///
/// [link-info]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
/// [link]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
/// [v2-header]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
/// [attr-info]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
/// [root]: crate::FileCreateProperties::with_root_group_link_creation_order
/// [nested]: crate::GroupBuilder::with_link_creation_order
/// [staged]: crate::StagedGroup::with_link_creation_order
/// [read-links]: crate::Group::link_creation_order
/// [read-group-attrs]: crate::Group::attribute_creation_order
/// [read-dataset-attrs]: crate::Dataset::attribute_creation_order
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum CreationOrder {
    /// Tracks creation order and enables creation-order indexing.
    ///
    /// For links, the writer stores a creation-order value in each Link message, stores the next
    /// creation-order value in the Link Info message, and writes a version 2 B-tree
    /// creation-order index when the group uses dense link storage. For attributes, a version 2
    /// object header stores a creation-order value in each compact Attribute message record, and
    /// dense attribute storage stores it in each version 2 B-tree record alongside a version 2
    /// B-tree creation-order index. libhdf5 configures this policy with
    /// `H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED`.
    Indexed,
    /// Tracks creation order without a creation-order index.
    ///
    /// For links, the writer stores a creation-order value in each Link message and stores the next
    /// creation-order value in the Link Info message without writing a creation-order index. For
    /// attributes, a version 2 object header stores a creation-order value in each compact
    /// Attribute message record, and dense attribute storage stores it in each attribute name
    /// B-tree record without a creation-order index. libhdf5 configures this policy with
    /// `H5P_CRT_ORDER_TRACKED`.
    Tracked,
    /// Omits creation-order tracking and indexing.
    ///
    /// This is the default policy. libhdf5 uses it when the caller passes zero flags to
    /// `H5Pset_link_creation_order` or `H5Pset_attr_creation_order`.
    #[default]
    Untracked,
}

impl CreationOrder {
    /// Parses the creation-order policy from a decoded [`LinkInfoMessage`].
    pub(crate) fn from_link_info(info: &LinkInfoMessage) -> Result<Self, FormatError> {
        match LinkCreationPolicy::from_info(info) {
            Ok(LinkCreationPolicy::Untracked) => Ok(Self::Untracked),
            Ok(LinkCreationPolicy::Tracked { .. }) => Ok(Self::Tracked),
            Ok(LinkCreationPolicy::Indexed { .. }) => Ok(Self::Indexed),
            Err(LinkStorageError::IndexingWithoutTracking) => {
                Err(FormatError::LinkCreationOrderIndexedWithoutTracking)
            }
            Err(LinkStorageError::CreationOrderCounterRange { next, maximum }) => {
                Err(FormatError::InvalidLinkCreationOrderCounter { next, maximum })
            }
            Err(LinkStorageError::Format(error)) => Err(error),
            Err(
                error @ (LinkStorageError::CreationOrderCounter { .. }
                | LinkStorageError::CreationOrderExhausted
                | LinkStorageError::CreationOrderPresence
                | LinkStorageError::DuplicateCreationOrder(_)
                | LinkStorageError::DuplicateName(_)
                | LinkStorageError::ExternalValue
                | LinkStorageError::ExternalVersionFlags(_)
                | LinkStorageError::Flags(_)
                | LinkStorageError::InvalidName(_)
                | LinkStorageError::InvalidTarget
                | LinkStorageError::LengthOverflow
                | LinkStorageError::NotHardLink
                | LinkStorageError::StorageAddresses
                | LinkStorageError::TargetLength(_)
                | LinkStorageError::TrailingBytes
                | LinkStorageError::UndefinedAddress),
            ) => Err(FormatError::Internal(format!(
                "unexpected LinkCreationPolicy::from_info error: {error}"
            ))),
        }
    }

    /// Returns `dense_info` if present, or a compact [`LinkInfoMessage`] for this policy.
    pub(crate) fn group_link_info(
        self,
        offset_width: OffsetWidth,
        link_count: usize,
        dense_info: Option<&LinkInfoMessage>,
    ) -> LinkInfoMessage {
        dense_info
            .copied()
            .unwrap_or_else(|| self.compact_link_info(offset_width, link_count))
    }

    /// Constructs a compact [`LinkInfoMessage`] with this policy's tracking counter and indexing
    /// flag.
    pub(crate) fn compact_link_info(
        self,
        offset_width: OffsetWidth,
        link_count: usize,
    ) -> LinkInfoMessage {
        match self {
            Self::Untracked => LinkInfoMessage::compact(offset_width, None, false),
            Self::Tracked => {
                LinkInfoMessage::compact(offset_width, Some(link_count.to_u64()), false)
            }
            Self::Indexed => {
                LinkInfoMessage::compact(offset_width, Some(link_count.to_u64()), true)
            }
        }
    }
}
