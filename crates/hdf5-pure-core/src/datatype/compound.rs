use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use core::ffi::CStr;
use core::num::{NonZeroU32, NonZeroU64};

use super::compound_builder::{CompoundTypeBuilder, ExplicitCompoundTypeBuilder};
use super::compound_member::CompoundMember;
use super::definition::Datatype;
use super::member_name::DatatypeMemberName;
use crate::{FormatError, OffsetWidth};

/// A compound datatype with a positive element size and checked, non-overlapping members.
///
/// Member names are unique, every member fits within the compound element size, and no two
/// members overlap in byte range.
///
/// Class 6 of the datatype message is defined in "The Datatype Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_dtmessage
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompoundType {
    size: NonZeroU32,
    members: Vec<CompoundMember>,
}

impl CompoundType {
    /// Starts a builder for a tightly packed compound datatype.
    ///
    /// Equivalent to [`CompoundTypeBuilder::new`].
    #[must_use]
    pub const fn builder() -> CompoundTypeBuilder {
        CompoundTypeBuilder::new()
    }

    /// Starts a builder for a compound datatype with an explicit element size and field offsets.
    ///
    /// Equivalent to [`CompoundTypeBuilder::with_size`].
    #[must_use]
    pub const fn with_size(size: NonZeroU32) -> ExplicitCompoundTypeBuilder {
        CompoundTypeBuilder::with_size(size)
    }

    /// Constructs a compound datatype with the supplied element size and members.
    ///
    /// Member bounds and overlaps are checked using the minimum two-byte offset width for any
    /// variable-length member descriptors. Accepts an empty member list.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForRepresentation`] if `members` has more than
    /// [`u16::MAX`] entries, [`FormatError::DuplicateCompoundField`] if two members share a name,
    /// [`FormatError::CompoundFieldOutOfBounds`] if a member extends past `size`,
    /// [`FormatError::CompoundFieldOverlap`] if two members overlap, or
    /// [`FormatError::LengthTooLarge`] if a member's stored size exceeds [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use hdf5_pure_core::{
    ///     CompoundMember, CompoundType, Datatype, DatatypeMemberName, FixedPointType,
    ///     FloatingPointType, FormatError,
    /// };
    ///
    /// let members = vec![
    ///     CompoundMember::new(DatatypeMemberName::new("id")?, 0, FixedPointType::i32().into()),
    ///     CompoundMember::new(
    ///         DatatypeMemberName::new("value")?,
    ///         8,
    ///         FloatingPointType::f64().into(),
    ///     ),
    /// ];
    /// let compound = CompoundType::new(NonZeroU32::new(16).unwrap(), members)?;
    /// assert_eq!(compound.size().get(), 16);
    /// assert_eq!(compound.members().len(), 2);
    /// assert_eq!(Datatype::from(compound).fixed_size().unwrap().get(), 16);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn new(size: NonZeroU32, members: Vec<CompoundMember>) -> Result<Self, FormatError> {
        if u16::try_from(members.len()).is_err() {
            return Err(FormatError::ValueTooLargeForRepresentation {
                value: members.len() as u64,
                target: "u16",
            });
        }
        check_unique_member_names(&members)?;
        let mut extents = CompoundExtentTracker::new(size);
        for (index, member) in members.iter().enumerate() {
            let field_size = member.datatype().stored_size(OffsetWidth::Two)?;
            extents.insert(member.byte_offset(), field_size, index, |member_index| {
                members
                    .get(member_index)
                    .map(|item| item.name().clone())
                    .ok_or_else(|| {
                        FormatError::Internal("compound overlap refers to a missing member".into())
                    })
            })?;
        }
        Ok(Self { size, members })
    }

    /// Returns the total size of one compound element in bytes.
    #[must_use]
    pub const fn size(&self) -> NonZeroU32 {
        self.size
    }

    /// Returns the compound members in the order stored.
    #[must_use]
    pub fn members(&self) -> &[CompoundMember] {
        &self.members
    }

    pub(super) fn from_checked_parts(
        size: NonZeroU32,
        members: Vec<CompoundMember>,
    ) -> Result<Self, FormatError> {
        if u16::try_from(members.len()).is_err() {
            return Err(FormatError::ValueTooLargeForRepresentation {
                value: members.len() as u64,
                target: "u16",
            });
        }
        Ok(Self { size, members })
    }
}

#[derive(Debug)]
pub struct CheckedCompoundBuilder {
    size: NonZeroU32,
    expected_count: usize,
    members: Vec<CompoundMember>,
    extents: CompoundExtentTracker,
}

impl CheckedCompoundBuilder {
    #[must_use]
    pub fn new(size: NonZeroU32, expected_count: u16) -> Self {
        Self {
            size,
            expected_count: usize::from(expected_count),
            members: Vec::new(),
            extents: CompoundExtentTracker::new(size),
        }
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private wire parser helper behind #[doc(hidden)] __private"
    )]
    pub fn push_checked(
        &mut self,
        name: &CStr,
        offset: u64,
        stored_size: NonZeroU32,
        make_datatype: impl FnOnce() -> Result<Datatype, FormatError>,
    ) -> Result<(), FormatError> {
        let index = self.members.len();
        if index >= usize::from(u16::MAX) {
            return Err(FormatError::ValueTooLargeForRepresentation {
                value: (index + 1) as u64,
                target: "u16",
            });
        }
        let members = &self.members;
        self.extents
            .insert(offset, stored_size, index, |member_index| {
                if member_index == index {
                    Ok(DatatypeMemberName::from(name))
                } else {
                    members
                        .get(member_index)
                        .map(|member| member.name().clone())
                        .ok_or_else(|| {
                            FormatError::Internal(
                                "compound overlap refers to a missing member".into(),
                            )
                        })
                }
            })?;
        let datatype = make_datatype()?;
        let member = CompoundMember::new(DatatypeMemberName::from(name), offset, datatype);
        push_member_bounded(&mut self.members, self.expected_count, member)
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private wire parser helper behind #[doc(hidden)] __private"
    )]
    pub fn finish(self) -> Result<CompoundType, FormatError> {
        let Self {
            size,
            expected_count: _,
            members,
            extents,
        } = self;
        drop(extents);
        check_unique_member_names(&members)?;
        Ok(CompoundType { size, members })
    }
}

#[derive(Debug)]
struct CompoundExtentTracker {
    size: NonZeroU32,
    extents: BTreeMap<u64, MemberExtent>,
}

impl CompoundExtentTracker {
    fn new(size: NonZeroU32) -> Self {
        Self {
            size,
            extents: BTreeMap::new(),
        }
    }

    fn insert(
        &mut self,
        offset: u64,
        field_size: NonZeroU32,
        index: usize,
        member_name: impl Fn(usize) -> Result<DatatypeMemberName, FormatError>,
    ) -> Result<(), FormatError> {
        // `H5O__dtype_decode_helper` in `H5Odtype.c`, HDF5 2.2.0, checks member bounds and
        // rejects overlapping compound members.
        let Some(end) = offset
            .checked_add(NonZeroU64::from(field_size).get())
            .filter(|&end| end <= u64::from(self.size.get()))
        else {
            return Err(FormatError::CompoundFieldOutOfBounds {
                name: member_name(index)?,
                offset,
                field_size: field_size.get(),
                compound_size: self.size.get(),
            });
        };
        let conflict = if let Some((_, previous)) = self.extents.range(..=offset).next_back()
            && previous.end > offset
        {
            Some((previous.index, index))
        } else if let Some((&next_start, next)) = self.extents.range(offset..).next()
            && next_start < end
        {
            Some((index, next.index))
        } else {
            None
        };
        if let Some((first, second)) = conflict {
            return Err(FormatError::CompoundFieldOverlap {
                first: member_name(first)?,
                second: member_name(second)?,
            });
        }
        self.extents.insert(offset, MemberExtent { end, index });
        Ok(())
    }
}

#[derive(Debug)]
struct MemberExtent {
    end: u64,
    index: usize,
}

pub(super) fn check_unique_member_names(members: &[CompoundMember]) -> Result<(), FormatError> {
    let mut names = BTreeSet::new();
    for member in members {
        if !names.insert(member.name().as_bytes()) {
            return Err(FormatError::DuplicateCompoundField(member.name().clone()));
        }
    }
    Ok(())
}

fn push_member_bounded(
    members: &mut Vec<CompoundMember>,
    expected_count: usize,
    member: CompoundMember,
) -> Result<(), FormatError> {
    let index = members.len();
    if members.capacity() == index {
        let remaining = expected_count.saturating_sub(index).max(1);
        let additional = index.max(4).min(remaining);
        members
            .try_reserve_exact(additional)
            .map_err(|source| FormatError::AllocationFailed {
                values: index + additional,
                source,
            })?;
    }
    members.push(member);
    Ok(())
}
