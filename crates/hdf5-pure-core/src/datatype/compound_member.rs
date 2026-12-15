use super::definition::Datatype;
use super::member_name::DatatypeMemberName;

/// A member of a compound datatype.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompoundMember {
    name: DatatypeMemberName,
    byte_offset: u64,
    datatype: Datatype,
}

impl CompoundMember {
    /// Creates a member at a byte offset from the start of the compound element.
    #[must_use]
    pub const fn new(name: DatatypeMemberName, byte_offset: u64, datatype: Datatype) -> Self {
        Self {
            name,
            byte_offset,
            datatype,
        }
    }

    /// Returns the member's name.
    #[must_use]
    pub const fn name(&self) -> &DatatypeMemberName {
        &self.name
    }

    /// Returns the member's byte offset from the start of the compound element.
    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    /// Returns the member's datatype.
    #[must_use]
    pub const fn datatype(&self) -> &Datatype {
        &self.datatype
    }
}
