//! Parsed object headers bound to their owning [`FileInner`], physical address, and revision.

use core::mem;

use hdf5_pure_core::{FormatError, PhysicalAddress};
use hdf5_pure_format::__private::{HeaderMessage, ObjectHeader};

use super::File;
use super::FileInner;
use super::sync::Shared;

/// A parsed object header with its source, physical address, and content revision.
///
/// Reuse requires the same shared file state and address. The reader parses again after an
/// in-process content revision change. The caller is responsible for the consistency of external
/// source bytes.
pub(crate) struct ParsedHeader {
    file: Shared<FileInner>,
    address: PhysicalAddress,
    revision: u64,
    header: ObjectHeader,
}

impl ParsedHeader {
    /// Binds `header` to `file`, `address`, and `revision` for later [`reuse`](Self::reuse).
    pub(super) fn new(
        file: Shared<FileInner>,
        address: PhysicalAddress,
        revision: u64,
        header: ObjectHeader,
    ) -> Self {
        Self {
            file,
            address,
            revision,
            header,
        }
    }

    /// Returns the allocated capacities of the message vector and message bodies, in bytes.
    pub(crate) fn allocation_bytes(&self) -> usize {
        self.header.messages.capacity() * mem::size_of::<HeaderMessage>()
            + self
                .header
                .messages
                .iter()
                .map(|message| message.data.capacity())
                .sum::<usize>()
    }

    /// Returns the header if its recorded content revision is current.
    ///
    /// Returns [`None`] after an in-process content revision change.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the shared file state or physical address differs.
    pub(super) fn reuse(
        self,
        file: &File,
        address: PhysicalAddress,
    ) -> Result<Option<ObjectHeader>, FormatError> {
        let Self {
            file: owner,
            address: stored,
            revision,
            header,
        } = self;
        if !Shared::ptr_eq(&owner, &file.inner) || stored != address {
            return Err(FormatError::Internal(
                "a parsed object header belongs to another source or address".into(),
            ));
        }
        Ok((revision == file.inner.content_revision()).then_some(header))
    }
}
