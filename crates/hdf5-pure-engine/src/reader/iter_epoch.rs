use super::FileInner;
use super::read_section::ReadSection;
use crate::error::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct IterEpoch {
    revision: u64,
    mode: EpochMode,
}

impl IterEpoch {
    pub(super) const fn for_attrs(section: &ReadSection<'_>) -> Self {
        Self {
            revision: section.revisions().committed,
            mode: EpochMode::Committed,
        }
    }

    pub(super) fn for_links(section: &ReadSection<'_>) -> Self {
        Self {
            revision: section.revisions().address,
            mode: EpochMode::Links {
                expect_staged_edits: section.has_staged_edits(),
            },
        }
    }

    pub(super) const fn revision(self) -> u64 {
        self.revision
    }

    pub(super) fn require_in_section(self, section: &ReadSection<'_>) -> Result<(), Error> {
        match self.mode {
            EpochMode::Committed => {
                if section.revisions().committed != self.revision {
                    return Err(Error::IteratorInvalidated);
                }
            }
            EpochMode::Links {
                expect_staged_edits,
            } => {
                if section.revisions().address != self.revision
                    || (expect_staged_edits && !section.has_staged_edits())
                {
                    return Err(Error::IteratorInvalidated);
                }
            }
        }
        Ok(())
    }

    pub(super) fn require_in_memory(self, file: &FileInner) -> Result<(), Error> {
        if file.is_read_closed() {
            return Err(Error::FileClosed);
        }
        match self.mode {
            EpochMode::Committed => {
                if file.committed_revision() != self.revision {
                    if file.is_read_closed() {
                        return Err(Error::FileClosed);
                    }
                    return Err(Error::IteratorInvalidated);
                }
            }
            EpochMode::Links {
                expect_staged_edits,
            } => {
                if file.address_revision() != self.revision {
                    if file.is_read_closed() {
                        return Err(Error::FileClosed);
                    }
                    return Err(Error::IteratorInvalidated);
                }
                if expect_staged_edits {
                    file.with_read_section(|section| self.require_in_section(section))?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EpochMode {
    Committed,
    Links { expect_staged_edits: bool },
}
