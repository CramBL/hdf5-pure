use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;

#[cfg(windows)]
use crate::windows_file;
#[cfg(windows)]
use crate::windows_file_id::WindowsFileId;

/// The identity of a file on its volume, which every path and handle to the file shares.
///
/// Another spelling of a path, a symbolic link, and a hard link reach the same identity. Unix
/// reports the `st_dev` and `st_ino` fields. On Windows it is the 128-bit file ID of
/// `FILE_ID_INFO` and the 64-bit file index of `BY_HANDLE_FILE_INFORMATION`, each with its volume
/// serial number. [`is_same_file`](Self::is_same_file) compares the 128-bit IDs if both identities
/// have one, and the 64-bit indexes otherwise.
#[derive(Clone, Copy, Debug)]
pub struct FileIdentity {
    #[cfg(not(windows))]
    volume: u64,
    #[cfg(not(windows))]
    index: u64,
    #[cfg(windows)]
    id: WindowsFileId,
}

impl FileIdentity {
    /// Returns the identity of an open file, or `None` where the platform or the file system
    /// cannot identify a file.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if querying `file` fails.
    pub fn of(file: &File) -> io::Result<Option<Self>> {
        #[cfg(unix)]
        {
            let metadata = file.metadata()?;
            Ok(Some(Self {
                volume: metadata.dev(),
                index: metadata.ino(),
            }))
        }
        #[cfg(windows)]
        {
            // A file system without 128-bit identifiers can fail this query.
            let bits_128 = windows_file::id_128(file).ok();
            Ok(WindowsFileId::new(windows_file::id_64(file)?, bits_128).map(|id| Self { id }))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = file;
            Ok(None)
        }
    }

    /// Returns `true` if both identities belong to one file.
    pub fn is_same_file(self, other: Self) -> bool {
        #[cfg(windows)]
        {
            self.id.is_same_file(other.id)
        }
        #[cfg(not(windows))]
        {
            (self.volume, self.index) == (other.volume, other.index)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File, OpenOptions};

    use super::FileIdentity;

    #[test]
    fn handles_to_one_file_share_an_identity_and_a_second_file_has_another() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first.bin");
        let linked = dir.path().join("linked.bin");
        let other = dir.path().join("other.bin");
        fs::write(&path, b"same").unwrap();
        fs::write(&other, b"same").unwrap();
        fs::hard_link(&path, &linked).unwrap();

        let read = File::open(&path).unwrap();
        let identity = FileIdentity::of(&read).unwrap().unwrap();
        let written = OpenOptions::new().write(true).open(&linked).unwrap();
        let linked = FileIdentity::of(&written).unwrap().unwrap();
        assert!(linked.is_same_file(identity));

        let other = File::open(&other).unwrap();
        let other = FileIdentity::of(&other).unwrap().unwrap();
        assert!(!other.is_same_file(identity));
    }
}
