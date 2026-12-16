use std::fs::File;
use std::io;

#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::FILE_TYPE_DISK;

#[cfg(windows)]
use crate::windows_file;

/// Returns `true` if `file` is a regular file, and `false` for a device or a pipe.
///
/// # Errors
///
/// Returns an [`io::Error`] if querying `file` fails.
pub(crate) fn is_regular_file(file: &File) -> io::Result<bool> {
    // `File::metadata` fails on a Windows device such as `NUL`.
    #[cfg(windows)]
    {
        Ok(windows_file::file_type(file)? == FILE_TYPE_DISK)
    }
    #[cfg(not(windows))]
    {
        Ok(file.metadata()?.is_file())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{File, OpenOptions};

    #[test]
    fn is_regular_file_rejects_the_null_device() {
        let dir = tempfile::tempdir().unwrap();
        let regular = File::create(dir.path().join("regular.bin")).unwrap();
        assert!(super::is_regular_file(&regular).unwrap());

        let null = OpenOptions::new()
            .write(true)
            .open(if cfg!(windows) { "NUL" } else { "/dev/null" })
            .unwrap();
        assert!(!super::is_regular_file(&null).unwrap());
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn is_regular_file_rejects_a_pipe() {
        let (_reader, writer) = std::io::pipe().unwrap();
        #[cfg(unix)]
        let pipe = File::from(std::os::fd::OwnedFd::from(writer));
        #[cfg(windows)]
        let pipe = File::from(std::os::windows::io::OwnedHandle::from(writer));
        assert!(!super::is_regular_file(&pipe).unwrap());
    }
}
