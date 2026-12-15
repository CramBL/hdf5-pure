//! Queries of an open Windows file that `std` does not expose.

use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;

use windows_sys::Win32::Storage::FileSystem::{self as file_system, FILE_TYPE, FILE_TYPE_UNKNOWN};

/// Returns the type `GetFileType` reports for `file`, which is `FILE_TYPE_DISK` for a regular file.
///
/// # Errors
///
/// Returns an [`io::Error`] if the query fails.
pub(crate) fn file_type(file: &File) -> io::Result<FILE_TYPE> {
    // SAFETY: `file` is borrowed for the call, so its handle stays open.
    let file_type = unsafe { file_system::GetFileType(file.as_raw_handle()) };
    if file_type == FILE_TYPE_UNKNOWN {
        // `GetFileType` also returns this value for a valid handle, with the last error at 0.
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(0) {
            return Err(error);
        }
    }
    Ok(file_type)
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_CHAR, FILE_TYPE_DISK};

    #[test]
    fn file_type_separates_a_file_from_the_null_device() {
        let dir = tempfile::tempdir().unwrap();
        let file = File::create(dir.path().join("regular.bin")).unwrap();
        assert_eq!(super::file_type(&file).unwrap(), FILE_TYPE_DISK);

        let null = File::options().write(true).open("NUL").unwrap();
        assert_eq!(super::file_type(&null).unwrap(), FILE_TYPE_CHAR);
    }
}
