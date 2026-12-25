//! Queries of an open Windows file that `std` does not expose.

use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle as _;

use windows_sys::Win32::Storage::FileSystem::{
    self as file_system, BY_HANDLE_FILE_INFORMATION, FILE_ID_INFO, FILE_TYPE, FILE_TYPE_UNKNOWN,
    FileIdInfo,
};

/// Returns the type `GetFileType` reports for `file`, which is `FILE_TYPE_DISK` for a regular file.
///
/// # Errors
///
/// Returns an [`io::Error`] if the query fails.
pub(crate) fn file_type(file: &File) -> io::Result<FILE_TYPE> {
    #[expect(unsafe_code, reason = "queries the Win32 file type through FFI")]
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

/// Returns the volume serial number and the 64-bit file index of `file`, from
/// `GetFileInformationByHandle`.
///
/// # Errors
///
/// Returns an [`io::Error`] if the query fails.
pub(crate) fn id_64(file: &File) -> io::Result<(u32, u64)> {
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    #[expect(unsafe_code, reason = "queries Win32 64-bit file identity through FFI")]
    // SAFETY: `file` keeps the handle open, and `information` is writable for the whole call.
    let succeeded = unsafe {
        file_system::GetFileInformationByHandle(file.as_raw_handle(), &raw mut information)
    };
    if succeeded == 0 {
        return Err(io::Error::last_os_error());
    }
    let index =
        (u64::from(information.nFileIndexHigh) << 32) | u64::from(information.nFileIndexLow);
    Ok((information.dwVolumeSerialNumber, index))
}

/// Returns the volume serial number and the 128-bit file ID of `file`, from
/// `GetFileInformationByHandleEx` with `FileIdInfo`.
///
/// # Errors
///
/// Returns an [`io::Error`] if the query fails, as it can on a file system without 128-bit file
/// IDs.
pub(crate) fn id_128(file: &File) -> io::Result<(u64, [u8; 16])> {
    let mut information = FILE_ID_INFO::default();
    let size = u32::try_from(size_of::<FILE_ID_INFO>()).map_err(io::Error::other)?;
    #[expect(
        unsafe_code,
        reason = "queries Win32 128-bit file identity through FFI"
    )]
    // SAFETY: `file` keeps the handle open, `FileIdInfo` fills a `FILE_ID_INFO`, and `size` is the
    // size of `information`, which is writable for the whole call.
    let succeeded = unsafe {
        file_system::GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut information).cast(),
            size,
        )
    };
    if succeeded == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((
        information.VolumeSerialNumber,
        information.FileId.Identifier,
    ))
}

#[cfg(test)]
mod tests {
    use core::fmt::Debug;
    use std::fs::{self, File};
    use std::io;

    use rstest::rstest;
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_CHAR, FILE_TYPE_DISK};

    use crate::windows_file;

    #[rstest]
    #[case::id_64(windows_file::id_64)]
    #[case::id_128(windows_file::id_128)]
    fn each_identifier_is_shared_by_a_hard_link_and_differs_for_another_file<
        T: Debug + PartialEq,
    >(
        #[case] id: fn(&File) -> io::Result<T>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first.bin");
        let linked = dir.path().join("linked.bin");
        let other = dir.path().join("other.bin");
        fs::write(&path, b"same").unwrap();
        fs::write(&other, b"same").unwrap();
        fs::hard_link(&path, &linked).unwrap();

        let file = File::open(&path).unwrap();
        let linked = File::open(&linked).unwrap();
        let other = File::open(&other).unwrap();
        assert_eq!(id(&file).unwrap(), id(&linked).unwrap());
        assert_ne!(id(&file).unwrap(), id(&other).unwrap());
    }

    #[test]
    fn file_type_separates_a_file_from_the_null_device() {
        let dir = tempfile::tempdir().unwrap();
        let file = File::create(dir.path().join("regular.bin")).unwrap();
        assert_eq!(super::file_type(&file).unwrap(), FILE_TYPE_DISK);

        let null = File::options().write(true).open("NUL").unwrap();
        assert_eq!(super::file_type(&null).unwrap(), FILE_TYPE_CHAR);
    }
}
