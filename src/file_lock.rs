//! OS file locking and superblock status flags for filesystem opens.

#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::OpenIntent;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::OpenTarget;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::acquire_exclusive;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::check_status_flags;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::__private::clear_status_flags_at;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::FileLocking;
#[cfg(feature = "std")]
pub(crate) use hdf5_pure_engine::WriteMarkPolicy;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use std::path::Path;

    use hdf5_pure_core::SuperblockStatusFlags;
    use hdf5_pure_core::SuperblockVersion;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::write;
    use test_util_hdf5::assertion::StatusOpen;

    use crate::error::Error;
    use crate::superblock::LocatedSuperblock;

    fn write_file_with(path: &Path, version: SuperblockVersion, flags: SuperblockStatusFlags) {
        let mut bytes = crate::writer::FileBuilder::new().finish().unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = crate::superblock::read(bytes.as_slice()).unwrap();
        let off = usize::try_from(address.get()).unwrap();
        assert_eq!(
            sb.version(),
            SuperblockVersion::Three,
            "this writer emits a v3 superblock"
        );
        sb.set_version(version).unwrap();
        sb.set_consistency_flags(flags).unwrap();
        let patched = write::Superblock::new(&sb).unwrap().to_bytes().unwrap();
        bytes[off..off + patched.len()].copy_from_slice(&patched);
        std::fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn a_flagged_v2_file_still_opens() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.h5");
        write_file_with(
            &path,
            SuperblockVersion::Two,
            SuperblockStatusFlags::swmr_write_marked(),
        );

        let file = crate::File::open(&path).expect("a v2 file's status flags are not checked");
        assert_eq!(
            file.superblock().consistency_flags(),
            SuperblockStatusFlags::swmr_write_marked()
        );
    }

    #[test]
    fn the_swmr_writer_rejects_a_superblock_the_gate_skips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.h5");
        write_file_with(&path, SuperblockVersion::Two, SuperblockStatusFlags::new());

        let err = crate::File::open_swmr_writer(&path)
            .expect_err("SWMR writing requires a v3 superblock");
        assert!(
            matches!(
                err,
                Error::SwmrAppendUnsupported(
                    "SWMR writing requires a latest-format file (v3 superblock) with no userblock and no persisted free-space"
                )
            ),
            "{err:?}"
        );
        let bytes = std::fs::read(&path).unwrap();
        let off = usize::try_from(
            crate::superblock::read(bytes.as_slice())
                .unwrap()
                .address
                .get(),
        )
        .unwrap();
        assert_eq!(
            bytes[off + 11],
            0,
            "a refused writer must not have flagged the file on its way out"
        );
    }

    #[test]
    fn a_swmr_reader_rejects_write_access_without_the_swmr_bit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half.h5");
        write_file_with(
            &path,
            SuperblockVersion::Three,
            SuperblockStatusFlags::write_marked(),
        );

        let err = crate::File::open_swmr(&path)
            .expect_err("a SWMR reader needs a SWMR writer, not a plain one");
        assert_status_error(
            err,
            SuperblockStatusFlags::write_marked(),
            StatusOpen::SwmrRead(&path),
        );
        assert_status_error(
            crate::File::open(&path).unwrap_err(),
            SuperblockStatusFlags::write_marked(),
            StatusOpen::Read(&path),
        );

        write_file_with(
            &path,
            SuperblockVersion::Three,
            SuperblockStatusFlags::swmr_write_marked(),
        );
        let file = crate::File::open_swmr(&path).unwrap();
        assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    }

    fn assert_status_error(error: Error, flags: SuperblockStatusFlags, open: StatusOpen<'_>) {
        let printed = error.to_string();
        let Error::FileMarkedInUse(actual) = error else {
            panic!("expected FileMarkedInUse, got {error:?}");
        };
        let expected = open.message(flags);
        assert_eq!(actual, expected);
        assert_eq!(printed, format!("file is marked in use: {expected}"));
    }
}
