//! Non-blocking OS advisory file locking and `HDF5_USE_FILE_LOCKING` resolution.

use std::fs::{File, TryLockError};
use std::path::Path;

use crate::error::FileError;

/// Locks `file`, which is open at `path`, with `mode` resolved against `HDF5_USE_FILE_LOCKING`.
///
/// # Errors
///
/// Returns [`FileError::WouldBlock`] if another handle holds a conflicting lock and the resolved
/// mode is [`LockMode::Enabled`] or [`LockMode::BestEffort`]. Returns [`FileError::Io`] if locking
/// fails with an I/O error and the resolved mode is [`LockMode::Enabled`].
pub(crate) fn lock_exclusive<'a>(
    file: &File,
    path: &'a Path,
    mode: LockMode,
) -> Result<(), FileError<'a>> {
    lock_with(File::try_lock, file, path, mode)
}

/// Locks `file` as [`lock_exclusive`] does, with a shared lock.
pub(crate) fn lock_shared<'a>(
    file: &File,
    path: &'a Path,
    mode: LockMode,
) -> Result<(), FileError<'a>> {
    lock_with(File::try_lock_shared, file, path, mode)
}

/// Calls `try_lock` under `mode` resolved against `HDF5_USE_FILE_LOCKING`.
fn lock_with<'a>(
    try_lock: impl FnOnce(&File) -> Result<(), TryLockError>,
    file: &File,
    path: &'a Path,
    mode: LockMode,
) -> Result<(), FileError<'a>> {
    try_lock_with(try_lock, file, mode.resolve_env()).map_err(|error| match error {
        TryLockError::Error(error) => FileError::Io(error),
        TryLockError::WouldBlock => FileError::WouldBlock(path),
    })
}

/// Attempts a non-blocking advisory lock on `file` through `try_lock` under `mode`.
///
/// Returns `Ok(())` without calling `try_lock` when `mode` is [`LockMode::Disabled`].
/// Returns `Ok(())` when `mode` is [`LockMode::BestEffort`] and `try_lock` returns
/// [`TryLockError::Error`].
///
/// # Errors
///
/// Returns [`TryLockError::WouldBlock`] if another handle holds a conflicting lock and `mode` is
/// [`LockMode::Enabled`] or [`LockMode::BestEffort`]. Returns [`TryLockError::Error`] if
/// `try_lock` returns it and `mode` is [`LockMode::Enabled`].
fn try_lock_with(
    try_lock: impl FnOnce(&File) -> Result<(), TryLockError>,
    file: &File,
    mode: LockMode,
) -> Result<(), TryLockError> {
    if mode == LockMode::Disabled {
        return Ok(());
    }
    try_lock(file).or_else(|error| mode.map_try_lock_error(error))
}

/// Mode for OS advisory file locking.
///
/// The default is [`LockMode::Enabled`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LockMode {
    /// Attempts to lock, returning `Ok(())` on [`TryLockError::Error`] and
    /// [`FileError::WouldBlock`] on contention.
    BestEffort,
    /// Skips locking and returns `Ok(())`.
    Disabled,
    /// Attempts to lock, returning [`FileError::WouldBlock`] on contention and [`FileError::Io`]
    /// on [`TryLockError::Error`].
    #[default]
    Enabled,
}

impl LockMode {
    /// Parses an `HDF5_USE_FILE_LOCKING` value into a [`LockMode`].
    ///
    /// Trims surrounding whitespace and matches ASCII case-insensitively:
    ///
    /// - `FALSE`, `0`, `NO`, or `OFF` for [`LockMode::Disabled`]
    /// - `BEST_EFFORT` for [`LockMode::BestEffort`]
    /// - `TRUE`, `1`, `YES`, or `ON` for [`LockMode::Enabled`]
    ///
    /// Returns `None` for any other value.
    fn parse_env(value: &str) -> Option<Self> {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("FALSE")
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("NO")
            || trimmed.eq_ignore_ascii_case("OFF")
        {
            Some(Self::Disabled)
        } else if trimmed.eq_ignore_ascii_case("BEST_EFFORT") {
            Some(Self::BestEffort)
        } else if trimmed.eq_ignore_ascii_case("TRUE")
            || trimmed == "1"
            || trimmed.eq_ignore_ascii_case("YES")
            || trimmed.eq_ignore_ascii_case("ON")
        {
            Some(Self::Enabled)
        } else {
            None
        }
    }

    /// Resolves `self` against the `HDF5_USE_FILE_LOCKING` environment variable.
    ///
    /// Returns the mode parsed by [`LockMode::parse_env`] when `HDF5_USE_FILE_LOCKING` is set to
    /// a recognized value. Returns `self` when the variable is unset, not valid UTF-8, or
    /// unrecognized.
    fn resolve_env(self) -> Self {
        self.resolve_env_value(std::env::var(ENV_USE_FILE_LOCKING).ok().as_deref())
    }

    fn resolve_env_value(self, value: Option<&str>) -> Self {
        value.and_then(Self::parse_env).unwrap_or(self)
    }

    fn map_try_lock_error(self, error: TryLockError) -> Result<(), TryLockError> {
        if self == Self::BestEffort && matches!(error, TryLockError::Error(_)) {
            return Ok(());
        }
        Err(error)
    }
}

const ENV_USE_FILE_LOCKING: &str = "HDF5_USE_FILE_LOCKING";

#[cfg(test)]
mod tests {
    use std::fs::{File, TryLockError};
    use std::io;

    use rstest::rstest;

    use super::LockMode;

    #[test]
    fn parse_env_recognizes_disable_values() {
        for v in ["FALSE", "false", "0", "No", "off", " false "] {
            assert_eq!(
                LockMode::parse_env(v),
                Some(LockMode::Disabled),
                "value {v:?}"
            );
        }
    }

    #[test]
    fn parse_env_recognizes_enable_and_best_effort() {
        for v in ["TRUE", "true", "1", "Yes", "on"] {
            assert_eq!(
                LockMode::parse_env(v),
                Some(LockMode::Enabled),
                "value {v:?}"
            );
        }
        assert_eq!(
            LockMode::parse_env("BEST_EFFORT"),
            Some(LockMode::BestEffort)
        );
        assert_eq!(
            LockMode::parse_env("best_effort"),
            Some(LockMode::BestEffort)
        );
    }

    #[test]
    fn parse_env_unrecognized_is_none() {
        assert_eq!(LockMode::parse_env(""), None);
        assert_eq!(LockMode::parse_env("maybe"), None);
        assert_eq!(LockMode::parse_env("2"), None);
    }

    #[test]
    fn default_lock_mode_is_enabled() {
        assert_eq!(LockMode::default(), LockMode::Enabled);
    }

    #[rstest]
    #[case::absent_keeps_enabled(LockMode::Enabled, None, LockMode::Enabled)]
    #[case::absent_keeps_disabled(LockMode::Disabled, None, LockMode::Disabled)]
    #[case::absent_keeps_best_effort(LockMode::BestEffort, None, LockMode::BestEffort)]
    #[case::unrecognized_keeps_requested(LockMode::BestEffort, Some("maybe"), LockMode::BestEffort)]
    #[case::disable_overrides_enabled(LockMode::Enabled, Some("FALSE"), LockMode::Disabled)]
    #[case::best_effort_overrides_disabled(
        LockMode::Disabled,
        Some("BEST_EFFORT"),
        LockMode::BestEffort
    )]
    #[case::enable_overrides_disabled(LockMode::Disabled, Some("TRUE"), LockMode::Enabled)]
    fn resolve_env_value_uses_recognized_env_or_keeps_requested(
        #[case] requested: LockMode,
        #[case] env_value: Option<&str>,
        #[case] expected: LockMode,
    ) {
        assert_eq!(requested.resolve_env_value(env_value), expected);
    }

    #[rstest]
    #[case::best_effort(LockMode::BestEffort)]
    #[case::enabled(LockMode::Enabled)]
    fn map_try_lock_error_returns_would_block(#[case] mode: LockMode) {
        let err = mode
            .map_try_lock_error(TryLockError::WouldBlock)
            .unwrap_err();
        assert!(matches!(err, TryLockError::WouldBlock), "{err:?}");
    }

    #[test]
    fn map_try_lock_error_ignores_io_error_for_best_effort_and_returns_it_for_enabled() {
        let unavailable = || {
            TryLockError::Error(io::Error::new(
                io::ErrorKind::Unsupported,
                "locks unavailable",
            ))
        };
        LockMode::BestEffort
            .map_try_lock_error(unavailable())
            .unwrap();

        let err = LockMode::Enabled
            .map_try_lock_error(unavailable())
            .unwrap_err();
        let TryLockError::Error(io_error) = err else {
            panic!("expected TryLockError::Error, got {err:?}");
        };
        assert_eq!(io_error.kind(), io::ErrorKind::Unsupported);
    }

    #[rstest]
    #[case::exclusive_while_exclusive(File::try_lock, File::try_lock)]
    #[case::exclusive_while_shared(File::try_lock_shared, File::try_lock)]
    #[case::shared_while_exclusive(File::try_lock, File::try_lock_shared)]
    fn try_lock_with_rejects_a_conflicting_lock_unless_disabled(
        #[case] held: fn(&File) -> Result<(), TryLockError>,
        #[case] requested: fn(&File) -> Result<(), TryLockError>,
        #[values(LockMode::BestEffort, LockMode::Enabled)] mode: LockMode,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock.h5");
        let first = File::create(&path).unwrap();
        let second = File::open(&path).unwrap();

        super::try_lock_with(held, &first, LockMode::Enabled).unwrap();
        let err = super::try_lock_with(requested, &second, mode).unwrap_err();
        assert!(matches!(err, TryLockError::WouldBlock), "{err:?}");
        super::try_lock_with(requested, &second, LockMode::Disabled).unwrap();

        drop(first);
        super::try_lock_with(requested, &second, mode).unwrap();
        drop(second);
    }

    #[rstest]
    #[case::best_effort(LockMode::BestEffort)]
    #[case::enabled(LockMode::Enabled)]
    fn two_handles_hold_a_shared_lock_at_the_same_time(#[case] mode: LockMode) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock.h5");
        let first = File::create(&path).unwrap();
        let second = File::open(&path).unwrap();

        super::try_lock_with(File::try_lock_shared, &first, mode).unwrap();
        super::try_lock_with(File::try_lock_shared, &second, mode).unwrap();
    }
}
