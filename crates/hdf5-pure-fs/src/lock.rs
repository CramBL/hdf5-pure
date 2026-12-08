//! Non-blocking OS advisory file locking and `HDF5_USE_FILE_LOCKING` resolution.

use core::error::Error as CoreError;
use core::fmt;
use std::fs::{File, TryLockError};
use std::io;

/// Attempts a non-blocking exclusive advisory lock on `file` under `mode`.
///
/// Returns `Ok(())` without calling [`File::try_lock`] when `mode` is [`LockMode::Disabled`].
/// Returns `Ok(())` when `mode` is [`LockMode::BestEffort`] and [`File::try_lock`] returns
/// [`TryLockError::Error`].
///
/// # Errors
///
/// Returns [`LockError::WouldBlock`] if another handle holds a conflicting lock and `mode` is
/// [`LockMode::Enabled`] or [`LockMode::BestEffort`]. Returns [`LockError::Io`] if
/// [`File::try_lock`] returns [`TryLockError::Error`] and `mode` is [`LockMode::Enabled`].
pub fn try_lock_exclusive(file: &File, mode: LockMode) -> Result<(), LockError> {
    if mode == LockMode::Disabled {
        return Ok(());
    }
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(error) => mode.map_try_lock_error(error),
    }
}

/// Mode for OS advisory file locking in [`try_lock_exclusive`].
///
/// The default is [`LockMode::Enabled`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LockMode {
    /// Attempts to lock, returning `Ok(())` on [`TryLockError::Error`] and
    /// [`LockError::WouldBlock`] on contention.
    BestEffort,
    /// Skips locking and returns `Ok(())`.
    Disabled,
    /// Attempts to lock, returning [`LockError::WouldBlock`] on contention and [`LockError::Io`]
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
    pub fn parse_env(value: &str) -> Option<Self> {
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
    pub fn resolve_env(self) -> Self {
        self.resolve_env_value(std::env::var(ENV_USE_FILE_LOCKING).ok().as_deref())
    }

    fn resolve_env_value(self, value: Option<&str>) -> Self {
        value.and_then(Self::parse_env).unwrap_or(self)
    }

    fn map_try_lock_error(self, error: TryLockError) -> Result<(), LockError> {
        match error {
            TryLockError::WouldBlock => Err(LockError::WouldBlock),
            TryLockError::Error(io_error) => match self {
                Self::BestEffort => Ok(()),
                Self::Enabled | Self::Disabled => Err(LockError::Io(io_error)),
            },
        }
    }
}

const ENV_USE_FILE_LOCKING: &str = "HDF5_USE_FILE_LOCKING";

/// An error returned by [`try_lock_exclusive`].
#[derive(Debug)]
pub enum LockError {
    /// An OS I/O error from [`File::try_lock`].
    Io(io::Error),
    /// Another handle holds a conflicting lock on the file.
    WouldBlock,
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => fmt::Display::fmt(error, f),
            Self::WouldBlock => f.write_str("file is already locked by another handle"),
        }
    }
}

impl CoreError for LockError {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::WouldBlock => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::error::Error as CoreError;
    use std::fs::{OpenOptions, TryLockError};
    use std::io;

    use super::{LockError, LockMode};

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

    #[rstest::rstest]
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

    #[test]
    fn map_try_lock_error_rejects_would_block_for_enabled_and_best_effort() {
        for mode in [LockMode::Enabled, LockMode::BestEffort] {
            let err = mode
                .map_try_lock_error(TryLockError::WouldBlock)
                .unwrap_err();
            assert!(matches!(err, LockError::WouldBlock), "{err:?}");
        }
    }

    #[test]
    fn map_try_lock_error_ignores_io_error_for_best_effort_and_returns_io_for_enabled() {
        let unavailable = io::Error::new(io::ErrorKind::Unsupported, "locks unavailable");
        LockMode::BestEffort
            .map_try_lock_error(TryLockError::Error(unavailable))
            .unwrap();

        let err = LockMode::Enabled
            .map_try_lock_error(TryLockError::Error(io::Error::new(
                io::ErrorKind::Unsupported,
                "locks unavailable",
            )))
            .unwrap_err();
        let LockError::Io(io_error) = err else {
            panic!("expected LockError::Io, got {err:?}");
        };
        assert_eq!(io_error.kind(), io::ErrorKind::Unsupported);
    }

    #[test]
    fn lock_error_display_and_source_match_variant() {
        let blocked = LockError::WouldBlock;
        assert_eq!(
            blocked.to_string(),
            "file is already locked by another handle"
        );
        assert!(blocked.source().is_none());

        let io_error = LockError::Io(io::Error::new(io::ErrorKind::PermissionDenied, "denied"));
        assert_eq!(io_error.to_string(), "denied");
        let source = io_error
            .source()
            .expect("LockError::Io exposes the inner io::Error as source");
        assert_eq!(source.to_string(), "denied");
    }

    #[test]
    fn try_lock_exclusive_rejects_contending_handle_unless_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock.h5");
        let first = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let second = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();

        super::try_lock_exclusive(&first, LockMode::Enabled).unwrap();
        for mode in [LockMode::Enabled, LockMode::BestEffort] {
            let err = super::try_lock_exclusive(&second, mode).unwrap_err();
            assert!(matches!(err, LockError::WouldBlock), "{err:?}");
        }
        super::try_lock_exclusive(&second, LockMode::Disabled).unwrap();

        drop(first);
        super::try_lock_exclusive(&second, LockMode::Enabled).unwrap();
        drop(second);
    }
}
