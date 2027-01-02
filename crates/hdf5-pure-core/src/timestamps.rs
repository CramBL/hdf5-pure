#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ObjectTimes {
    access: u32,
    modification: u32,
    change: u32,
    birth: u32,
}

impl ObjectTimes {
    /// Creates an [`ObjectTimes`] with all four timestamps set to `unix_seconds`.
    #[must_use]
    pub const fn at(unix_seconds: u32) -> Self {
        Self {
            access: unix_seconds,
            modification: unix_seconds,
            change: unix_seconds,
            birth: unix_seconds,
        }
    }

    /// Sets the access timestamp, in seconds since the Unix epoch.
    #[must_use]
    pub const fn with_access(self, access: u32) -> Self {
        Self { access, ..self }
    }

    /// Sets the modification timestamp, in seconds since the Unix epoch.
    #[must_use]
    pub const fn with_modification(self, modification: u32) -> Self {
        Self {
            modification,
            ..self
        }
    }

    /// Sets the change timestamp, in seconds since the Unix epoch.
    #[must_use]
    pub const fn with_change(self, change: u32) -> Self {
        Self { change, ..self }
    }

    /// Sets the birth timestamp, in seconds since the Unix epoch.
    #[must_use]
    pub const fn with_birth(self, birth: u32) -> Self {
        Self { birth, ..self }
    }

    /// Returns the time the object's raw data was last read or written, in seconds since the
    /// Unix epoch.
    #[must_use]
    pub const fn access(self) -> u32 {
        self.access
    }

    /// Returns the time the object's raw data was last written, in seconds since the Unix epoch.
    #[must_use]
    pub const fn modification(self) -> u32 {
        self.modification
    }

    /// Returns the time the object's metadata was last changed, in seconds since the Unix epoch.
    #[must_use]
    pub const fn change(self) -> u32 {
        self.change
    }

    /// Returns the time the object was created, in seconds since the Unix epoch.
    #[must_use]
    pub const fn birth(self) -> u32 {
        self.birth
    }
}
