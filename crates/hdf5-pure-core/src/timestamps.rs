//! HDF5 object timestamp values and tracking policies.
//!
//! Version 2 object headers store four 32-bit Unix timestamps in their prefix ([`ObjectTimes`]),
//! and Object Modification Time messages record a single modification timestamp
//! ([`LegacyModificationTime`]).

use crate::FormatError;

/// The access, modification, change, and birth timestamps of a version 2 object header.
///
/// Each field stores whole seconds since the Unix epoch (`1970-01-01T00:00:00Z`) as a 32-bit
/// unsigned integer. The version 2 object header prefix stores all four fields when bit 5 of its
/// flags byte is set, as defined in "Version 2 Data Object Header Prefix" of the
/// [format specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::ObjectTimes;
///
/// let times = ObjectTimes::at(1_700_000_000).with_access(1_700_000_100);
/// assert_eq!(times.access(), 1_700_000_100);
/// assert_eq!(times.modification(), 1_700_000_000);
/// assert_eq!(times.change(), 1_700_000_000);
/// assert_eq!(times.birth(), 1_700_000_000);
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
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

/// A UTC calendar timestamp from an Object Modification Time (Old) message (`0x000E`).
///
/// Stores a validated Gregorian calendar date and time in UTC (`year` in `0..=9999`, `month` in
/// `1..=12`, `day` within that month, `hour` in `0..=23`, `minute` and `second` in `0..=59`),
/// matching the 14-byte ASCII format defined in "The Object Modification Time (Old) Message" of
/// the [format specification, version 4.0][spec]. Values compare in chronological order.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{FormatError, LegacyUtcTimestamp};
///
/// let ts = LegacyUtcTimestamp::from_unix_seconds(0);
/// assert_eq!(ts, LegacyUtcTimestamp::new(1970, 1, 1, 0, 0, 0)?);
/// assert_eq!(ts.unix_seconds(), Some(0));
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_omodified
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LegacyUtcTimestamp {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
}

impl LegacyUtcTimestamp {
    /// Constructs a legacy UTC timestamp from calendar components.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidLegacyModificationTime`] if `year` exceeds `9999`, `month`
    /// is outside `1..=12`, `day` is zero or exceeds the length of `month` in `year`, `hour`
    /// exceeds `23`, or `minute` or `second` exceeds `59`.
    pub const fn new(
        year: u16,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
    ) -> Result<Self, FormatError> {
        if year > MAX_YEAR
            || day == 0
            || day > days_in_month(year, month)
            || hour >= 24
            || minute >= 60
            || second >= 60
        {
            return Err(FormatError::InvalidLegacyModificationTime);
        }
        Ok(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
        })
    }

    /// Converts a 32-bit Unix-epoch timestamp to a UTC calendar timestamp.
    #[must_use]
    pub const fn from_unix_seconds(seconds: u32) -> Self {
        let days = seconds / SECONDS_PER_DAY;
        let seconds_of_day = seconds % SECONDS_PER_DAY;
        let hour = seconds_of_day / SECONDS_PER_HOUR;
        let minute_and_second = seconds_of_day % SECONDS_PER_HOUR;
        let minute = minute_and_second / SECONDS_PER_MINUTE;
        let second = minute_and_second % SECONDS_PER_MINUTE;

        let shifted_days = days + DAYS_FROM_0000_03_01_TO_1970_01_01;
        let era = shifted_days / DAYS_PER_ERA;
        let day_of_era = shifted_days - era * DAYS_PER_ERA;
        let year_of_era = (day_of_era - day_of_era / DAYS_PER_4_YEARS_NON_LEAP
            + day_of_era / DAYS_PER_100_YEARS
            - day_of_era / LAST_DAY_OF_ERA)
            / DAYS_PER_COMMON_YEAR;
        let year_base = year_of_era + era * YEARS_PER_ERA;
        let day_of_year =
            day_of_era - (DAYS_PER_COMMON_YEAR * year_of_era + year_of_era / 4 - year_of_era / 100);
        let march_month = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * march_month + 2) / 5 + 1;
        let month = if march_month < 10 {
            march_month + 3
        } else {
            march_month - 9
        };
        let year = if month <= 2 { year_base + 1 } else { year_base };

        #[expect(
            clippy::cast_possible_truncation,
            reason = "u32 Unix seconds map to years 1970..=2106, months 1..=12, days 1..=31, hours 0..=23, and minutes/seconds 0..=59"
        )]
        Self {
            year: year as u16,
            month: month as u8,
            day: day as u8,
            hour: hour as u8,
            minute: minute as u8,
            second: second as u8,
        }
    }

    /// Converts the calendar timestamp to whole seconds since the Unix epoch.
    ///
    /// Returns [`None`] if the timestamp precedes `1970-01-01T00:00:00Z` or exceeds [`u32::MAX`]
    /// seconds after the Unix epoch (`2106-02-07T06:28:15Z`).
    #[must_use]
    pub const fn unix_seconds(self) -> Option<u32> {
        if self.year < UNIX_EPOCH_YEAR {
            return None;
        }
        let year_base = (self.year as u32) - if self.month <= 2 { 1 } else { 0 };
        let era = year_base / YEARS_PER_ERA;
        let year_of_era = year_base - era * YEARS_PER_ERA;
        let march_month = if self.month > 2 {
            (self.month - 3) as u32
        } else {
            (self.month + 9) as u32
        };
        let day_of_year = (153 * march_month + 2) / 5 + (self.day as u32) - 1;
        let day_of_era =
            year_of_era * DAYS_PER_COMMON_YEAR + year_of_era / 4 - year_of_era / 100 + day_of_year;
        let shifted_days = era * DAYS_PER_ERA + day_of_era;
        let days_since_epoch = shifted_days - DAYS_FROM_0000_03_01_TO_1970_01_01;
        let total_seconds = (days_since_epoch as u64) * (SECONDS_PER_DAY as u64)
            + (self.hour as u64) * (SECONDS_PER_HOUR as u64)
            + (self.minute as u64) * (SECONDS_PER_MINUTE as u64)
            + (self.second as u64);
        if total_seconds > u32::MAX as u64 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "total_seconds is checked to be at most u32::MAX immediately above"
        )]
        Some(total_seconds as u32)
    }

    /// Returns the four-digit UTC year (`0..=9999`).
    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    /// Returns the UTC month (`1..=12`).
    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }

    /// Returns the UTC day of the month (`1..=31`).
    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }

    /// Returns the UTC hour of the day (`0..=23`).
    #[must_use]
    pub const fn hour(self) -> u8 {
        self.hour
    }

    /// Returns the UTC minute of the hour (`0..=59`).
    #[must_use]
    pub const fn minute(self) -> u8 {
        self.minute
    }

    /// Returns the UTC second of the minute (`0..=59`).
    #[must_use]
    pub const fn second(self) -> u8 {
        self.second
    }
}

/// A timestamp read from a legacy Object Modification Time message.
///
/// HDF5 object headers prior to version 2 record a single modification time in either the
/// version 1 epoch-seconds message (`0x0012`), defined in "The Object Modification Time Message"
/// of the [format specification, version 4.0][new], or the older ASCII UTC message (`0x000E`),
/// defined in "The Object Modification Time (Old) Message" of the [same version][old].
///
/// [new]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_mod
/// [old]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_omodified
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LegacyModificationTime {
    /// Whole seconds since the Unix epoch from an Object Modification Time message (`0x0012`).
    EpochSeconds(u32),
    /// A UTC calendar timestamp from an Object Modification Time (Old) message (`0x000E`).
    OldUtc(LegacyUtcTimestamp),
}

impl LegacyModificationTime {
    /// Returns the modification time in whole seconds since the Unix epoch.
    ///
    /// Returns [`None`] if `self` is [`Self::OldUtc`] and its calendar timestamp falls outside the
    /// 32-bit Unix-epoch range.
    #[must_use]
    pub const fn unix_seconds(self) -> Option<u32> {
        match self {
            Self::EpochSeconds(seconds) => Some(seconds),
            Self::OldUtc(timestamp) => timestamp.unix_seconds(),
        }
    }
}

/// The timestamps stored on an HDF5 object header.
///
/// A version 2 object header stores four 32-bit Unix timestamps in its prefix, and an earlier
/// object header stores a single modification time in an Object Modification Time message.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{ObjectTimes, ObjectTimestamps};
///
/// let timestamps = ObjectTimestamps::V2(ObjectTimes::at(1_700_000_000));
/// assert_eq!(timestamps.v2(), Some(ObjectTimes::at(1_700_000_000)));
/// assert_eq!(timestamps.legacy(), None);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ObjectTimestamps {
    /// A single modification time from an Object Modification Time message.
    Legacy(LegacyModificationTime),
    /// Access, modification, change, and birth times from a version 2 object header prefix.
    V2(ObjectTimes),
}

impl ObjectTimestamps {
    /// Returns the version 2 prefix timestamps, or [`None`] if `self` is [`Self::Legacy`].
    #[must_use]
    pub const fn v2(&self) -> Option<ObjectTimes> {
        match *self {
            Self::V2(times) => Some(times),
            Self::Legacy(_) => None,
        }
    }

    /// Returns the legacy modification time, or [`None`] if `self` is [`Self::V2`].
    #[must_use]
    pub const fn legacy(&self) -> Option<LegacyModificationTime> {
        match *self {
            Self::Legacy(time) => Some(time),
            Self::V2(_) => None,
        }
    }
}

/// Policy controlling whether an HDF5 object records timestamps.
///
/// When enabled on a version 2 object header, bit 5 of the header flags byte is set and the
/// prefix stores [`ObjectTimes`]. libhdf5 sets this policy with `H5Pset_obj_track_times`. The
/// default policy is [`Self::Untracked`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{ObjectTimes, TimestampTracking};
///
/// assert_eq!(TimestampTracking::default(), TimestampTracking::Untracked);
/// assert!(!TimestampTracking::Untracked.is_tracked());
/// assert!(TimestampTracking::Tracked.is_tracked());
/// assert!(TimestampTracking::Fixed(ObjectTimes::at(1_700_000_000)).is_tracked());
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum TimestampTracking {
    /// Records caller-supplied timestamps.
    Fixed(ObjectTimes),
    /// Records timestamps from the system clock.
    Tracked,
    /// Omits object timestamps.
    #[default]
    Untracked,
}

impl TimestampTracking {
    /// Returns `true` if object timestamps are recorded ([`Self::Tracked`] or [`Self::Fixed`]).
    #[must_use]
    pub const fn is_tracked(self) -> bool {
        match self {
            Self::Fixed(_) | Self::Tracked => true,
            Self::Untracked => false,
        }
    }
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

const fn is_leap_year(year: u16) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_omodified`, version 4.0, stores the year as four
// ASCII digits.
const MAX_YEAR: u16 = 9_999;
const UNIX_EPOCH_YEAR: u16 = 1_970;
const SECONDS_PER_MINUTE: u32 = 60;
const SECONDS_PER_HOUR: u32 = 3_600;
const SECONDS_PER_DAY: u32 = 86_400;
const DAYS_FROM_0000_03_01_TO_1970_01_01: u32 = 719_468;
const DAYS_PER_COMMON_YEAR: u32 = 365;
const DAYS_PER_4_YEARS_NON_LEAP: u32 = 1_460;
const DAYS_PER_100_YEARS: u32 = 36_524;
const LAST_DAY_OF_ERA: u32 = 146_096;
const DAYS_PER_ERA: u32 = 146_097;
const YEARS_PER_ERA: u32 = 400;

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn object_times_builders_and_getters_set_each_component_independently() {
        let base = ObjectTimes::at(100);
        assert_eq!(base.access(), 100);
        assert_eq!(base.modification(), 100);
        assert_eq!(base.change(), 100);
        assert_eq!(base.birth(), 100);

        let distinct = base
            .with_access(1)
            .with_modification(2)
            .with_change(3)
            .with_birth(4);
        assert_eq!(distinct.access(), 1);
        assert_eq!(distinct.modification(), 2);
        assert_eq!(distinct.change(), 3);
        assert_eq!(distinct.birth(), 4);
    }

    #[rstest]
    #[case::epoch_zero(0, 1970, 1, 1, 0, 0, 0)]
    #[case::one_second_before_day_one(86_399, 1970, 1, 1, 23, 59, 59)]
    #[case::non_leap_february_end(5_097_599, 1970, 2, 28, 23, 59, 59)]
    #[case::non_leap_march_start(5_097_600, 1970, 3, 1, 0, 0, 0)]
    #[case::y2k_leap_day_start(951_782_400, 2000, 2, 29, 0, 0, 0)]
    #[case::y2k_leap_day_end(951_868_799, 2000, 2, 29, 23, 59, 59)]
    #[case::y2k_march_start(951_868_800, 2000, 3, 1, 0, 0, 0)]
    #[case::leap_day_2024(1_709_210_096, 2024, 2, 29, 12, 34, 56)]
    #[case::december_end_2024(1_735_689_599, 2024, 12, 31, 23, 59, 59)]
    #[case::signed_i32_max(2_147_483_647, 2038, 1, 19, 3, 14, 7)]
    #[case::century_non_leap_2100_feb_28(4_107_456_000, 2100, 2, 28, 0, 0, 0)]
    #[case::century_non_leap_2100_mar_01(4_107_542_400, 2100, 3, 1, 0, 0, 0)]
    #[case::u32_max(u32::MAX, 2106, 2, 7, 6, 28, 15)]
    fn unix_seconds_round_trip_exact_utc_calendar_dates(
        #[case] seconds: u32,
        #[case] year: u16,
        #[case] month: u8,
        #[case] day: u8,
        #[case] hour: u8,
        #[case] minute: u8,
        #[case] second: u8,
    ) {
        let from_seconds = LegacyUtcTimestamp::from_unix_seconds(seconds);
        let expected = LegacyUtcTimestamp::new(year, month, day, hour, minute, second).unwrap();
        assert_eq!(from_seconds, expected);
        assert_eq!(from_seconds.year(), year);
        assert_eq!(from_seconds.month(), month);
        assert_eq!(from_seconds.day(), day);
        assert_eq!(from_seconds.hour(), hour);
        assert_eq!(from_seconds.minute(), minute);
        assert_eq!(from_seconds.second(), second);
        assert_eq!(from_seconds.unix_seconds(), Some(seconds));
    }

    #[test]
    fn unix_seconds_round_trips_every_month_start_in_a_non_leap_year() {
        let months_2023 = [
            (1, 1_672_531_200),
            (2, 1_675_209_600),
            (3, 1_677_628_800),
            (4, 1_680_307_200),
            (5, 1_682_899_200),
            (6, 1_685_577_600),
            (7, 1_688_169_600),
            (8, 1_690_848_000),
            (9, 1_693_526_400),
            (10, 1_696_118_400),
            (11, 1_698_796_800),
            (12, 1_701_388_800),
        ];
        for (month, seconds) in months_2023 {
            let expected = LegacyUtcTimestamp::new(2023, month, 1, 0, 0, 0).unwrap();
            assert_eq!(LegacyUtcTimestamp::from_unix_seconds(seconds), expected);
            assert_eq!(expected.unix_seconds(), Some(seconds));
        }
    }

    #[rstest]
    #[case::year_zero(0, 1, 1, 0, 0, 0)]
    #[case::pre_epoch_by_one_second(1969, 12, 31, 23, 59, 59)]
    #[case::post_u32_max_by_one_second(2106, 2, 7, 6, 28, 16)]
    #[case::year_9999(9999, 12, 31, 23, 59, 59)]
    fn unix_seconds_returns_none_outside_u32_epoch_range(
        #[case] year: u16,
        #[case] month: u8,
        #[case] day: u8,
        #[case] hour: u8,
        #[case] minute: u8,
        #[case] second: u8,
    ) {
        let timestamp = LegacyUtcTimestamp::new(year, month, day, hour, minute, second).unwrap();
        assert_eq!(timestamp.unix_seconds(), None);
    }

    #[rstest]
    #[case::year_0_leap(0, 2, 29)]
    #[case::year_1900_non_leap_feb_28(1900, 2, 28)]
    #[case::year_2000_leap(2000, 2, 29)]
    #[case::year_2024_leap(2024, 2, 29)]
    #[case::year_2100_non_leap_feb_28(2100, 2, 28)]
    #[case::year_9999_dec_31(9999, 12, 31)]
    fn legacy_utc_timestamp_accepts_valid_gregorian_leap_and_boundary_dates(
        #[case] year: u16,
        #[case] month: u8,
        #[case] day: u8,
    ) {
        let timestamp = LegacyUtcTimestamp::new(year, month, day, 23, 59, 59).unwrap();
        assert_eq!(timestamp.year(), year);
        assert_eq!(timestamp.month(), month);
        assert_eq!(timestamp.day(), day);
        assert_eq!(timestamp.hour(), 23);
        assert_eq!(timestamp.minute(), 59);
        assert_eq!(timestamp.second(), 59);
    }

    #[test]
    fn legacy_utc_timestamp_validates_every_month_length() {
        let non_leap = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        for (index, &max_day) in non_leap.iter().enumerate() {
            let month = u8::try_from(index + 1).unwrap();
            let first = LegacyUtcTimestamp::new(2023, month, 1, 0, 0, 0).unwrap();
            assert_eq!((first.month(), first.day()), (month, 1));
            let last = LegacyUtcTimestamp::new(2023, month, max_day, 0, 0, 0).unwrap();
            assert_eq!((last.month(), last.day()), (month, max_day));
            assert_eq!(
                LegacyUtcTimestamp::new(2023, month, max_day + 1, 0, 0, 0),
                Err(FormatError::InvalidLegacyModificationTime)
            );
            assert_eq!(
                LegacyUtcTimestamp::new(2023, month, 0, 0, 0, 0),
                Err(FormatError::InvalidLegacyModificationTime)
            );
        }
        let leap_day = LegacyUtcTimestamp::new(2024, 2, 29, 0, 0, 0).unwrap();
        assert_eq!(
            (leap_day.year(), leap_day.month(), leap_day.day()),
            (2024, 2, 29)
        );
        assert_eq!(
            LegacyUtcTimestamp::new(2024, 2, 30, 0, 0, 0),
            Err(FormatError::InvalidLegacyModificationTime)
        );
    }

    #[rstest]
    #[case::year_10000(10_000, 1, 1, 0, 0, 0)]
    #[case::month_0(2024, 0, 1, 0, 0, 0)]
    #[case::month_13(2024, 13, 1, 0, 0, 0)]
    #[case::day_0(2024, 1, 0, 0, 0, 0)]
    #[case::day_32(2024, 1, 32, 0, 0, 0)]
    #[case::feb_29_1900(1900, 2, 29, 0, 0, 0)]
    #[case::feb_29_2023(2023, 2, 29, 0, 0, 0)]
    #[case::feb_29_2100(2100, 2, 29, 0, 0, 0)]
    #[case::hour_24(2024, 1, 1, 24, 0, 0)]
    #[case::minute_60(2024, 1, 1, 0, 60, 0)]
    #[case::second_60(2024, 1, 1, 0, 0, 60)]
    fn legacy_utc_timestamp_rejects_out_of_range_fields(
        #[case] year: u16,
        #[case] month: u8,
        #[case] day: u8,
        #[case] hour: u8,
        #[case] minute: u8,
        #[case] second: u8,
    ) {
        assert_eq!(
            LegacyUtcTimestamp::new(year, month, day, hour, minute, second),
            Err(FormatError::InvalidLegacyModificationTime)
        );
    }

    #[test]
    fn legacy_utc_timestamp_orders_chronologically_across_every_field() {
        let ordered = [
            LegacyUtcTimestamp::new(1999, 12, 31, 23, 59, 59).unwrap(),
            LegacyUtcTimestamp::new(2000, 1, 1, 0, 0, 0).unwrap(),
            LegacyUtcTimestamp::new(2000, 2, 1, 0, 0, 0).unwrap(),
            LegacyUtcTimestamp::new(2000, 2, 2, 0, 0, 0).unwrap(),
            LegacyUtcTimestamp::new(2000, 2, 2, 1, 0, 0).unwrap(),
            LegacyUtcTimestamp::new(2000, 2, 2, 1, 1, 0).unwrap(),
            LegacyUtcTimestamp::new(2000, 2, 2, 1, 1, 1).unwrap(),
        ];
        for pair in ordered.windows(2) {
            assert!(
                pair[0] < pair[1],
                "{:?} should precede {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn legacy_modification_time_and_object_timestamps_accessors_match_variants() {
        let v2 = ObjectTimes::at(10)
            .with_modification(20)
            .with_change(30)
            .with_birth(40);
        let epoch = LegacyModificationTime::EpochSeconds(1_700_000_000);
        let utc_in_range = LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap();
        let utc_out_of_range = LegacyUtcTimestamp::new(1969, 12, 31, 23, 59, 59).unwrap();

        assert_eq!(epoch.unix_seconds(), Some(1_700_000_000));
        assert_eq!(
            LegacyModificationTime::OldUtc(utc_in_range).unix_seconds(),
            Some(1_709_210_096)
        );
        assert_eq!(
            LegacyModificationTime::OldUtc(utc_out_of_range).unix_seconds(),
            None
        );

        let wrapped_v2 = ObjectTimestamps::V2(v2);
        assert_eq!(wrapped_v2.v2(), Some(v2));
        assert_eq!(wrapped_v2.legacy(), None);

        let wrapped_legacy = ObjectTimestamps::Legacy(epoch);
        assert_eq!(wrapped_legacy.v2(), None);
        assert_eq!(wrapped_legacy.legacy(), Some(epoch));
    }

    #[test]
    fn timestamp_tracking_defaults_to_untracked_and_reports_tracked_variants() {
        assert_eq!(TimestampTracking::default(), TimestampTracking::Untracked);
        assert!(!TimestampTracking::Untracked.is_tracked());
        assert!(TimestampTracking::Tracked.is_tracked());
        assert!(TimestampTracking::Fixed(ObjectTimes::at(0)).is_tracked());
    }
}
