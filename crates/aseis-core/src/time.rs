//! Civil dates and times: proleptic Gregorian calendar, UTC, no leap
//! seconds, with times as `f64` seconds since 1970-01-01T00:00:00.
//!
//! One implementation of the calendar arithmetic that the program rewrites
//! each carried a copy of (Howard Hinnant's `days_from_civil` and
//! `civil_from_days`). Splitting an epoch time is exact for t >= 0: whole
//! days and minutes come from integer arithmetic and the second is the
//! remainder of the day minus `60 * minutes`, a subtraction without
//! rounding error, so no division's rounding matters. A negative time's
//! whole-day shift rounds (about 1e-11 s), as in NonLinLoc and HypoDD.
//! [`epoch_seconds`] rounds once, when `second` is added.
//!
//! Program-specific output rules have their own names:
//!
//! * [`CivilTime::from_epoch_round_epoch`]: round the time itself, then
//!   split it (GrowClust's writers, `calendar_ms`).
//! * [`CivilTime::from_epoch_round_seconds`]: split, round the seconds
//!   field and carry into the minute, hour, day, month and year (HypoDD's
//!   writers, `epoch_to_civil_rounded`).
//! * [`CivilTime::from_day_offset`]: a day number plus seconds into it,
//!   without first forming the (less precise) epoch time (NonLinLoc's
//!   `day_time`).

use thiserror::Error;

/// Seconds in a day.
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Largest absolute year accepted by the range-checked constructors.
pub const MAX_YEAR: i64 = 1_000_000;

/// Largest absolute time (s, about 31.7 million years) that
/// [`CivilTime::from_epoch`] converts; larger magnitudes are clamped.
pub const MAX_EPOCH_SECONDS: f64 = 1e15;

/// A field of a civil time that is out of range.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum TimeError {
    /// The year is beyond [`MAX_YEAR`].
    #[error("year {0} is outside -{MAX_YEAR}..={MAX_YEAR}")]
    Year(i64),
    /// The month is not 1 to 12.
    #[error("month {0} is outside 1..=12")]
    Month(i64),
    /// The day is not a day of the month.
    #[error("day {day} is outside 1..={last} for {year}-{month:02}")]
    Day {
        /// Year.
        year: i64,
        /// Month.
        month: i64,
        /// Day.
        day: i64,
        /// Last day of the month.
        last: i64,
    },
    /// The hour is not 0 to 23.
    #[error("hour {0} is outside 0..=23")]
    Hour(i64),
    /// The minute is not 0 to 59.
    #[error("minute {0} is outside 0..=59")]
    Minute(i64),
    /// The second is not finite or not in [0, 60).
    #[error("second {0} is not in [0, 60)")]
    Second(f64),
}

/// Whether `year` is a leap year of the proleptic Gregorian calendar.
pub fn is_leap_year(year: i64) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

/// Number of days of `month` (1-12) in `year`; 0 for another month.
pub fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Hinnant's `days_from_civil` for a month in 1..=12, in i128 so that no
/// i64 year overflows.
fn days_from_civil_i128(year: i128, month: i128, day: i128) -> i128 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn saturate(v: i128) -> i64 {
    v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Days since 1970-01-01 of a civil date.
///
/// Out-of-range fields carry over: month 13 is January of the next year,
/// month 0 December of the year before, day 0 the last day of the month
/// before and day 32 of January is February 1. Months 0 to 14 give the
/// same result as the ports' original expressions. Any i64 fields are
/// accepted; a result beyond i64 saturates. See
/// [`checked_days_from_civil`] for a range-checked version.
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let month = i128::from(month);
    let y = i128::from(year) + (month - 1).div_euclid(12);
    let m = (month - 1).rem_euclid(12) + 1;
    saturate(days_from_civil_i128(y, m, 1) + i128::from(day) - 1)
}

/// [`days_from_civil`] of a valid date: a month in 1..=12, a day of that
/// month and |year| <= [`MAX_YEAR`].
pub fn checked_days_from_civil(year: i64, month: i64, day: i64) -> Result<i64, TimeError> {
    check_date(year, month, day)?;
    Ok(days_from_civil(year, month, day))
}

fn check_date(year: i64, month: i64, day: i64) -> Result<(), TimeError> {
    if !(-MAX_YEAR..=MAX_YEAR).contains(&year) {
        return Err(TimeError::Year(year));
    }
    if !(1..=12).contains(&month) {
        return Err(TimeError::Month(month));
    }
    let last = days_in_month(year, month);
    if !(1..=last).contains(&day) {
        return Err(TimeError::Day {
            year,
            month,
            day,
            last,
        });
    }
    Ok(())
}

/// Civil date (year, month 1-12, day 1-31) of a day count since
/// 1970-01-01. Defined for every i64.
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = i128::from(days) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i128::from(m <= 2);
    (saturate(y), m as i64, d as i64)
}

/// Seconds since 1970-01-01 of a civil time. Out-of-range fields carry
/// over as in [`days_from_civil`] (hour 24, minute 60, second 60.5, ...);
/// any i64 fields are accepted without overflow. The whole minutes are
/// summed exactly in integers before `second` is added, which is
/// bit-identical to GrowClust's `epoch_seconds`, HypoDD's `civil_to_epoch`
/// and Hypoinverse's `epoch_minute` (with `second` 0).
pub fn epoch_seconds(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: f64) -> f64 {
    let month = i128::from(month);
    let y = i128::from(year) + (month - 1).div_euclid(12);
    let m = (month - 1).rem_euclid(12) + 1;
    let days = days_from_civil_i128(y, m, 1) + i128::from(day) - 1;
    ((days * 24 + i128::from(hour)) * 60 + i128::from(minute)) as f64 * 60.0 + second
}

/// A civil date and time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CivilTime {
    /// Year.
    pub year: i64,
    /// Month, 1-12.
    pub month: i64,
    /// Day of the month, 1-31.
    pub day: i64,
    /// Hour, 0-23.
    pub hour: i64,
    /// Minute, 0-59.
    pub minute: i64,
    /// Second, in [0, 60) (NaN only from a NaN time).
    pub second: f64,
}

impl CivilTime {
    /// A civil time from fields that must all be in range (see
    /// [`TimeError`]).
    pub fn new(
        year: i64,
        month: i64,
        day: i64,
        hour: i64,
        minute: i64,
        second: f64,
    ) -> Result<Self, TimeError> {
        check_date(year, month, day)?;
        if !(0..24).contains(&hour) {
            return Err(TimeError::Hour(hour));
        }
        if !(0..60).contains(&minute) {
            return Err(TimeError::Minute(minute));
        }
        if !(0.0..60.0).contains(&second) {
            return Err(TimeError::Second(second));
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

    /// Civil time of `t` seconds since 1970-01-01. `t` is clamped to
    /// +-[`MAX_EPOCH_SECONDS`] (1e15); NaN gives 1970-01-01 00:00 with a NaN
    /// second. Bit-identical to HypoDD's `epoch_to_civil` for every non-NaN
    /// `t` (HypoDD gives 0.0 for NaN). Bit-identical to GrowClust's
    /// `calendar` for 0 <= t <= 1e14; GrowClust clamps at +-1e14, not 1e15,
    /// so its port clamps `t` to +-1e14 before calling this. Before 1970
    /// GrowClust's second can differ in the last bits (by about 1e-11 s).
    pub fn from_epoch(t: f64) -> Self {
        Self::from_day_offset(0, t)
    }

    /// Civil time of `offset` seconds after the start of day `day` (days
    /// since 1970-01-01). Any offset is allowed (negative, or more than a
    /// day); the result is normalized as NonLinLoc's `day_time` does:
    /// shift by whole days (which rounds a negative offset to the
    /// precision of a day's seconds), then split the seconds of the day
    /// exactly. `offset` is clamped to +-[`MAX_EPOCH_SECONDS`] and NaN gives
    /// the start of `day` with a NaN second.
    pub fn from_day_offset(day: i64, offset: f64) -> Self {
        if offset.is_nan() {
            let mut c = Self::from_minutes(i128::from(day) * 1440);
            c.second = f64::NAN;
            return c;
        }
        let offset = offset.clamp(-MAX_EPOCH_SECONDS, MAX_EPOCH_SECONDS);
        // Shift by whole days first, as NonLinLoc and HypoDD do: for a
        // negative offset `offset - shift * 86400` rounds to the precision
        // of a day's seconds (about 1e-11 s).
        let shift = (offset / 86_400.0).floor();
        let mut rem = offset - shift * 86_400.0;
        let mut day = i128::from(day) + shift as i128;
        if rem < 0.0 {
            // The division rounded up to a whole day.
            rem += 86_400.0;
            day -= 1;
        }
        if rem >= 86_400.0 {
            rem -= 86_400.0;
            day += 1;
        }
        // Within the day the split is exact: `rem - 60 * minutes` has no
        // rounding error for 0 <= rem < 86400.
        let minutes = rem.floor() as i64 / 60;
        let second = rem - (minutes * 60) as f64;
        debug_assert!((0.0..60.0).contains(&second), "{rem} {second}");
        let mut c = Self::from_minutes(day * 1440 + i128::from(minutes));
        c.second = second;
        c
    }

    fn from_minutes(minutes: i128) -> Self {
        let days = saturate(minutes.div_euclid(1440));
        let rem = minutes.rem_euclid(1440) as i64;
        let (year, month, day) = civil_from_days(days);
        Self {
            year,
            month,
            day,
            hour: rem / 60,
            minute: rem % 60,
            second: 0.0,
        }
    }

    /// GrowClust's output rule (`calendar_ms` for 3 decimals): round `t`
    /// to `decimals` decimals of a second, then split it, so that 59.9996
    /// s is printed as 0.000 s of the next minute. `decimals` 0 to 9.
    pub fn from_epoch_round_epoch(t: f64, decimals: u32) -> Self {
        let f = 10f64.powi(decimals.min(9) as i32);
        Self::from_epoch((t * f).round() / f)
    }

    /// HypoDD's output rule (`epoch_to_civil_rounded`): split `t`, round
    /// the seconds field to `decimals` decimals and, when that gives 60,
    /// carry into the next minute (and hour, day, month, year).
    /// `decimals` 0 to 9.
    pub fn from_epoch_round_seconds(t: f64, decimals: u32) -> Self {
        let f = 10f64.powi(decimals.min(9) as i32);
        let mut c = Self::from_epoch(t);
        c.second = (c.second * f).round() / f;
        if c.second >= 60.0 {
            let start = epoch_seconds(c.year, c.month, c.day, c.hour, c.minute, 0.0);
            c = Self::from_epoch(start + 60.0);
        }
        c
    }

    /// Seconds since 1970-01-01 ([`epoch_seconds`] of the fields).
    pub fn to_epoch(&self) -> f64 {
        epoch_seconds(
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
            self.second,
        )
    }

    /// Days since 1970-01-01 of the date.
    pub fn days(&self) -> i64 {
        days_from_civil(self.year, self.month, self.day)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The ports' original implementations, kept here to prove that the
    /// shared ones give the same results.
    mod original {
        // crates/aseis-hypoinverse/src/formats/fortran.rs
        pub fn hyp_days_from_civil(y: i64, m: i64, d: i64) -> i64 {
            let y = if m <= 2 { y - 1 } else { y };
            let era = y.div_euclid(400);
            let yoe = y - era * 400;
            let mp = (m + 9) % 12;
            let doy = (153 * mp + 2) / 5 + d - 1;
            let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            era * 146_097 + doe - 719_468
        }

        // crates/aseis-nonlinloc/src/time.rs, crates/aseis-hypodd/src/geo.rs
        pub fn nll_days_from_civil(year: i64, month: u32, day: u32) -> i64 {
            let y = if month <= 2 { year - 1 } else { year };
            let era = y.div_euclid(400);
            let yoe = y - era * 400;
            let m = month as i64;
            let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
            let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            era * 146097 + doe - 719468
        }

        // crates/aseis-growclust/src/time.rs `calendar` (fields only).
        pub fn growclust_calendar(t: f64) -> (i64, i64, i64, i64, i64, f64) {
            let t = t.clamp(-1e14, 1e14);
            let minutes = (t / 60.0).floor();
            let mut second = t - minutes * 60.0;
            let mut minutes = minutes as i64;
            if second >= 60.0 {
                second -= 60.0;
                minutes += 1;
            }
            let days = minutes.div_euclid(1440);
            let rem = minutes.rem_euclid(1440);
            let (y, m, d) = super::super::civil_from_days(days);
            (y, m, d, rem / 60, rem % 60, second)
        }

        // crates/aseis-hypodd/src/geo.rs `epoch_to_civil`.
        pub fn hypodd_epoch_to_civil(t: f64) -> (i64, i64, i64, i64, i64, f64) {
            let t = if t.is_nan() {
                0.0
            } else {
                t.clamp(-1e15, 1e15)
            };
            let days = (t / 86_400.0).floor();
            let mut sod = t - days * 86_400.0;
            let mut days = days as i64;
            if sod >= 86_400.0 {
                sod -= 86_400.0;
                days += 1;
            }
            let (y, mo, d) = super::super::civil_from_days(days);
            let hour = (sod / 3600.0).floor().min(23.0);
            let minute = ((sod - hour * 3600.0) / 60.0).floor().min(59.0);
            let sec = sod - hour * 3600.0 - minute * 60.0;
            (y, mo, d, hour as i64, minute as i64, sec)
        }

        // crates/aseis-hypodd/src/geo.rs `epoch_to_civil_rounded`.
        pub fn hypodd_rounded(t: f64, decimals: i32) -> (i64, i64, i64, i64, i64, f64) {
            let f = 10f64.powi(decimals);
            let (y, mo, d, h, mi, s) = hypodd_epoch_to_civil(t);
            let s = (s * f).round() / f;
            if s >= 60.0 {
                let start = super::super::epoch_seconds(y, mo, d, h, mi, 0.0);
                hypodd_epoch_to_civil(start + 60.0)
            } else {
                (y, mo, d, h, mi, s)
            }
        }

        // crates/aseis-nonlinloc/src/time.rs `day_time`.
        pub fn nll_day_time(day: i64, offset: f64) -> (i64, i64, i64, i64, i64, f64) {
            fn split(day_start: f64, offset: f64) -> (i64, i64, i64, i64, i64, f64) {
                let (y, m, d) = super::super::civil_from_days((day_start / 86400.0).round() as i64);
                let hour = (offset / 3600.0).trunc();
                let rem = offset - hour * 3600.0;
                let minute = (rem / 60.0).trunc();
                (y, m, d, hour as i64, minute as i64, rem - minute * 60.0)
            }
            let shift = (offset / 86400.0).floor();
            let rem = offset - shift * 86400.0;
            let t = split((day + shift as i64) as f64 * 86400.0, rem);
            if t.3 >= 24 {
                split((day + shift as i64 + 1) as f64 * 86400.0, 0.0)
            } else {
                t
            }
        }
    }

    fn fields(c: CivilTime) -> (i64, i64, i64, i64, i64, f64) {
        (c.year, c.month, c.day, c.hour, c.minute, c.second)
    }

    #[test]
    fn known_dates() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2010, 1, 3), 14_612);
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
        assert_eq!(days_from_civil(1969, 12, 31), -1);
        assert_eq!(days_from_civil(1600, 2, 29), -135_081);
        assert_eq!(days_from_civil(2020, 1, 1), 18_262);
        assert_eq!(civil_from_days(18_262 + 59), (2020, 2, 29));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(epoch_seconds(2000, 3, 1, 0, 0, 0.0), 951_868_800.0);
        assert_eq!(epoch_seconds(1970, 1, 1, 1, 1, 0.0), 3660.0);
    }

    #[test]
    fn fields_carry() {
        assert_eq!(days_from_civil(2012, 13, 1), days_from_civil(2013, 1, 1));
        assert_eq!(days_from_civil(2012, 0, 1), days_from_civil(2011, 12, 1));
        assert_eq!(days_from_civil(2012, 3, 0), days_from_civil(2012, 2, 29));
        assert_eq!(days_from_civil(2012, -11, 1), days_from_civil(2011, 1, 1));
        assert_eq!(days_from_civil(2012, 27, 1), days_from_civil(2014, 3, 1));
        let c = CivilTime::from_epoch(epoch_seconds(2011, 12, 31, 23, 59, 60.5));
        assert_eq!(fields(c), (2012, 1, 1, 0, 0, 0.5));
    }

    #[test]
    fn extremes_do_not_overflow() {
        assert_eq!(days_from_civil(i64::MAX, i64::MAX, i64::MAX), i64::MAX);
        assert_eq!(days_from_civil(i64::MIN, i64::MIN, i64::MIN), i64::MIN);
        let (y, m, d) = civil_from_days(i64::MAX);
        assert!(y > 1_000_000_000 && (1..=12).contains(&m) && (1..=31).contains(&d));
        let (y, _, _) = civil_from_days(i64::MIN);
        assert!(y < -1_000_000_000);
        let t = epoch_seconds(i64::MAX, i64::MAX, i64::MAX, i64::MAX, i64::MAX, 0.0);
        assert!(t.is_finite() && t > 1e20);
        assert!(epoch_seconds(i64::MIN, i64::MIN, i64::MIN, 0, 0, 0.0) < -1e20);
        for t in [f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300] {
            let c = CivilTime::from_epoch(t);
            assert!(c.year.abs() > 1_000_000 && c.second.is_finite());
            assert!((0.0..60.0).contains(&c.second));
        }
        let c = CivilTime::from_epoch(f64::NAN);
        assert_eq!(
            (c.year, c.month, c.day, c.hour, c.minute),
            (1970, 1, 1, 0, 0)
        );
        assert!(c.second.is_nan());
        let c = CivilTime::from_day_offset(i64::MAX, 1e15);
        assert_eq!(c.year, civil_from_days(i64::MAX).0);
        let c = CivilTime::from_day_offset(3, f64::NAN);
        assert_eq!((c.day, c.hour), (4, 0));
    }

    #[test]
    fn checked_constructors() {
        assert_eq!(checked_days_from_civil(2000, 2, 29), Ok(11_016));
        assert_eq!(
            checked_days_from_civil(2001, 2, 29),
            Err(TimeError::Day {
                year: 2001,
                month: 2,
                day: 29,
                last: 28
            })
        );
        assert_eq!(
            checked_days_from_civil(2001, 13, 1),
            Err(TimeError::Month(13))
        );
        assert_eq!(
            checked_days_from_civil(MAX_YEAR + 1, 1, 1),
            Err(TimeError::Year(MAX_YEAR + 1))
        );
        assert!(CivilTime::new(2000, 1, 1, 23, 59, 59.5).is_ok());
        assert_eq!(
            CivilTime::new(2000, 1, 1, 24, 0, 0.0),
            Err(TimeError::Hour(24))
        );
        assert_eq!(
            CivilTime::new(2000, 1, 1, 0, -1, 0.0),
            Err(TimeError::Minute(-1))
        );
        assert_eq!(
            CivilTime::new(2000, 1, 1, 0, 0, 60.0),
            Err(TimeError::Second(60.0))
        );
        assert!(CivilTime::new(2000, 1, 1, 0, 0, f64::NAN).is_err());
        assert!(CivilTime::new(2000, 1, 32, 0, 0, 0.0).is_err());
        assert_eq!(days_in_month(1900, 2), 28);
        assert_eq!(days_in_month(2000, 2), 29);
        assert_eq!(days_in_month(2000, 13), 0);
        assert!(!is_leap_year(-100) && is_leap_year(-400) && is_leap_year(-4));
        let e = TimeError::Day {
            year: 2001,
            month: 2,
            day: 29,
            last: 28,
        };
        assert_eq!(e.to_string(), "day 29 is outside 1..=28 for 2001-02");
        let c = CivilTime::new(2001, 2, 28, 12, 30, 1.5).unwrap();
        assert_eq!(CivilTime::from_epoch(c.to_epoch()), c);
        assert_eq!(c.days(), days_from_civil(2001, 2, 28));
    }

    #[test]
    fn rounding_rules() {
        // Both rules carry 59.9996 s into the next year.
        let t = epoch_seconds(1999, 12, 31, 23, 59, 59.9996);
        assert_eq!(
            fields(CivilTime::from_epoch_round_seconds(t, 3)),
            (2000, 1, 1, 0, 0, 0.0)
        );
        assert_eq!(
            fields(CivilTime::from_epoch_round_epoch(t, 3)),
            (2000, 1, 1, 0, 0, 0.0)
        );
        let t = epoch_seconds(2001, 2, 28, 23, 59, 59.996);
        assert_eq!(
            fields(CivilTime::from_epoch_round_seconds(t, 2)),
            (2001, 3, 1, 0, 0, 0.0)
        );
        let c = CivilTime::from_epoch_round_seconds(epoch_seconds(2001, 2, 28, 12, 0, 1.234), 2);
        assert!((c.second - 1.23).abs() < 1e-9);
        assert_eq!(CivilTime::from_epoch_round_epoch(0.4, 0).second, 0.0);
    }

    #[test]
    fn nonlinloc_day_offsets() {
        let c = CivilTime::from_day_offset(1, -1.5);
        assert_eq!(fields(c), (1970, 1, 1, 23, 59, 58.5));
        let c = CivilTime::from_day_offset(0, 86400.0 + 3661.25);
        assert_eq!((c.day, c.hour, c.minute, c.second), (2, 1, 1, 1.25));
        let c = CivilTime::from_day_offset(0, -1e-12);
        assert_eq!(fields(c), (1970, 1, 1, 0, 0, 0.0));
    }

    #[test]
    fn negative_times_below_a_minute_carry() {
        // t + 60 rounds up to exactly 60 here.
        let c = CivilTime::from_epoch(-1e-20);
        assert_eq!(fields(c), (1970, 1, 1, 0, 0, 0.0));
        let c = CivilTime::from_epoch(-0.25);
        assert_eq!(fields(c), (1969, 12, 31, 23, 59, 59.75));
        // The day shift of NonLinLoc and HypoDD rounds -1e-12 + 86400 up.
        let c = CivilTime::from_day_offset(5, -1e-12);
        assert_eq!(fields(c), (1970, 1, 6, 0, 0, 0.0));
    }

    /// Epoch times of realistic catalogs: years 1800-2200 with fractions
    /// down to 2^-20 s, plus arbitrary bit patterns in the same range.
    fn epochs() -> impl Strategy<Value = f64> {
        prop_oneof![
            (-5_364_662_400i64..7_258_118_400, 0u32..(1 << 20))
                .prop_map(|(s, f)| s as f64 + f as f64 / (1u64 << 20) as f64),
            -5.4e9f64..7.3e9,
            -1e6f64..1e6,
        ]
    }

    /// Every non-NaN f64: realistic epochs, both clamp limits and their
    /// neighbourhood, and arbitrary bit patterns (subnormals, huge, inf).
    fn any_epoch() -> impl Strategy<Value = f64> {
        prop_oneof![
            epochs(),
            -2e15f64..2e15,
            -2e14f64..2e14,
            prop::num::f64::ANY.prop_filter("not NaN", |t| !t.is_nan()),
            Just(1e14),
            Just(-1e14),
            Just(1e15),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ]
    }

    /// Whether two splits of a negative `t` name the same instant: ours
    /// rounds `t` to the precision of a day's seconds, GrowClust's to a
    /// minute's, so the two may differ by a carry across a minute boundary
    /// (t = -3e-13 s: 1970-01-01 00:00:00 and 1969-12-31 23:59:59.9999999999997).
    fn same_instant(
        a: (i64, i64, i64, i64, i64, f64),
        b: (i64, i64, i64, i64, i64, f64),
        t: f64,
    ) -> bool {
        let minute = |c: (i64, i64, i64, i64, i64, f64)| {
            days_from_civil(c.0, c.1, c.2) * 1440 + c.3 * 60 + c.4
        };
        let carry = minute(a) - minute(b);
        let tol = 2e-11 * (1.0 + t.abs().min(1e14) / 86_400.0);
        carry.abs() <= 1 && (a.5 + 60.0 * carry as f64 - b.5).abs() < tol
    }

    #[test]
    fn negative_split_may_carry_a_minute() {
        let t = -3.1016326812272566e-13;
        let ours = fields(CivilTime::from_epoch(t));
        assert_eq!(ours, original::hypodd_epoch_to_civil(t));
        let g = original::growclust_calendar(t);
        assert_eq!((ours.4, g.4), (0, 59));
        assert!(same_instant(ours, g, t));
        assert!(!same_instant(ours, (g.0, g.1, g.2, g.3, g.4, g.5 - 1.0), t));
    }

    proptest! {
        #[test]
        fn days_round_trip(days in -1_000_000_000i64..1_000_000_000) {
            let (y, m, d) = civil_from_days(days);
            prop_assert_eq!(days_from_civil(y, m, d), days);
            prop_assert_eq!(checked_days_from_civil(y, m, d).ok(), (y.abs() <= MAX_YEAR).then_some(days));
        }

        #[test]
        fn days_match_the_ports(y in -100_000i64..100_000, m in 0i64..=14, d in -40i64..70) {
            let ours = days_from_civil(y, m, d);
            prop_assert_eq!(ours, original::hyp_days_from_civil(y, m, d));
            if m >= 0 && d >= 0 {
                prop_assert_eq!(ours, original::nll_days_from_civil(y, m as u32, d as u32));
            }
        }

        #[test]
        fn epoch_round_trip(y in 0i64..9999, mo in 1i64..=12, d in 1i64..=28,
                            h in 0i64..24, mi in 0i64..60, s in 0.0f64..59.999) {
            let t = epoch_seconds(y, mo, d, h, mi, s);
            let c = CivilTime::from_epoch(t);
            prop_assert_eq!((c.year, c.month, c.day, c.hour, c.minute), (y, mo, d, h, mi));
            // Rounding of `t` itself: half an ulp of up to 3e11 s.
            prop_assert!((c.second - s).abs() <= t.abs() * f64::EPSILON);
            prop_assert!(CivilTime::new(y, mo, d, h, mi, s).is_ok());
        }

        #[test]
        fn split_is_exact(t in epochs()) {
            let c = CivilTime::from_epoch(t);
            prop_assert!((0.0..60.0).contains(&c.second));
            let whole = epoch_seconds(c.year, c.month, c.day, c.hour, c.minute, 0.0);
            if t >= 0.0 {
                prop_assert_eq!(whole + c.second, t);
            } else {
                prop_assert!((whole + c.second - t).abs() < 2e-11);
            }
        }

        #[test]
        fn split_matches_growclust_and_hypodd(t in any_epoch()) {
            let ours = fields(CivilTime::from_epoch(t));
            prop_assert_eq!(ours, original::hypodd_epoch_to_civil(t));
            // GrowClust clamps at 1e14: its port clamps before calling.
            let clamped = fields(CivilTime::from_epoch(t.clamp(-1e14, 1e14)));
            let g = original::growclust_calendar(t);
            if t >= 0.0 {
                prop_assert_eq!(clamped, g);
                if t <= 1e14 {
                    prop_assert_eq!(ours, g);
                }
            } else {
                prop_assert!(same_instant(clamped, g, t), "{:?} {:?}", clamped, g);
            }
        }

        #[test]
        fn nan_split(day in -1000i64..1000) {
            let c = CivilTime::from_day_offset(day, f64::NAN);
            prop_assert!(c.second.is_nan());
            prop_assert_eq!((c.hour, c.minute), (0, 0));
            let h = original::hypodd_epoch_to_civil(f64::NAN);
            prop_assert_eq!(h, (1970, 1, 1, 0, 0, 0.0));
        }

        #[test]
        fn rounding_matches_the_ports(t in prop_oneof![epochs(), -1e14f64..1e14], decimals in 0u32..6) {
            prop_assert_eq!(
                fields(CivilTime::from_epoch_round_seconds(t, decimals)),
                original::hypodd_rounded(t, decimals as i32)
            );
            let f = 10f64.powi(decimals as i32);
            let rounded = (t * f).round() / f;
            if rounded >= 0.0 {
                prop_assert_eq!(
                    fields(CivilTime::from_epoch_round_epoch(t, decimals)),
                    original::growclust_calendar(rounded)
                );
            }
        }

        #[test]
        fn day_offsets_match_nonlinloc(day in -100_000i64..100_000, offset in -2e5f64..2e5) {
            prop_assert_eq!(
                fields(CivilTime::from_day_offset(day, offset)),
                original::nll_day_time(day, offset)
            );
        }
    }
}
