//! ObsPy's ``UTCDateTime`` arithmetic on integer nanoseconds, reproduced
//! exactly so that trimming and merging pick the samples ObsPy picks.
//!
//! A time is an ``i64`` count of nanoseconds since 1970 (``UTCDateTime.ns``)
//! and the default precision (6 decimal places of a second) is assumed, as
//! ObsPy's ``Stats`` uses it.

use crate::error::{Result, WaveformError};

/// Python's ``round(x, ndigits)`` for a float and ``ndigits >= 0``: the
/// correctly rounded decimal with ties to even, read back as a float.
#[must_use]
pub fn py_round(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    // Rust's fixed-precision formatting is exact and rounds ties to even,
    // as CPython's dtoa (mode 3) does.
    format!("{x:.ndigits$}").parse().unwrap_or(x)
}

/// Python's float ``%``: the remainder has the sign of the divisor.
#[must_use]
pub fn py_mod(x: f64, y: f64) -> f64 {
    let r = x % y;
    if r != 0.0 && ((r < 0.0) != (y < 0.0)) {
        r + y
    } else if r == 0.0 {
        0.0_f64.copysign(y)
    } else {
        r
    }
}

/// ObsPy's ``compatibility.round_away``: nearest integer, halves away from
/// zero (``np.round``, ties to even, otherwise).
#[must_use]
pub fn round_away(x: f64) -> f64 {
    let (floor, ceil) = (x.floor(), x.ceil());
    if floor != ceil && (x - floor).abs() == (ceil - x).abs() {
        x.trunc() + x.signum()
    } else {
        x.round_ties_even()
    }
}

/// Python's ``int(round(seconds * 1e9))`` as nanoseconds.
fn seconds_to_ns(seconds: f64) -> Result<i64> {
    let ns = (seconds * 1e9).round_ties_even();
    // 2^63 is exactly representable; anything at or beyond it overflows.
    if !ns.is_finite() || ns.abs() >= 2f64.powi(63) {
        return Err(WaveformError::invalid(format!(
            "time offset of {seconds} s is out of range"
        )));
    }
    Ok(ns as i64)
}

/// ``UTCDateTime + seconds``.
pub fn add(ns: i64, seconds: f64) -> Result<i64> {
    ns.checked_add(seconds_to_ns(seconds)?)
        .ok_or_else(|| WaveformError::invalid("time out of range"))
}

/// ``UTCDateTime - UTCDateTime`` in seconds, rounded to microseconds.
#[must_use]
pub fn sub(a: i64, b: i64) -> f64 {
    py_round(seconds(a, b), 6)
}

/// `a` - `b` in seconds, not rounded as [`sub`] is.
#[must_use]
pub fn seconds(a: i64, b: i64) -> f64 {
    (i128::from(a) - i128::from(b)) as f64 / 1e9
}

/// The value ``UTCDateTime`` comparisons use: nanoseconds rounded to whole
/// microseconds, ties to even (``round(ns, -3)``).
#[must_use]
pub fn key(ns: i64) -> i128 {
    let ns = i128::from(ns);
    let (q, r) = (ns.div_euclid(1000), ns.rem_euclid(1000));
    let q = if r > 500 || (r == 500 && q % 2 != 0) {
        q + 1
    } else {
        q
    };
    q * 1000
}

/// ``Stats.delta`` of a sampling rate.
#[must_use]
pub fn delta(sampling_rate: f64) -> f64 {
    if sampling_rate == 0.0 {
        0.0
    } else {
        1.0 / sampling_rate
    }
}

/// ``Stats.endtime`` of a trace.
pub fn endtime(start: i64, npts: usize, sampling_rate: f64) -> Result<i64> {
    let diff = if npts == 0 {
        0.0
    } else {
        (npts - 1) as f64 * delta(sampling_rate)
    };
    add(start, diff)
}

/// ``UTCDateTime.timestamp``.
#[must_use]
pub fn timestamp(ns: i64) -> f64 {
    ns as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_matches_python() {
        // Values from CPython 3.14.
        assert_eq!(py_round(0.007_812_5, 6), 0.007_812);
        assert_eq!(py_round(2.5, 0), 2.0);
        assert_eq!(py_round(3.5, 0), 4.0);
        assert_eq!(py_round(0.125, 2), 0.12);
        assert_eq!(py_round(0.375, 2), 0.38);
        assert_eq!(py_round(2.675, 2), 2.67);
        assert_eq!(py_round(-0.000_000_5, 6), -0.0);
        assert!(py_round(f64::NAN, 3).is_nan());
        assert_eq!(py_round(f64::INFINITY, 3), f64::INFINITY);
        assert_eq!(round_away(2.5), 3.0);
        assert_eq!(round_away(-2.5), -3.0);
        assert_eq!(round_away(1.4), 1.0);
        assert_eq!(round_away(-1.6), -2.0);
        assert_eq!(round_away(11.0), 11.0);
        assert_eq!(py_mod(-1.0, 3.0), 2.0);
        assert_eq!(py_mod(1.0, -3.0), -2.0);
        assert!(py_mod(0.0, -3.0).is_sign_negative());
        assert_eq!(py_mod(4.0, 3.0), 1.0);
    }

    #[test]
    fn utcdatetime_arithmetic() {
        assert_eq!(add(0, 1.5).unwrap(), 1_500_000_000);
        assert_eq!(add(10, -1e-9).unwrap(), 9);
        assert!(add(0, f64::NAN).is_err());
        assert!(add(0, 1e300).is_err());
        assert!(add(i64::MAX, 1.0).is_err());
        assert_eq!(sub(1_500_000_000, 0), 1.5);
        assert_eq!(sub(1_000_000_400, 1_000_000_000), 0.0);
        assert_eq!(sub(1_000_000_600, 1_000_000_000), 0.000_001);
        assert_eq!(key(1500), 2000);
        assert_eq!(key(2500), 2000);
        assert_eq!(key(2501), 3000);
        assert_eq!(key(-1500), -2000);
        assert_eq!(delta(0.0), 0.0);
        assert_eq!(delta(4.0), 0.25);
        assert_eq!(endtime(0, 0, 100.0).unwrap(), 0);
        assert_eq!(endtime(0, 101, 100.0).unwrap(), 1_000_000_000);
        assert_eq!(timestamp(1_500_000_000), 1.5);
    }
}
