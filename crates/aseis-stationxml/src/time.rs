//! Times of StationXML attributes (``startDate``, ``endDate``, ...) as
//! ObsPy's ``UTCDateTime`` reads them, in integer nanoseconds.
//!
//! Only the common ISO 8601 forms are converted here
//! (``YYYY-MM-DD`` and ``YYYY-MM-DDThh:mm:ss`` with up to six decimals and
//! an optional ``Z``), where ``UTCDateTime``'s value is exact. Anything else
//! is left to ``UTCDateTime`` itself (see [`Time::Text`]).

/// A time attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Time {
    /// Not given, or not a time ``UTCDateTime`` accepts (ObsPy: ``None``).
    None,
    /// Nanoseconds since 1970-01-01 (``UTCDateTime._ns``).
    Ns(i128),
    /// A form this module does not convert; the reader's caller converts it
    /// with ``UTCDateTime`` (see `Document::resolve_times`).
    Text(String),
}

impl Time {
    /// The time of the attribute value `s` (`None`: no attribute).
    #[must_use]
    pub fn of(s: Option<&str>) -> Self {
        match s {
            None => Self::None,
            Some(s) => parse_iso(s).map_or_else(|| Self::Text(s.to_owned()), Self::Ns),
        }
    }

    /// The nanoseconds, if known.
    #[must_use]
    pub fn ns(&self) -> Option<i128> {
        match self {
            Self::Ns(t) => Some(*t),
            _ => None,
        }
    }
}

/// Days from 1970-01-01 to the given (proleptic Gregorian) date.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

/// The number of `n` ASCII digits at `b[i..]`.
fn digits(b: &[u8], i: usize, n: usize) -> Option<i64> {
    let part = b.get(i..i + n)?;
    part.iter().try_fold(0i64, |acc, &c| {
        c.is_ascii_digit().then(|| acc * 10 + i64::from(c - b'0'))
    })
}

/// ``UTCDateTime(s)._ns`` for ``YYYY-MM-DD`` and
/// ``YYYY-MM-DDThh:mm:ss[.f{1,6}][Z]``; `None` for anything else (which
/// may still be a time ``UTCDateTime`` accepts).
#[must_use]
pub fn parse_iso(s: &str) -> Option<i128> {
    let b = s.as_bytes();
    let year = digits(b, 0, 4)?;
    if b.get(4) != Some(&b'-') || b.get(7) != Some(&b'-') {
        return None;
    }
    let month = digits(b, 5, 2)?;
    let day = digits(b, 8, 2)?;
    let month_days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap(year) => 29,
        2 => 28,
        _ => return None,
    };
    if year < 1 || !(1..=month_days).contains(&day) {
        return None;
    }
    let mut seconds = days_from_civil(year, month, day) * 86_400;
    let mut micros = 0i64;
    if b.len() > 10 {
        if b.get(10) != Some(&b'T') || b.get(13) != Some(&b':') || b.get(16) != Some(&b':') {
            return None;
        }
        let (h, mi, sec) = (digits(b, 11, 2)?, digits(b, 14, 2)?, digits(b, 17, 2)?);
        if h > 23 || mi > 59 || sec > 59 {
            return None;
        }
        seconds += h * 3600 + mi * 60 + sec;
        let mut i = 19;
        if b.get(i) == Some(&b'.') {
            let n = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
            if !(1..=6).contains(&n) {
                return None;
            }
            micros = digits(b, i + 1, n)? * 10i64.pow((6 - n) as u32);
            i += 1 + n;
        }
        if b.get(i) == Some(&b'Z') {
            i += 1;
        }
        if i != b.len() {
            return None;
        }
    }
    Some(i128::from(seconds) * 1_000_000_000 + i128::from(micros) * 1000)
}

/// Python's ``round(ns, -3)`` (to microseconds, halves to even): how
/// ``UTCDateTime`` compares times of its default precision. Saturates at
/// the ends of `i128` (far beyond any date).
#[must_use]
pub fn round_micros(ns: i128) -> i128 {
    let q = ns.div_euclid(1000);
    let r = ns.rem_euclid(1000);
    let q = match (2 * r).cmp(&1000) {
        std::cmp::Ordering::Greater => q + 1,
        std::cmp::Ordering::Less => q,
        std::cmp::Ordering::Equal => q + (q & 1),
    };
    q.saturating_mul(1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_like_utcdatetime() {
        // Values from ObsPy 1.5.2's UTCDateTime(s)._ns.
        let cases = [
            ("2008-01-01T00:00:00", 1_199_145_600_000_000_000i128),
            ("2008-01-01T00:00:00Z", 1_199_145_600_000_000_000),
            ("2008-01-01", 1_199_145_600_000_000_000),
            ("2008-01-01T00:00:00.5", 1_199_145_600_500_000_000),
            ("2008-01-01T00:00:00.123456Z", 1_199_145_600_123_456_000),
            ("1900-01-01T00:00:00", -2_208_988_800_000_000_000),
            ("2599-12-31T23:59:59", 19_880_899_199_000_000_000),
            ("0001-01-01T00:00:00", -62_135_596_800_000_000_000),
            ("2000-02-29T12:30:15", 951_827_415_000_000_000),
        ];
        for (s, ns) in cases {
            assert_eq!(parse_iso(s), Some(ns), "{s}");
            assert_eq!(Time::of(Some(s)).ns(), Some(ns));
        }
        // Left to UTCDateTime.
        for s in [
            "2008-01-01T00:00:00.1234567",
            "2008-01-01T00:00",
            "2008-01-01T00:00:00+01:00",
            " 2008-01-01T00:00:00",
            "2008-01-01t00:00:00",
            "2008-01-01T00:00:00.",
            "2008-01-01T00:00:00ZZ",
            "2008-13-01",
            "2008-02-30",
            "2100-02-29",
            "2008-01-01T24:00:00",
            "2008-01-01T00:60:00",
            "2008-01-01T00:00:60",
            "0000-01-01",
            "08-01-01",
            "2008/01/01",
            "2008-0a-01",
            "",
        ] {
            assert_eq!(parse_iso(s), None, "{s}");
            assert_eq!(Time::of(Some(s)), Time::Text(s.to_owned()));
        }
        assert_eq!(Time::of(None), Time::None);
        assert_eq!(Time::None.ns(), None);
    }

    #[test]
    fn rounding_like_python() {
        assert_eq!(round_micros(1500), 2000);
        assert_eq!(round_micros(2500), 2000);
        assert_eq!(round_micros(2501), 3000);
        assert_eq!(round_micros(2499), 2000);
        assert_eq!(round_micros(-1500), -2000);
        assert_eq!(round_micros(-2500), -2000);
        assert_eq!(round_micros(-2501), -3000);
        assert_eq!(round_micros(7000), 7000);
        assert_eq!(round_micros(i128::MAX), i128::MAX);
        assert_eq!(round_micros(i128::MIN), i128::MIN);
    }
}
