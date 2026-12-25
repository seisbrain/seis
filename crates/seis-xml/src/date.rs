//! The common ISO 8601 dates, converted exactly as ObsPy's ``UTCDateTime``
//! converts them.

use std::ops::Range;

use seis_core::time::checked_days_from_civil;

/// Nanoseconds of the years that ``UTCDateTime`` holds, 1 to 9999.
const YEARS: Range<i128> = -62_135_596_800_000_000_000..253_402_300_800_000_000_000;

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
    // UTCDateTime rejects year 0; four digits keep the year in range.
    if year < 1 {
        return None;
    }
    let mut seconds = checked_days_from_civil(year, month, day).ok()? * 86_400;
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

/// The seconds to add for UTC of a time zone, ``+hh:mm`` or ``-hh:mm``.
fn to_utc(zone: &str) -> Option<i64> {
    let z = zone.as_bytes();
    let sign = match z.first()? {
        b'+' => -1,
        b'-' => 1,
        _ => return None,
    };
    let (h, m) = (digits(z, 1, 2)?, digits(z, 4, 2)?);
    (z.len() == 6 && z[3] == b':' && h < 24 && m < 60).then_some(sign * (h * 3600 + m * 60))
}

/// ``UTCDateTime(s)._ns`` for a time of a StationXML or QuakeML file: the forms
/// of [`parse_iso`], also with a time zone (``+01:00``) or more decimals. `None`
/// for any other text, which those formats do not allow.
#[must_use]
pub fn parse_utc(s: &str) -> Option<i128> {
    let s = s.trim();
    if let Some(ns) = parse_iso(s) {
        return Some(ns);
    }
    let (clock, offset) = s
        .split_at_checked(s.len().checked_sub(6)?)
        .and_then(|(clock, zone)| Some((clock, to_utc(zone)?)))
        .unwrap_or((s.strip_suffix('Z').unwrap_or(s), 0));
    let (second, decimals) = clock.split_once('.').unwrap_or((clock, "0"));
    let plain = !decimals.is_empty() && decimals.bytes().all(|c| c.is_ascii_digit());
    if second.len() != 19 || !plain {
        return None;
    }
    // (in Python's arithmetic, `timedelta(seconds=x)`: to microseconds, halves to even)
    let x = offset as f64 + format!("0.{decimals}").parse::<f64>().ok()?;
    let micros = x.trunc() as i128 * 1_000_000 + (x.fract() * 1e6).round_ties_even() as i128;
    let ns = parse_iso(second)? + micros * 1000;
    YEARS.contains(&ns).then_some(ns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_like_utcdatetime() {
        // Values from ObsPy 1.5.2's UTCDateTime(s)._ns.
        let common = [
            ("2008-01-01T00:00:00", 1_199_145_600_000_000_000i128),
            ("2008-01-01T00:00:00Z", 1_199_145_600_000_000_000),
            ("2008-01-01", 1_199_145_600_000_000_000),
            ("2008-01-01T00:00:00.5", 1_199_145_600_500_000_000),
            ("2008-01-01T00:00:00.123456Z", 1_199_145_600_123_456_000),
            ("1900-01-01T00:00:00", -2_208_988_800_000_000_000),
            ("2599-12-31T23:59:59", 19_880_899_199_000_000_000),
            ("0001-01-01T00:00:00", -62_135_596_800_000_000_000),
            ("2000-02-29T12:30:15", 951_827_415_000_000_000),
            ("1600-02-29", -11_670_998_400_000_000_000),
        ];
        for (s, ns) in common {
            assert_eq!(parse_iso(s), Some(ns), "{s}");
            assert_eq!(parse_utc(s), Some(ns), "{s}");
        }
        // With blanks around, a time zone and more decimals.
        let further = [
            (" 2008-01-01 ", 1_199_145_600_000_000_000i128),
            ("2008-01-01T00:00:00+01:00", 1_199_142_000_000_000_000),
            ("2008-01-01T00:00:00-05:30", 1_199_165_400_000_000_000),
            ("2008-01-01T00:00:00.25+00:00", 1_199_145_600_250_000_000),
            ("2008-01-01T00:00:00.1234567", 1_199_145_600_123_457_000),
            ("2008-01-01T00:00:00.1234565Z", 1_199_145_600_123_456_000),
            ("2008-01-01T00:00:00.0000005", 1_199_145_600_000_000_000),
            ("2008-01-01T00:00:00.0000015", 1_199_145_600_000_002_000),
            (
                "2008-01-01T00:00:00.123456789012+14:00",
                1_199_095_200_123_457_000,
            ),
            ("2008-01-01T23:59:59.9999995", 1_199_232_000_000_000_000),
            ("9999-12-31T23:59:59.9999994Z", 253_402_300_799_999_999_000),
            ("1969-12-31T23:59:59.99999949-00:30", 1_799_999_999_000),
        ];
        for (s, ns) in further {
            assert_eq!(parse_iso(s), None, "{s}");
            assert_eq!(parse_utc(s), Some(ns), "{s}");
        }
        for s in [
            "2008-01-01T00:00",
            "2008-01-01T00:00+01:00",
            "2008-01-01+01:00",
            "2008-01-01T00:00:00+0100",
            "2008-01-01T00:00:00+01:00Z",
            "2008-01-01T00:00:00+24:00",
            "2008-01-01T00:00:00+01:60",
            "2008-01-01T00:00:00\u{e9}01:00",
            "2008-01-01T00:00:00,5",
            "2008-01-01t00:00:00",
            "2008-01-01 00:00:00",
            "2008-01-01T00:00:00.",
            "2008-01-01T00:00:00.1e5",
            "2008-01-01T00:00:00ZZ",
            "2008-13-01",
            "2008-02-30",
            "2008-02-30T00:00:00+01:00",
            "2100-02-29",
            "1900-02-29",
            "2008-00-01",
            "2008-01-01T24:00:00",
            "2008-01-01T00:60:00",
            "2008-01-01T00:00:60",
            "0000-01-01",
            "0001-01-01T00:00:00+01:00",
            "9999-12-31T23:59:59.9999999",
            "08-01-01",
            "2008/01/01",
            "2008-0a-01",
            "2008-001",
            "",
        ] {
            assert_eq!(parse_iso(s), None, "{s}");
            assert_eq!(parse_utc(s), None, "{s}");
        }
    }
}
