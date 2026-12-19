//! The common ISO 8601 dates, converted exactly as ObsPy's ``UTCDateTime``
//! converts them.

use seis_core::time::checked_days_from_civil;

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
