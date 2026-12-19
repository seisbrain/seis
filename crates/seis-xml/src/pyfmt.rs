//! Python's text of values as ObsPy's QuakeML and StationXML writers write
//! them (``"%s" % value``): ``repr()`` of a float, and ``str()`` of a
//! ``UTCDateTime``.

use seis_core::time::civil_from_days;

/// Python's ``repr(x)`` (and ``str(x)``) of a float: the shortest digits
/// that read back as `x`, in fixed notation for decimal exponents from -4
/// to 15 (with ``.0`` for integers), else as ``1.5e+16``, ``1e-05``.
#[must_use]
pub fn repr_f64(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_owned();
    }
    // (Rust's `{:e}` writes the shortest digits that round-trip; of those,
    // Python takes the correctly rounded ones, halves to even, which
    // Rust's exact formatting gives: `2**-25` is ``...5312e-08``.)
    let shortest = format!("{x:e}");
    let n = shortest
        .split_once('e')
        .expect("an exponent")
        .0
        .chars()
        .filter(char::is_ascii_digit)
        .count();
    let rounded = format!("{x:.prec$e}", prec = n - 1);
    let s = if rounded.parse::<f64>() == Ok(x) {
        rounded
    } else {
        shortest
    };
    let (mantissa, exp) = s.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::from(sign);
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = usize::try_from(exp).expect("a small exponent") + 1;
            if digits.len() <= int_len {
                out.push_str(&digits);
                out.extend(std::iter::repeat_n('0', int_len - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        } else {
            out.push_str("0.");
            let zeros = usize::try_from(-exp - 1).expect("a small exponent");
            out.extend(std::iter::repeat_n('0', zeros));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.unsigned_abs()));
    }
    out
}

/// Python's ``round(n, -k)`` for an integer (halves to even).
fn round_int(n: i128, k: u32) -> i128 {
    if k == 0 {
        return n;
    }
    let unit = 10i128.pow(k);
    let q = n.div_euclid(unit);
    let r = n.rem_euclid(unit);
    let q = match (2 * r).cmp(&unit) {
        std::cmp::Ordering::Greater => q + 1,
        std::cmp::Ordering::Less => q,
        std::cmp::Ordering::Equal => q + (q & 1),
    };
    q * unit
}

/// ``str(UTCDateTime(ns=ns, precision=precision))``: ISO 8601 with
/// `precision` decimals (at most 9) and ``Z``; None for a year outside 1 to
/// 9999 (where Python's ``datetime`` fails).
#[must_use]
pub fn utc_str(ns: i128, precision: u8) -> Option<String> {
    let p = u32::from(precision.min(9));
    let rounded = round_int(ns, 9 - p);
    let secs = rounded.div_euclid(1_000_000_000);
    let frac = rounded.rem_euclid(1_000_000_000);
    let days = i64::try_from(secs.div_euclid(86_400)).ok()?;
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    if !(1..=9999).contains(&y) {
        return None;
    }
    let mut out = format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}",
        sod / 3600,
        sod / 60 % 60,
        sod % 60
    );
    if p > 0 {
        let f = format!("{frac:09}");
        out.push('.');
        out.push_str(&f[..p as usize]);
    }
    out.push('Z');
    Some(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn halves_round_to_even_as_python() {
        // repr(2**-25) and repr(2**-26) in Python.
        assert_eq!(super::repr_f64(2f64.powi(-25)), "2.9802322387695312e-08");
        assert_eq!(super::repr_f64(2f64.powi(-26)), "1.4901161193847656e-08");
    }

    use super::*;

    #[test]
    fn floats_as_python() {
        let cases = [
            (1.0, "1.0"),
            (-1.5, "-1.5"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1.5e-5, "1.5e-05"),
            (1e16, "1e+16"),
            (1.2345e16, "1.2345e+16"),
            (1e15, "1000000000000000.0"),
            (123456.789, "123456.789"),
            (6960.0, "6960.0"),
            (0.1283, "0.1283"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (2.5e-5, "2.5e-05"),
            (1.0 / 3.0, "0.3333333333333333"),
        ];
        for (x, s) in cases {
            assert_eq!(repr_f64(x), s, "{x}");
        }
    }

    #[test]
    fn times_as_obspy() {
        let ns = 1_577_836_800_123_456_789i128; // 2020-01-01T00:00:00.123456789
        assert_eq!(utc_str(ns, 6).unwrap(), "2020-01-01T00:00:00.123457Z");
        assert_eq!(utc_str(ns, 9).unwrap(), "2020-01-01T00:00:00.123456789Z");
        assert_eq!(utc_str(ns, 12).unwrap(), "2020-01-01T00:00:00.123456789Z");
        assert_eq!(utc_str(ns, 0).unwrap(), "2020-01-01T00:00:00Z");
        assert_eq!(utc_str(ns, 2).unwrap(), "2020-01-01T00:00:00.12Z");
        // Halves to even.
        assert_eq!(utc_str(1500, 6).unwrap(), "1970-01-01T00:00:00.000002Z");
        assert_eq!(utc_str(2500, 6).unwrap(), "1970-01-01T00:00:00.000002Z");
        assert_eq!(utc_str(-1, 6).unwrap(), "1970-01-01T00:00:00.000000Z");
        assert_eq!(
            utc_str(-1_000_000_000, 3).unwrap(),
            "1969-12-31T23:59:59.000Z"
        );
        assert_eq!(
            utc_str(-62_135_596_800_000_000_000, 6).unwrap(),
            "0001-01-01T00:00:00.000000Z"
        );
        assert!(utc_str(-62_135_596_800_000_000_001 - 1_000_000_000, 6).is_none());
        assert!(utc_str(i128::MAX / 2, 6).is_none());
    }
}
