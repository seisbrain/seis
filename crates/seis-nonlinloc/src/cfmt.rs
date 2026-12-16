//! C `printf` number formats used by NonLinLoc text output.

/// C `%.{prec}e`: mantissa with `prec` decimals and an exponent of at least
/// two digits.
pub fn e(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return nonfinite(x);
    }
    let s = format!("{x:.prec$e}");
    let (mant, exp) = s.split_once('e').expect("Rust exponent format");
    let exp: i32 = exp.parse().expect("integer exponent");
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mant}e{sign}{:02}", exp.abs())
}

/// C `%.{prec}g` (default precision 6): shortest of `%e`/`%f` with
/// trailing zeros removed.
pub fn g(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return nonfinite(x);
    }
    let p = prec.max(1);
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    // Exponent after rounding to p significant digits.
    let es = format!("{x:.*e}", p - 1);
    let exp: i32 = es.split_once('e').expect("exp").1.parse().expect("int");
    if exp < -4 || exp >= p as i32 {
        let (mant, _) = es.split_once('e').expect("exp");
        let mant = trim_zeros(mant);
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        let decimals = (p as i32 - 1 - exp).max(0) as usize;
        trim_zeros(&format!("{x:.decimals$}")).to_string()
    }
}

/// C `%lg`.
pub fn lg(x: f64) -> String {
    g(x, 6)
}

fn trim_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

fn nonfinite(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x > 0.0 {
        "inf".into()
    } else {
        "-inf".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_formats() {
        assert_eq!(lg(-20.0), "-20");
        assert_eq!(lg(0.418835), "0.418835");
        assert_eq!(lg(1.16568e14), "1.16568e+14");
        assert_eq!(lg(12.39056), "12.3906");
        assert_eq!(lg(0.0000123456), "1.23456e-05");
        assert_eq!(lg(0.0001), "0.0001");
        assert_eq!(lg(123456.0), "123456");
        assert_eq!(lg(1234567.0), "1.23457e+06");
        assert_eq!(lg(0.0), "0");
        assert_eq!(lg(-0.0), "-0");
        assert_eq!(lg(f64::NAN), "nan");
        assert_eq!(lg(f64::INFINITY), "inf");
        assert_eq!(lg(f64::NEG_INFINITY), "-inf");
        assert_eq!(e(2.993856, 6), "2.993856e+00");
        assert_eq!(e(0.05, 2), "5.00e-02");
        assert_eq!(e(-1.0, 2), "-1.00e+00");
        assert_eq!(e(1.5e123, 2), "1.50e+123");
        assert_eq!(e(f64::NAN, 2), "nan");
        assert_eq!(g(99999.95, 6), "99999.9");
        assert_eq!(g(999999.5, 6), "1e+06");
    }
}
