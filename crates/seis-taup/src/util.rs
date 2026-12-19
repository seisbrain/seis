//! Text of numbers as Python prints them.

/// Python's `repr` of a float: the shortest text that reads back as
/// the same value, with `.0` on whole numbers (as TauP's purist names
/// print depths).
pub(crate) fn py_float(v: f64) -> String {
    if v.is_finite() && v == v.trunc() && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_like_python() {
        assert_eq!(py_float(410.0), "410.0");
        assert_eq!(py_float(0.0), "0.0");
        assert_eq!(py_float(35.5), "35.5");
        assert_eq!(py_float(0.1), "0.1");
    }
}
