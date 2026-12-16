//! Lengths in messages. The program crates compute in the original
//! programs' km and km/s; seis's API is in SI base units, so a message that
//! shows a user a length or speed they gave (or get) through it states the
//! value in m or m/s with [`in_m`]. Values read from a program's file stay
//! in the file's units, and the message says so.

/// Metres per kilometre.
pub const M_PER_KM: f64 = 1000.0;

/// Metres of `km` kilometres (also m/s of km/s) for a message, rounded to
/// the millimetre so that a computed 0.1 + 0.2 km shows as 300, not as
/// 300.00000000000006.
/// Values beyond 1e9 km and non-finite values are converted unrounded;
/// -0 shows as 0.
pub fn in_m(km: f64) -> f64 {
    let mm = km * 1e6;
    if mm.abs() < 1e15 {
        mm.round() / 1e3 + 0.0
    } else {
        km * M_PER_KM
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metres_for_messages() {
        assert_eq!(format!("{}", (0.1 + 0.2) * M_PER_KM), "300.00000000000006");
        assert_eq!(format!("{}", in_m(0.1 + 0.2)), "300");
        assert_eq!(format!("{}", in_m(-0.4)), "-400");
        assert_eq!(format!("{}", in_m(1e-6)), "0.001");
        assert_eq!(format!("{}", in_m(-0.0)), "0");
        assert_eq!(format!("{}", in_m(-1e-9)), "0");
        assert_eq!(format!("{}", in_m(1.2345678)), "1234.568");
        assert_eq!(in_m(1e10), 1e13);
        assert!(in_m(f64::NAN).is_nan());
        assert_eq!(in_m(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }
}
