//! The least-squares line taken out of a record or of a window, by dasrust.

use dasrust_core::kernels::level;

/// The most that rounding leaves of a line, relative to its largest sample
/// (some 1e-15 in fact).
const ROUNDING: f64 = 1e-13;

/// Takes the least-squares line out of `x`, and its mean with it. What is a
/// line, or a constant, leaves zeros, not its rounding, which a scaling to
/// unit amplitude would make a signal of.
pub fn detrend(x: &mut [f64]) {
    let largest = |x: &[f64]| x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = largest(x);
    level::detrend(x);
    if largest(x) <= ROUNDING * scale {
        x.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_leaves_zeros() {
        for n in [1, 2, 3, 7, 201, 1000, 4096, 300_001] {
            for (offset, slope) in [
                (5.0, 0.0),
                (0.1, 0.0),
                (0.0, 0.9),
                (3.0, -0.25),
                (-1e6, 0.1),
                (7.3, -1e-4),
                (1e12, 0.37),
                (-450.0, 0.003),
            ] {
                let mut x: Vec<f64> = (0..n).map(|i| offset + slope * i as f64).collect();
                let scale = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let mut left = x.clone();
                level::detrend(&mut left);
                // (far below the limit, which is not what a line just passes)
                assert!(left.iter().all(|v| v.abs() <= 2e-2 * ROUNDING * scale));
                detrend(&mut x);
                assert!(x.iter().all(|v| *v == 0.0), "{n} {offset} {slope}");
            }
        }
        detrend(&mut []);
    }

    #[test]
    fn a_signal_on_a_large_constant_stays() {
        for constant in [0.0, 1e3, 1e11, 1e12] {
            let mut x: Vec<f64> = (0..50)
                .map(|i| (f64::from(i) * 0.7).sin() + constant)
                .collect();
            detrend(&mut x);
            let largest = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!((0.9..1.1).contains(&largest), "{constant} {largest}");
        }
    }
}
