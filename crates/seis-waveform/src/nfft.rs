//! The FFT length of ``Trace.remove_response`` (ObsPy's
//! ``obspy.signal.util._npts2nfft`` with ``factorize_int`` and
//! ``next_pow_2``).

/// The largest prime factor of `x` (1 for `x <= 1`).
fn largest_prime_factor(mut x: u64) -> u64 {
    let mut largest = 1;
    let mut p = 2;
    while p <= x / p {
        while x.is_multiple_of(p) {
            largest = p;
            x /= p;
        }
        p += 1;
    }
    if x > 1 { x } else { largest }
}

/// ObsPy's ``next_pow_2``: ``2 ** ceil(log(i) / log(2))`` in floating point,
/// as ObsPy computes it.
fn next_pow_2(i: u64) -> u64 {
    let buf = ((i as f64).ln() / 2f64.ln()).ceil();
    2f64.powf(buf) as u64
}

/// ObsPy's ``_npts2nfft(npts)``: twice the (even) number of samples, moved
/// up to the next of ten even lengths whose prime factors are all below 500
/// when that length has a larger one (for more than 5000 points), else to
/// the next power of two. The result is even. `None` when it would
/// overflow.
#[must_use]
pub fn npts_to_nfft(npts: usize) -> Option<usize> {
    let even = npts.checked_add(npts & 1)?;
    let nfft = u64::try_from(even).ok()?.checked_mul(2)?;
    let good = |x: u64| largest_prime_factor(x) < 500;
    let nfft = if nfft > 5000 && !good(nfft) {
        (1..=10)
            .map(|i| nfft + 2 * i)
            .find(|&t| good(t))
            .unwrap_or_else(|| next_pow_2(nfft))
    } else {
        nfft
    };
    usize::try_from(nfft).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_obspy() {
        // obspy.signal.util._npts2nfft
        for (npts, want) in [
            (1, 4),
            (2, 4),
            (3, 8),
            (4999, 10000),
            (5000, 10000),
            (2501, 5004),
            (1_800_028, 3_600_056),
            (1_800_029, 4_194_304),
            (1_800_031, 3_600_082),
            (360_000, 720_000),
            (6000, 12000),
            (2_500_001, 5_000_006),
            (123_457, 246_924),
            (102_947, 205_896),
        ] {
            assert_eq!(npts_to_nfft(npts), Some(want), "{npts}");
        }
        assert_eq!(npts_to_nfft(0), Some(0));
        assert_eq!(npts_to_nfft(usize::MAX), None);
        assert_eq!(largest_prime_factor(1), 1);
        assert_eq!(largest_prime_factor(2 * 2 * 450_001), 450_001);
        assert_eq!(largest_prime_factor(1_800_003), 1373);
        assert_eq!(next_pow_2(5), 8);
        assert_eq!(next_pow_2(250), 256);
    }
}
