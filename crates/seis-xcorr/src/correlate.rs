//! Normalized cross-correlation of a template with a longer segment, and
//! the subsample position of its peak.
//!
//! [`normalized`] gives, for every placement `m` of the template inside the
//! segment, Pearson's correlation coefficient of the template and the
//! equally long piece `segment[m..m + n]`, each demeaned (ObsPy's
//! ``correlate_template(segment, template, mode="valid",
//! normalize="full", demean=True)``). The numerator is summed directly
//! for short windows and through real FFTs for long ones ([`Method`]);
//! the window sums of the denominator are direct sums, or prefix sums
//! with the FFT.
//!
//! [`peak`] finds the largest coefficient and [`interpolate`] refines its
//! position between samples by fitting a cosine to the peak and its two
//! neighbours.

use std::collections::HashMap;
use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// A template or segment is flat when its demeaned energy is at most this
/// fraction of its raw energy (a constant up to rounding).
pub const FLAT: f64 = 1e-20;

/// A window of the segment whose demeaned energy is at most this fraction
/// of the whole demeaned segment's counts as silent: its coefficient is 0.
/// It bounds the dynamic range at 100 dB in amplitude, beyond which the
/// FFT's numerator and the prefix sums lose their digits.
pub const QUIET: f64 = 1e-10;

/// Work (template samples times placements) from which [`Method::Auto`]
/// uses the FFT.
pub const FFT_WORK: usize = 1 << 15;

/// How the numerator is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Direct sums for short windows, the FFT from [`FFT_WORK`].
    Auto,
    /// Direct sums.
    Direct,
    /// Real FFTs.
    Fft,
}

impl Method {
    /// Whether a template of `n` samples placed at `lags` positions uses
    /// the FFT.
    #[must_use]
    pub fn fft(self, n: usize, lags: usize) -> bool {
        match self {
            Self::Auto => lags > 1 && n.saturating_mul(lags) >= FFT_WORK,
            Self::Direct => false,
            Self::Fft => true,
        }
    }
}

/// The forward and inverse real FFTs of one length.
#[derive(Clone)]
pub struct Plan {
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

/// FFT plans by length, made before the parallel work and shared by every
/// thread.
#[derive(Clone, Default)]
pub struct Plans(HashMap<usize, Plan>);

impl Plans {
    /// Plans for segments of the lengths `lengths` (each planned once, at
    /// its [`fft_len`]).
    pub fn new(lengths: impl IntoIterator<Item = usize>) -> Self {
        let mut planner = RealFftPlanner::<f64>::new();
        let mut plans = HashMap::new();
        for len in lengths {
            let size = fft_len(len);
            plans.entry(size).or_insert_with(|| Plan {
                forward: planner.plan_fft_forward(size),
                inverse: planner.plan_fft_inverse(size),
            });
        }
        Self(plans)
    }

    /// Adds the plan for segments of `len` samples if missing (for work
    /// whose lengths are known only as it goes, with one `Plans` per
    /// thread).
    pub fn insert(&mut self, len: usize) {
        let size = fft_len(len);
        self.0.entry(size).or_insert_with(|| {
            let mut planner = RealFftPlanner::<f64>::new();
            Plan {
                forward: planner.plan_fft_forward(size),
                inverse: planner.plan_fft_inverse(size),
            }
        });
    }

    fn get(&self, size: usize) -> &Plan {
        // Every length reaching the FFT was planned (an internal invariant).
        &self.0[&size]
    }
}

/// The smallest `2^a 3^b 5^c` at or above `len` (at least 2).
#[must_use]
pub fn fft_len(len: usize) -> usize {
    let mut best = len.max(2).next_power_of_two();
    let mut p5 = 1usize;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let mut n = p35;
            while n < len {
                n *= 2;
            }
            best = best.min(n.max(2));
            p35 *= 3;
        }
        p5 *= 5;
    }
    best
}

/// Buffers of one thread, reused from call to call.
#[derive(Default)]
pub struct Workspace {
    template: Vec<f64>,
    segment: Vec<f64>,
    numerator: Vec<f64>,
    real: Vec<f64>,
    spectrum_t: Vec<Complex<f64>>,
    spectrum_s: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    sums: Vec<f64>,
    squares: Vec<f64>,
}

/// The template or the segment of [`normalized`] is flat (a constant), so
/// no coefficient is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Flat;

/// Mean of `x`, corrected once for rounding (so a constant gives itself
/// to the last bit or close).
fn mean(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    m + x.iter().map(|v| v - m).sum::<f64>() / n
}

/// `x` scaled to a peak of 1 and demeaned, into `out`; returns the sums
/// of squares of `out` and of the scaled `x`, both (0, 0) when `x` is all
/// zeros or not finite. The coefficient does not depend on the scale, and
/// scaling keeps sums of squares of huge or tiny samples from overflowing
/// or underflowing.
fn demean_into(x: &[f64], out: &mut Vec<f64>) -> (f64, f64) {
    let peak = x.iter().fold(0.0_f64, |p, v| p.max(v.abs()));
    if !(peak > 0.0 && peak.is_finite()) {
        return (0.0, 0.0);
    }
    out.clear();
    out.extend(x.iter().map(|v| v / peak));
    let raw = out.iter().map(|v| v * v).sum();
    let m = mean(out);
    out.iter_mut().for_each(|v| *v -= m);
    (out.iter().map(|v| v * v).sum(), raw)
}

/// The normalized cross-correlation of `template` (`n` samples) with
/// every piece `segment[m..m + n]`, `m = 0..=segment.len() - n`, into
/// `out` (replaced): Pearson's coefficient of the two, each demeaned,
/// clamped to [-1, 1]; 0 for a piece whose demeaned energy is at most
/// [`QUIET`] times the whole demeaned segment's. `Err(Flat)` when the
/// template or the segment is a constant ([`FLAT`]). `plans` holds the
/// FFT plan of `segment.len()` when `method` uses it.
///
/// # Panics
///
/// If the template is empty or longer than the segment, or the FFT is
/// used for a length `plans` does not hold (internal invariants).
pub fn normalized(
    template: &[f64],
    segment: &[f64],
    method: Method,
    plans: &Plans,
    ws: &mut Workspace,
    out: &mut Vec<f64>,
) -> Result<(), Flat> {
    let n = template.len();
    assert!(
        n >= 1 && segment.len() >= n,
        "template of 1..=segment samples"
    );
    let lags = segment.len() - n + 1;
    let (t2, t_raw) = demean_into(template, &mut ws.template);
    let (s2, s_raw) = demean_into(segment, &mut ws.segment);
    if t2 <= FLAT * t_raw || s2 <= FLAT * s_raw {
        return Err(Flat);
    }
    let (t, s) = (&ws.template, &ws.segment);
    out.clear();
    let quiet = QUIET * s2;
    let nf = n as f64;
    let coefficient = |num: f64, sum: f64, sq: f64| {
        let d = sq - sum * sum / nf;
        if d <= quiet {
            0.0
        } else {
            (num / (t2 * d).sqrt()).clamp(-1.0, 1.0)
        }
    };
    if method.fft(n, lags) {
        numerator_fft(plans, ws);
        prefix(&ws.segment, &mut ws.sums, |v| v);
        prefix(&ws.segment, &mut ws.squares, |v| v * v);
        let (num, p, q) = (&ws.numerator, &ws.sums, &ws.squares);
        out.extend((0..lags).map(|m| coefficient(num[m], p[m + n] - p[m], q[m + n] - q[m])));
    } else {
        // Groups of lags while they fit: 16, then 4, then single lags.
        let mut m = 0;
        lag_groups::<16>(t, s, lags, &mut m, out, &coefficient);
        lag_groups::<4>(t, s, lags, &mut m, out, &coefficient);
        lag_groups::<1>(t, s, lags, &mut m, out, &coefficient);
    }
    Ok(())
}

/// Appends the coefficients of the lags from `*m` on, `L` at a time
/// ([`window_sums`]) while `L` of the `lags` remain, advancing `*m`.
fn lag_groups<const L: usize>(
    t: &[f64],
    s: &[f64],
    lags: usize,
    m: &mut usize,
    out: &mut Vec<f64>,
    coefficient: &impl Fn(f64, f64, f64) -> f64,
) {
    while *m + L <= lags {
        let (num, sum, sq) = window_sums::<L>(t, &s[*m..*m + t.len() + L - 1]);
        out.extend((0..L).map(|j| coefficient(num[j], sum[j], sq[j])));
        *m += L;
    }
}

/// For each lag `j < L`: the sums over `k` of `t[k] w[j + k]`, `w[j + k]`
/// and `w[j + k]²` (`w` has `t.len() + L - 1` samples), each added up in
/// the order of `k` from Rust's empty float sum, exactly as
/// `Iterator::sum` adds it up: the lags in lanes, which the compiler
/// vectorizes, and not one long chain of dependent additions per lag.
fn window_sums<const L: usize>(t: &[f64], w: &[f64]) -> ([f64; L], [f64; L], [f64; L]) {
    let zero: f64 = std::iter::empty::<f64>().sum();
    let (mut num, mut sum, mut sq) = ([zero; L], [zero; L], [zero; L]);
    for (k, &tk) in t.iter().enumerate() {
        let x: &[f64; L] = w[k..k + L].try_into().expect("L samples");
        for j in 0..L {
            num[j] += tk * x[j];
            sum[j] += x[j];
            sq[j] += x[j] * x[j];
        }
    }
    (num, sum, sq)
}

/// Prefix sums of `f(x)`: `out[k]` is the sum of the first `k` values.
fn prefix(x: &[f64], out: &mut Vec<f64>, f: impl Fn(f64) -> f64) {
    out.clear();
    out.push(0.0);
    let mut acc = 0.0;
    out.extend(x.iter().map(|&v| {
        acc += f(v);
        acc
    }));
}

/// `ws.numerator[m] = sum_k t[k] s[m + k]` for `m = 0..=s.len() - t.len()`
/// (`t`, `s`: the demeaned template and segment of `ws`), by real FFTs of
/// the zero-padded `t` and `s`: no product wraps around, since the FFT is
/// at least `s.len()` long.
fn numerator_fft(plans: &Plans, ws: &mut Workspace) {
    let (t, s) = (&ws.template, &ws.segment);
    let size = fft_len(s.len());
    let plan = plans.get(size);
    let half = size / 2 + 1;
    let scratch = plan
        .forward
        .get_scratch_len()
        .max(plan.inverse.get_scratch_len());
    ws.scratch.resize(scratch, Complex::default());
    ws.spectrum_t.resize(half, Complex::default());
    ws.spectrum_s.resize(half, Complex::default());
    for (x, spectrum) in [(t, &mut ws.spectrum_t), (s, &mut ws.spectrum_s)] {
        ws.real.clear();
        ws.real.extend_from_slice(x);
        ws.real.resize(size, 0.0);
        let r = plan
            .forward
            .process_with_scratch(&mut ws.real, spectrum, &mut ws.scratch);
        assert!(r.is_ok(), "buffer lengths match the plan");
    }
    for (a, b) in ws.spectrum_s.iter_mut().zip(&ws.spectrum_t) {
        *a *= b.conj();
    }
    // Real by symmetry at DC and Nyquist; rounding must not say otherwise.
    ws.spectrum_s[0].im = 0.0;
    if size.is_multiple_of(2) {
        ws.spectrum_s[half - 1].im = 0.0;
    }
    ws.real.resize(size, 0.0);
    let r = plan
        .inverse
        .process_with_scratch(&mut ws.spectrum_s, &mut ws.real, &mut ws.scratch);
    assert!(r.is_ok(), "buffer lengths match the plan");
    let scale = 1.0 / size as f64;
    let lags = s.len() - t.len() + 1;
    ws.numerator.clear();
    ws.numerator
        .extend(ws.real[..lags].iter().map(|v| v * scale));
}

/// The peak of a correlation function: its sample, and whether it is the
/// negative extreme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeakIndex {
    /// The sample of the extreme (the first on ties).
    pub index: usize,
    /// Whether it is the most negative value, larger in size than the
    /// largest (only with `allow_negative`).
    pub negative: bool,
}

/// The largest value of `cc` (non-empty), or with `allow_negative` the
/// value largest in size, the positive one on a tie; the first sample on
/// ties.
#[must_use]
pub fn peak(cc: &[f64], allow_negative: bool) -> PeakIndex {
    let (mut hi, mut lo) = (0, 0);
    for (k, &v) in cc.iter().enumerate() {
        if v > cc[hi] {
            hi = k;
        }
        if v < cc[lo] {
            lo = k;
        }
    }
    if allow_negative && -cc[lo] > cc[hi] {
        PeakIndex {
            index: lo,
            negative: true,
        }
    } else {
        PeakIndex {
            index: hi,
            negative: false,
        }
    }
}

/// The offset (samples, from the middle sample) and the value of the
/// maximum of a peak sampled as `ym`, `y0`, `yp` (`y0` the largest).
///
/// A cosine `A cos(w x + p)` through the three samples (Céspedes et al.,
/// 1995, Ultrasonic Imaging 17, 142-171): `cos w = (ym + yp) / (2 y0)`,
/// `tan p = (ym - yp) / (2 y0 sin w)`, the peak at `-p / w` with the
/// value `y0 / cos p`. The correlation function of band-limited signals is
/// a cosine near its peak, where a parabola, exact only for a parabola,
/// pulls the estimate towards the middle sample (by up to 0.1 sample at 4
/// samples per period). Where no cosine fits (`y0 <= 0`, or
/// `(ym + yp) / (2 y0)` not strictly inside (-1, 1): a flat or aliased
/// peak), the vertex of the parabola through the samples, or the middle
/// sample when the samples are not concave. The offset is within
/// [-0.5, 0.5].
#[must_use]
pub fn interpolate(ym: f64, y0: f64, yp: f64) -> (f64, f64) {
    let r = (ym + yp) / (2.0 * y0);
    if y0 > 0.0 && r > -1.0 && r < 1.0 {
        let w = r.acos();
        let p = (ym - yp).atan2(2.0 * y0 * w.sin());
        return ((-p / w).clamp(-0.5, 0.5), y0 / p.cos());
    }
    let curvature = ym - 2.0 * y0 + yp;
    if curvature < 0.0 {
        let d = (0.5 * (ym - yp) / curvature).clamp(-0.5, 0.5);
        return (d, y0 - 0.25 * (ym - yp) * d);
    }
    (0.0, y0)
}

/// The vertex offset and value of the parabola through `ym`, `y0`, `yp`
/// (the alternative [`interpolate`] is compared with in the tests); the
/// middle sample when they are not concave.
#[must_use]
pub fn parabolic(ym: f64, y0: f64, yp: f64) -> (f64, f64) {
    let curvature = ym - 2.0 * y0 + yp;
    if curvature < 0.0 {
        let d = 0.5 * (ym - yp) / curvature;
        return (d, y0 - 0.25 * (ym - yp) * d);
    }
    (0.0, y0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    fn run(t: &[f64], s: &[f64], method: Method) -> Result<Vec<f64>, Flat> {
        let plans = Plans::new([s.len()]);
        let mut out = Vec::new();
        normalized(t, s, method, &plans, &mut Workspace::default(), &mut out).map(|()| out)
    }

    /// Pearson's coefficient computed the textbook way.
    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va * vb).sqrt()
    }

    /// The sums of each lag of [`normalized`]'s direct method, one lag at
    /// a time with `Iterator::sum` (as before the lags were grouped).
    fn sums_one_by_one(t: &[f64], s: &[f64]) -> Vec<[f64; 3]> {
        (0..=s.len() - t.len())
            .map(|m| {
                let w = &s[m..m + t.len()];
                let num: f64 = t.iter().zip(w).map(|(a, b)| a * b).sum();
                let sum: f64 = w.iter().sum();
                let sq: f64 = w.iter().map(|v| v * v).sum();
                [num, sum, sq]
            })
            .collect()
    }

    #[test]
    fn grouped_lags_add_up_exactly_as_one_by_one() {
        // Every mix of group sizes (16, 4, 1), and signed zeros.
        for (n, lags) in [(1, 1), (3, 5), (7, 16), (5, 21), (30, 37), (300, 101)] {
            let t = wiggle(n, 1);
            let mut s = wiggle(n + lags - 1, 2);
            s[0] = -0.0;
            let want = sums_one_by_one(&t, &s);
            let got = std::cell::RefCell::new(Vec::new());
            let record = |num: f64, sum: f64, sq: f64| {
                got.borrow_mut().push([num, sum, sq]);
                0.0
            };
            let (mut m, mut out) = (0, Vec::new());
            lag_groups::<16>(&t, &s, lags, &mut m, &mut out, &record);
            lag_groups::<4>(&t, &s, lags, &mut m, &mut out, &record);
            lag_groups::<1>(&t, &s, lags, &mut m, &mut out, &record);
            assert_eq!((m, out.len()), (lags, lags));
            let bits = |v: &[[f64; 3]]| -> Vec<[u64; 3]> {
                v.iter().map(|x| x.map(f64::to_bits)).collect()
            };
            assert_eq!(bits(&got.borrow()), bits(&want), "{n} {lags}");
        }
        let zeros = window_sums::<4>(&[-0.0, -0.0], &[-0.0; 5]);
        let one_by_one: f64 = [-0.0, -0.0].iter().sum();
        assert_eq!(zeros.1.map(f64::to_bits), [one_by_one.to_bits(); 4]);
    }

    fn wiggle(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn matches_pearson_both_ways() {
        let s = wiggle(140, 3);
        let t: Vec<f64> = s[30..70].iter().map(|v| 3.0 * v + 7.0).collect();
        for method in [Method::Direct, Method::Fft, Method::Auto] {
            let cc = run(&t, &s, method).unwrap();
            assert_eq!(cc.len(), 101);
            for (m, &c) in cc.iter().enumerate() {
                assert_relative_eq!(c, pearson(&t, &s[m..m + 40]), epsilon = 1e-12);
            }
            assert_relative_eq!(cc[30], 1.0, epsilon = 1e-12);
            assert_eq!(peak(&cc, false).index, 30);
        }
    }

    #[test]
    fn fft_lengths_are_smooth_and_long_enough() {
        assert_eq!(fft_len(0), 2);
        assert_eq!(fft_len(1), 2);
        assert_eq!(fft_len(7), 8);
        assert_eq!(fft_len(11), 12);
        assert_eq!(fft_len(97), 100);
        assert_eq!(fft_len(1025), 1080);
        for len in 1..3000 {
            let n = fft_len(len);
            assert!(n >= len);
            let mut m = n;
            for p in [2, 3, 5] {
                while m.is_multiple_of(p) {
                    m /= p;
                }
            }
            assert_eq!(m, 1, "{n}");
        }
        // An odd FFT length (no Nyquist bin) gives the same coefficients.
        let s = wiggle(75, 9);
        let t = s[10..20].to_vec();
        assert_eq!(fft_len(75), 75);
        let (d, f) = (run(&t, &s, Method::Direct), run(&t, &s, Method::Fft));
        for (a, b) in d.unwrap().iter().zip(f.unwrap()) {
            assert_relative_eq!(*a, b, epsilon = 1e-12);
        }
    }

    #[test]
    fn auto_switches_on_work() {
        assert!(!Method::Auto.fft(1000, 1));
        assert!(!Method::Auto.fft(100, 100));
        assert!(Method::Auto.fft(1 << 10, 32));
        assert!(Method::Fft.fft(1, 1));
        assert!(!Method::Direct.fft(1 << 20, 1 << 20));
    }

    #[test]
    fn flat_and_quiet_windows() {
        let s = wiggle(50, 1);
        assert_eq!(run(&[2.0; 10], &s, Method::Direct), Err(Flat));
        assert_eq!(run(&[0.0; 10], &s, Method::Direct), Err(Flat));
        assert_eq!(run(&s[..10], &[5.0; 50], Method::Fft), Err(Flat));
        // A long silent stretch: its pieces give 0, not noise.
        let mut s = vec![0.0; 60];
        s[40..].copy_from_slice(&wiggle(20, 2));
        let t = s[40..50].to_vec();
        for method in [Method::Direct, Method::Fft] {
            let cc = run(&t, &s, method).unwrap();
            assert!(cc[..25].iter().all(|&c| c == 0.0), "{method:?}");
            assert_relative_eq!(cc[40], 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn huge_and_tiny_amplitudes() {
        // Sums of squares of 1e200 overflow and of 1e-200 underflow; the
        // coefficients do not depend on the scale (found by fuzzing).
        let s = wiggle(50, 1);
        let t = s[10..20].to_vec();
        for method in [Method::Direct, Method::Fft] {
            let unit = run(&t, &s, method).unwrap();
            for scale in [1e200, 1e-200, f64::MAX] {
                let ss: Vec<f64> = s.iter().map(|v| v * scale).collect();
                let ts: Vec<f64> = t.iter().map(|v| v * scale).collect();
                let cc = run(&ts, &ss, method).unwrap();
                for (a, b) in cc.iter().zip(&unit) {
                    assert_relative_eq!(*a, *b, epsilon = 1e-12);
                }
            }
            let mut bad = s.clone();
            bad[3] = f64::INFINITY;
            assert_eq!(run(&t, &bad, method), Err(Flat));
        }
    }

    #[test]
    fn peaks() {
        assert_eq!(
            peak(&[0.1, 0.5, 0.5, -0.2], false),
            PeakIndex {
                index: 1,
                negative: false
            }
        );
        assert_eq!(peak(&[0.1, 0.5, -0.9], false).index, 1);
        assert_eq!(
            peak(&[0.1, 0.5, -0.9], true),
            PeakIndex {
                index: 2,
                negative: true
            }
        );
        // A tie in size goes to the positive peak.
        assert!(!peak(&[0.5, -0.5], true).negative);
    }

    #[test]
    fn interpolation_of_a_cosine_is_exact() {
        for &w in &[0.2, 0.7, 1.5, 2.5] {
            for &d in &[-0.5, -0.31, 0.0, 0.12, 0.49] {
                let y = |x: f64| 0.8 * (w * (x - d)).cos();
                let (got, value) = interpolate(y(-1.0), y(0.0), y(1.0));
                assert_relative_eq!(got, d, epsilon = 1e-12);
                assert_relative_eq!(value, 0.8, epsilon = 1e-12);
                // The parabola is biased towards the middle sample.
                let (p, _) = parabolic(y(-1.0), y(0.0), y(1.0));
                if d.abs() > 0.1 && d.abs() < 0.4 && w > 1.0 {
                    assert!(p.abs() < d.abs() - 0.01, "w {w} d {d} p {p}");
                }
            }
        }
    }

    #[test]
    fn interpolation_fallbacks() {
        // Aliased (ym + yp < -2 y0): the parabola's vertex.
        let (d, v) = interpolate(-1.0, 0.4, -0.8);
        assert_eq!((d, v), parabolic(-1.0, 0.4, -0.8));
        assert!(d.abs() <= 0.5);
        assert_relative_eq!(d, 0.1 / 2.6, epsilon = 1e-12);
        // Non-positive middle sample: the parabola.
        assert_eq!(interpolate(-0.6, -0.1, -0.3), parabolic(-0.6, -0.1, -0.3));
        // Flat: the middle sample.
        assert_eq!(interpolate(0.5, 0.5, 0.5), (0.0, 0.5));
        assert_eq!(parabolic(0.5, 0.5, 0.5), (0.0, 0.5));
        assert_eq!(interpolate(0.0, 0.0, 0.0), (0.0, 0.0));
    }

    proptest! {
        #[test]
        fn direct_and_fft_agree(
            data in prop::collection::vec(-1e3..1e3f64, 2..300),
            start in 0usize..300,
            len in 1usize..100,
            offset in -1e6..1e6f64,
        ) {
            let s: Vec<f64> = data.iter().map(|v| v + offset).collect();
            let start = start % s.len();
            let len = len.min(s.len() - start);
            let t = s[start..start + len].to_vec();
            let (d, f) = (run(&t, &s, Method::Direct), run(&t, &s, Method::Fft));
            prop_assert_eq!(d.is_ok(), f.is_ok());
            if let (Ok(d), Ok(f)) = (d, f) {
                prop_assert_eq!(d.len(), f.len());
                for (a, b) in d.iter().zip(&f) {
                    prop_assert!((a - b).abs() <= 1e-6, "{} {}", a, b);
                    prop_assert!(a.abs() <= 1.0 && b.abs() <= 1.0);
                }
            }
        }

        #[test]
        fn interpolated_offsets_stay_within_half_a_sample(
            ym in -1.0..1.0f64, y0 in -1.0..1.0f64, yp in -1.0..1.0f64,
        ) {
            prop_assume!(y0 >= ym && y0 >= yp);
            let (d, v) = interpolate(ym, y0, yp);
            prop_assert!((-0.5..=0.5).contains(&d));
            prop_assert!(v.is_finite() && v >= y0 - 1e-12);
        }
    }
}
