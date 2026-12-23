//! Local magnitude ML: the Wood-Anderson simulation of ground motion and
//! the Richter-type magnitude of its peak amplitude.
//!
//! The Wood-Anderson seismometer has the poles and zeros of ObsPy's
//! ``obspy.signal.invsim.WOODANDERSON`` (poles `-6.283 ± 4.7124i` rad/s,
//! a period of 0.8 s and damping 0.8; static magnification 2080, measured
//! by Uhrhammer & Collins, 1990; IASPEI, 2013, Table 1, gives damping 0.7
//! with poles `-5.49779 ± 5.60886i`), simulated as
//! ObsPy's ``simulate_seismometer`` does without its taper and demeaning
//! (the caller's choices): the trace, zero-padded to ObsPy's FFT length,
//! times the response in the frequency domain.
//!
//! `ML = log10(A) + a log10(r / 100) + b (r - 100) + c`, with `A` the peak
//! Wood-Anderson amplitude in mm and `r` the hypocentral distance in km
//! (the formula's units; the functions take metres): Hutton & Boore
//! (1987) `(1.110, 0.00189, 3.0)` for southern California, Bakun & Joyner
//! (1984) `(1.0, 0.00301, 3.0)` for central California (ObsPy's
//! ``estimate_magnitude`` and SourceSpec's default). The IASPEI (2013)
//! standard, `ML = log10(A) + 1.11 log10(r) + 0.00189 r - 2.09`, takes `A`
//! in nm on a Wood-Anderson of static magnification 1: the amplitude of
//! the simulation divided by [`WOOD_ANDERSON_GAIN`]. With the 2080 of the
//! simulation it is Hutton & Boore's formula to within 0.001 (IASPEI's
//! constant is Hutton & Boore's at a magnification of 2080, not the
//! nominal 2800).

use seis_check::{check_size, require_len};
use std::f64::consts::PI;

use ndarray::ArrayView1;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::error::{Result, SourceError};
use crate::peaks::{check_rows, peak_in};
use crate::spectrum::{MAX_ROWS, Motion};

/// Poles of the Wood-Anderson seismometer (rad/s), ObsPy's (-6.283 is
/// ObsPy's rounded value, not 2π).
#[allow(clippy::approx_constant)]
pub const WOOD_ANDERSON_POLES: [(f64, f64); 2] = [(-6.283, 4.7124), (-6.283, -4.7124)];
/// Static magnification of the Wood-Anderson seismometer, ObsPy's: the
/// measured 2080 of Uhrhammer & Collins (1990), as IASPEI (2013) assumes,
/// not the manufacturer's nominal 2800.
pub const WOOD_ANDERSON_GAIN: f64 = 2080.0;

/// Default length of the amplitude window (s) of the catalog layer, from
/// the S pick less the signal pre-time.
pub const ML_WINDOW_LENGTH: f64 = 15.0;

/// The largest trace (samples) of [`wood_anderson`].
pub const MAX_SAMPLES: usize = 1 << 28;

/// Status codes of a local magnitude (0 is success).
pub const STATUS: [(i64, &str); 4] = [
    (0, "magnitude computed"),
    (
        1,
        "window reversed or more than a quarter outside its trace",
    ),
    (2, "non-finite samples in the window"),
    (3, "invalid distance or zero amplitude"),
];

/// The distance correction `-log10 A0` of the magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceCorrection {
    /// Hutton & Boore (1987), southern California.
    HuttonBoore1987,
    /// Bakun & Joyner (1984), central California.
    BakunJoyner1984,
    /// The IASPEI (2013) standard (Hutton & Boore's curve for ground
    /// displacement at a Wood-Anderson magnification of 1).
    Iaspei2013,
}

/// Local magnitude of a peak Wood-Anderson amplitude `amplitude` (m, at the
/// magnification [`WOOD_ANDERSON_GAIN`] of [`wood_anderson`]) at
/// hypocentral distance `distance` (m); NaN where either is not positive.
#[must_use]
pub fn local_magnitude(amplitude: f64, distance: f64, correction: DistanceCorrection) -> f64 {
    if !(amplitude > 0.0 && distance > 0.0) {
        return f64::NAN;
    }
    let r = distance / 1000.0;
    let (a, b, c) = match correction {
        DistanceCorrection::HuttonBoore1987 => (1.110, 0.00189, 3.0),
        DistanceCorrection::BakunJoyner1984 => (1.0, 0.00301, 3.0),
        DistanceCorrection::Iaspei2013 => {
            // IASPEI (2013), eq. 1: A in nm at a magnification of 1.
            let nm = amplitude * 1e9 / WOOD_ANDERSON_GAIN;
            return nm.log10() + 1.11 * r.log10() + 0.00189 * r - 2.09;
        }
    };
    (amplitude * 1000.0).log10() + a * (r / 100.0).log10() + b * (r - 100.0) + c
}

/// The Wood-Anderson response to `motion` at frequency `f` (Hz): the
/// poles over `(iω)^k`, `k` the number of zeros (2 for displacement, 1 for
/// velocity, 0 for acceleration), times the magnification.
#[must_use]
pub fn wood_anderson_response(f: f64, motion: Motion) -> Complex<f64> {
    let jw = Complex::new(0.0, 2.0 * PI * f);
    let mut h = Complex::new(WOOD_ANDERSON_GAIN, 0.0);
    for _ in 0..(2 - motion.integrations()) {
        h *= jw;
    }
    for (re, im) in WOOD_ANDERSON_POLES {
        h /= jw - Complex::new(re, im);
    }
    h
}

/// The Wood-Anderson displacement (m) of a trace of `motion` sampled at
/// `rate` (Hz). An empty trace gives an empty one.
#[must_use]
pub fn wood_anderson(x: &[f64], rate: f64, motion: Motion) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let nfft = seis_waveform::nfft::npts_to_nfft(n).expect("n is below MAX_SAMPLES");
    let mut planner = RealFftPlanner::<f64>::new();
    let (fwd, inv) = (
        planner.plan_fft_forward(nfft),
        planner.plan_fft_inverse(nfft),
    );
    let mut buf = vec![0.0; nfft];
    buf[..n].copy_from_slice(x);
    let mut spec = fwd.make_output_vec();
    fwd.process(&mut buf, &mut spec)
        .expect("buffers have the plan's lengths");
    let m = spec.len();
    for (k, v) in spec.iter_mut().enumerate() {
        *v *= wood_anderson_response(k as f64 * rate / nfft as f64, motion);
    }
    // ObsPy's ``data[-1] = abs(data[-1])`` (the Nyquist term).
    spec[m - 1] = Complex::new(spec[m - 1].norm(), 0.0);
    spec[0].im = 0.0;
    inv.process(&mut spec, &mut buf)
        .expect("buffers have the plan's lengths");
    buf.truncate(n);
    let scale = 1.0 / nfft as f64;
    buf.iter_mut().for_each(|v| *v *= scale);
    buf
}

/// [`wood_anderson`] of every trace, in parallel.
///
/// # Errors
/// For rates that are not finite and positive, a trace longer than
/// [`MAX_SAMPLES`], or a different number of rates and traces.
pub fn wood_anderson_traces(
    traces: &[&[f64]],
    rates: ArrayView1<'_, f64>,
    motion: Motion,
) -> Result<Vec<Vec<f64>>> {
    let none = ndarray::Array1::<i64>::zeros(0);
    check_rows(traces.len(), rates, none.view())?;
    if let Some(i) = traces.iter().position(|t| t.len() > MAX_SAMPLES) {
        return Err(SourceError::invalid(format!(
            "trace {i} has more than {MAX_SAMPLES} samples"
        )));
    }
    Ok(traces
        .par_iter()
        .zip(rates.to_vec())
        .map(|(x, r)| wood_anderson(x, r, motion))
        .collect())
}

/// The measurements of [`local_magnitudes`], one per row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Magnitudes {
    /// Peak absolute amplitude in the window (m).
    pub amplitude: Vec<f64>,
    /// Sample of the peak (-1 where not measured).
    pub index: Vec<i64>,
    /// Local magnitude.
    pub ml: Vec<f64>,
    /// Status code ([`STATUS`]).
    pub status: Vec<i64>,
}

/// The peak amplitude of each row's window, from `start` to `end` (s from
/// the first sample of trace `trace`) of Wood-Anderson `traces`, and its
/// local magnitude at hypocentral `distance` (m).
///
/// # Errors
/// For arrays of different lengths, a trace index out of range or a rate
/// that is not finite and positive.
#[allow(clippy::too_many_arguments)]
pub fn local_magnitudes(
    traces: &[&[f64]],
    rates: ArrayView1<'_, f64>,
    trace: ArrayView1<'_, i64>,
    start: ArrayView1<'_, f64>,
    end: ArrayView1<'_, f64>,
    distance: ArrayView1<'_, f64>,
    correction: DistanceCorrection,
) -> Result<Magnitudes> {
    let n = trace.len();
    check_size("the number of rows", n, MAX_ROWS)?;
    for (name, len) in [
        ("start", start.len()),
        ("end", end.len()),
        ("distance", distance.len()),
    ] {
        require_len(name, len, n)?;
    }
    check_rows(traces.len(), rates, trace)?;
    let rows: Vec<(f64, i64, f64, i64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let t = trace[i] as usize;
            match peak_in(traces[t], rates[t], start[i], end[i]) {
                Err(code) => (f64::NAN, -1, f64::NAN, code),
                Ok((a, k)) => {
                    let ml = local_magnitude(a, distance[i], correction);
                    (a, k, ml, if ml.is_finite() { 0 } else { 3 })
                }
            }
        })
        .collect();
    let mut out = Magnitudes::default();
    for (a, k, ml, s) in rows {
        out.amplitude.push(a);
        out.index.push(k);
        out.ml.push(ml);
        out.status.push(s);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array1;
    use proptest::prelude::*;

    #[test]
    fn magnitude_formulas() {
        // 1 mm at 100 km is ML 3 for both corrections.
        for c in [
            DistanceCorrection::HuttonBoore1987,
            DistanceCorrection::BakunJoyner1984,
        ] {
            assert_relative_eq!(local_magnitude(1e-3, 100e3, c), 3.0, epsilon = 1e-12);
        }
        let hb = local_magnitude(1e-3, 10e3, DistanceCorrection::HuttonBoore1987);
        assert_relative_eq!(hb, 3.0 - 1.11 + 0.00189 * -90.0, epsilon = 1e-12);
        // IASPEI: 2080 nm on the simulation is 1 nm at a magnification of 1,
        // so at 10 km ML = 1.11 + 0.0189 - 2.09.
        let iaspei = local_magnitude(2080e-9, 10e3, DistanceCorrection::Iaspei2013);
        assert_relative_eq!(iaspei, 1.11 + 0.0189 - 2.09, epsilon = 1e-12);
        // Hutton & Boore's constant 3.0 at a magnification of 2080 is
        // IASPEI's -2.09 to within 0.001 at every distance.
        for r in [5e3, 100e3, 600e3] {
            let d = local_magnitude(1e-3, r, DistanceCorrection::Iaspei2013)
                - local_magnitude(1e-3, r, DistanceCorrection::HuttonBoore1987);
            let want =
                -2.09 - (3.0 - 2.0 * 1.11 - 100.0 * 0.00189 + WOOD_ANDERSON_GAIN.log10() - 6.0);
            assert_relative_eq!(d, want, epsilon = 1e-12);
            assert!(d.abs() < 1e-3);
        }
        assert!(local_magnitude(-1.0, 1e4, DistanceCorrection::Iaspei2013).is_nan());
        assert!(local_magnitude(0.0, 1e4, DistanceCorrection::HuttonBoore1987).is_nan());
        assert!(local_magnitude(1.0, f64::NAN, DistanceCorrection::HuttonBoore1987).is_nan());
    }

    #[test]
    fn response_at_high_frequency_is_the_magnification() {
        let h = wood_anderson_response(1e4, Motion::Displacement);
        assert_relative_eq!(h.norm(), WOOD_ANDERSON_GAIN, max_relative = 1e-4);
        // Velocity in: displacement response divided by iω.
        let f = 2.0;
        let (d, v) = (
            wood_anderson_response(f, Motion::Displacement),
            wood_anderson_response(f, Motion::Velocity),
        );
        assert_relative_eq!(d.norm() / v.norm(), 2.0 * PI * f, max_relative = 1e-12);
        let a = wood_anderson_response(f, Motion::Acceleration);
        assert_relative_eq!(v.norm() / a.norm(), 2.0 * PI * f, max_relative = 1e-12);
    }

    #[test]
    fn simulation_of_a_sine() {
        // A steady velocity sine of 1 µm/s at 2 Hz: the Wood-Anderson output
        // in the middle is the response's amplitude.
        let (rate, f) = (100.0, 2.0);
        let x: Vec<f64> = (0..4000)
            .map(|k| 1e-6 * (2.0 * PI * f * k as f64 / rate).sin())
            .collect();
        let y = wood_anderson(&x, rate, Motion::Velocity);
        assert_eq!(y.len(), x.len());
        let mid = y[1500..2500].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let want = 1e-6 * wood_anderson_response(f, Motion::Velocity).norm();
        assert_relative_eq!(mid, want, max_relative = 0.01);
        assert!(wood_anderson(&[], rate, Motion::Velocity).is_empty());
    }

    #[test]
    fn magnitudes_of_windows() {
        let x = [0.0, 1e-3, -2e-3, 0.0, f64::NAN];
        let traces = [&x[..]];
        let r = Array1::from(vec![1.0]);
        let t = Array1::from(vec![0i64, 0, 0, 0]);
        let s = Array1::from(vec![0.0, 0.0, 2.0, 0.0]);
        let e = Array1::from(vec![3.0, 3.0, 4.0, 3.0]);
        let d = Array1::from(vec![100e3, -1.0, 100e3, 100e3]);
        let m = local_magnitudes(
            &traces,
            r.view(),
            t.view(),
            s.view(),
            e.view(),
            d.view(),
            DistanceCorrection::BakunJoyner1984,
        )
        .unwrap();
        assert_eq!(m.status, vec![0, 3, 2, 0]);
        assert_relative_eq!(m.ml[0], 3.0 + 2f64.log10(), epsilon = 1e-12);
        assert_eq!(m.index[0], 2);
        let bad = Array1::from(vec![1i64]);
        let one = Array1::from(vec![0.0]);
        assert!(
            local_magnitudes(
                &traces,
                r.view(),
                bad.view(),
                one.view(),
                one.view(),
                one.view(),
                DistanceCorrection::BakunJoyner1984
            )
            .is_err()
        );
        assert!(
            local_magnitudes(
                &traces,
                r.view(),
                t.view(),
                one.view(),
                one.view(),
                one.view(),
                DistanceCorrection::BakunJoyner1984
            )
            .is_err()
        );
        let zero = Array1::from(vec![0.0]);
        assert!(wood_anderson_traces(&traces, zero.view(), Motion::Velocity).is_err());
        assert_eq!(
            wood_anderson_traces(&traces, r.view(), Motion::Velocity)
                .unwrap()
                .len(),
            1
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn simulation_is_linear(scale in 1e-3f64..1e3, n in 1usize..300) {
            // (Positive scales: ObsPy's absolute Nyquist term is not odd.)
            let x: Vec<f64> = (0..n).map(|k| ((k * 7919) % 101) as f64 - 50.0).collect();
            let y: Vec<f64> = x.iter().map(|v| v * scale).collect();
            let (a, b) = (wood_anderson(&x, 50.0, Motion::Velocity), wood_anderson(&y, 50.0, Motion::Velocity));
            // Rounding errors scale with the input (times the magnification).
            let bound = 1e-9 * 50.0 * WOOD_ANDERSON_GAIN * scale.abs();
            for (u, v) in a.iter().zip(&b) {
                prop_assert!((u * scale - v).abs() <= bound);
            }
        }

        #[test]
        fn magnitude_grows_with_amplitude(a in 1e-9f64..1.0, r in 1e3f64..6e5) {
            for c in [
                DistanceCorrection::HuttonBoore1987,
                DistanceCorrection::BakunJoyner1984,
                DistanceCorrection::Iaspei2013,
            ] {
                let m = local_magnitude(a, r, c);
                prop_assert!((local_magnitude(10.0 * a, r, c) - m - 1.0).abs() < 1e-9);
                prop_assert!(local_magnitude(a, r * 1.5, c) > m);
            }
        }
    }
}
