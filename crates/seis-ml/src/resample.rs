//! SeisBench's ``WaveformModel.resample``: decimation by an integer factor
//! after a low-pass, or ObsPy's Fourier ``Trace.resample``.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use seis_waveform::filter::{Band, Butterworth};
use seis_waveform::time::py_mod;
use seis_waveform::window::Window;

use crate::error::{MlError, Result};

/// How many times its samples a record may be resampled to: 100 Hz from
/// 0.1 Hz. A few kilobytes at a rate near 0 would make gigabytes otherwise.
pub const MAX_GROWTH: f64 = 1000.0;

/// What resampling one trace did.
#[derive(Debug, Clone, PartialEq)]
pub struct Resampled {
    /// The new samples.
    pub data: Vec<f64>,
    /// The new sampling rate (Hz).
    pub sampling_rate: f64,
    /// ObsPy warned that the trace would have had no sample and kept one.
    pub one_sample: bool,
}

/// `sampling_rate / target` as a ratio of whole numbers (samples in, samples
/// out), if there is one of at most 10,000 each.
#[must_use]
pub(crate) fn ratio(sampling_rate: f64, target: f64) -> Option<(usize, usize)> {
    let r = sampling_rate / target;
    // The convergents of the continued fraction.
    let (mut x, mut p, mut q) = (r, (1.0, r.floor()), (0.0, 1.0));
    while q.1 <= 1e4 && p.1 <= 1e4 {
        if (r - p.1 / q.1).abs() <= 1e-13 * r {
            return (p.1 >= 1.0).then_some((p.1 as usize, q.1 as usize));
        }
        x = 1.0 / (x - x.floor());
        p = (p.1, x.floor() * p.1 + p.0);
        q = (q.1, x.floor() * q.1 + q.0);
    }
    None
}

/// The samples of `npts` that are resampled. Fourier resampling to a length
/// that is not whole takes amplitude away, everywhere in the record, so its
/// end is cut up to one that is, where the rates have a [`ratio`] for which
/// that takes less than a second.
#[must_use]
pub(crate) fn whole(npts: usize, sampling_rate: f64, target: f64) -> usize {
    match ratio(sampling_rate, target) {
        Some((i, _))
            if py_mod(sampling_rate, target) != 0.0
                && npts >= i
                && ((i - 1) as f64) < sampling_rate =>
        {
            npts / i * i
        }
        _ => npts,
    }
}

/// The samples that [`resample`] makes of `npts`.
#[must_use]
pub(crate) fn samples(npts: usize, sampling_rate: f64, target: f64) -> usize {
    if sampling_rate == target || npts == 0 {
        return npts;
    }
    if py_mod(sampling_rate, target) == 0.0 {
        return npts.div_ceil((sampling_rate / target) as usize);
    }
    let npts = whole(npts, sampling_rate, target);
    // (rounded down, where the division of the rates would round up or down)
    match ratio(sampling_rate, target) {
        Some((i, o)) => (npts as u128 * o as u128 / i as u128) as usize,
        None => (npts as f64 / (sampling_rate / target)) as usize,
    }
    .max(1)
}

/// SeisBench's resampling of one trace at `sampling_rate` to `target`:
/// unchanged at the target rate; for a whole multiple of it, ObsPy's
/// ``lowpass`` at half the target rate (4 corners, zero-phase if
/// `zerophase`) and every ``factor``-th sample (``decimate(factor,
/// no_filter=True)``); otherwise ObsPy's ``resample(target,
/// no_filter=True)`` of the [`whole`] samples. `None` when the rate is the
/// target's.
pub fn resample(
    data: &[f64],
    sampling_rate: f64,
    target: f64,
    zerophase: bool,
) -> Result<Option<Resampled>> {
    if sampling_rate == target {
        return Ok(None);
    }
    if py_mod(sampling_rate, target) == 0.0 {
        let mut x = data.to_vec();
        let spec = Butterworth {
            band: Band::Lowpass(target * 0.5),
            corners: 4,
            zerophase,
        };
        seis_waveform::filter::filter(&mut x, sampling_rate, &spec)?;
        let factor = (sampling_rate / target) as usize;
        let data: Vec<f64> = x.into_iter().step_by(factor).collect();
        return Ok(Some(Resampled {
            data,
            sampling_rate: sampling_rate / factor as f64,
            one_sample: false,
        }));
    }
    let data = &data[..whole(data.len(), sampling_rate, target)];
    let one_sample = check(data.len(), sampling_rate, target)?;
    let num = samples(data.len(), sampling_rate, target);
    Ok(Some(Resampled {
        data: fourier(data, sampling_rate, target, num),
        sampling_rate: target,
        one_sample,
    }))
}

/// Whether [`resample`] leaves one sample of `npts` that would have been
/// none, or fails.
pub(crate) fn check(npts: usize, sampling_rate: f64, target: f64) -> Result<bool> {
    if sampling_rate == target || py_mod(sampling_rate, target) == 0.0 {
        return Ok(false);
    }
    // ObsPy's frequency step; not finite for rates near f64's limits.
    let df = 1.0 / (npts as f64 * (1.0 / sampling_rate));
    if npts > 0 && !(df.is_finite() && df > 0.0) {
        return Err(MlError::input(format!(
            "cannot resample {npts} samples at {sampling_rate} Hz: the frequency step is {df}"
        )));
    }
    let samples = npts as f64 * target / sampling_rate;
    if target > MAX_GROWTH * sampling_rate || samples > crate::MAX_SAMPLES as f64 {
        return Err(MlError::input(format!(
            "resampling {npts} samples from {sampling_rate} Hz to {target} Hz gives {samples:.0}: \
             more than {MAX_GROWTH} times as many, or than {}",
            crate::MAX_SAMPLES
        )));
    }
    Ok((npts as f64 / (sampling_rate / target)) < 1.0)
}

/// numpy's ``interp(x, xp, fp)`` for increasing `xp` (no NaN), with the
/// end values outside `xp`.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    debug_assert!(n > 0 && n == fp.len());
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    // The largest j with xp[j] <= x.
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let y = slope * (x - xp[j]) + fp[j];
    if y.is_nan() {
        let y = slope * (x - xp[j + 1]) + fp[j + 1];
        if y.is_nan() && fp[j] == fp[j + 1] {
            return fp[j];
        }
        return y;
    }
    y
}

/// ObsPy's ``Trace.resample(target, window="hann", no_filter=True)``: the
/// spectrum (SciPy's ``fftpack.rfft``) weighted by the ``ifftshift`` of a
/// periodic Hann window, linearly interpolated onto the new frequencies and
/// transformed back, to `num` samples.
pub(crate) fn fourier(data: &[f64], sampling_rate: f64, target: f64, num: usize) -> Vec<f64> {
    let npts = data.len();
    if npts == 0 {
        // ObsPy fails on empty data; merge(-1) has dropped empty traces.
        return Vec::new();
    }
    let half = npts / 2 + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let mut spectrum = vec![Complex::new(0.0, 0.0); half];
    let fft = planner.plan_fft_forward(npts);
    let mut input = data.to_vec();
    // Lengths match the plan, so this cannot fail.
    fft.process(&mut input, &mut spectrum)
        .expect("buffers of the plan's lengths");
    let mut x_r: Vec<f64> = spectrum.iter().map(|c| c.re).collect();
    let mut x_i: Vec<f64> = spectrum.iter().map(|c| c.im).collect();
    // SciPy's packed format has no imaginary parts at DC and (even
    // lengths) Nyquist; ObsPy inserts zeros there.
    x_i[0] = 0.0;
    if npts.is_multiple_of(2) {
        x_i[half - 1] = 0.0;
    }
    let w = Window::Hann.values(npts, false);
    let shift = npts / 2;
    for k in 0..half {
        let wk = w[(k + shift) % npts];
        x_r[k] *= wk;
        x_i[k] *= wk;
    }
    let delta = 1.0 / sampling_rate;
    let df = 1.0 / (npts as f64 * delta);
    let d_large_f = 1.0 / num as f64 * target;
    let f: Vec<f64> = (0..half).map(|k| df * k as f64).collect();
    let n_large_f = num / 2 + 1;
    let mut large: Vec<Complex<f64>> = (0..n_large_f)
        .map(|k| {
            let lf = d_large_f * k as f64;
            Complex::new(interp(lf, &f, &x_r), interp(lf, &f, &x_i))
        })
        .collect();
    // np.delete of the imaginary parts of DC and (even num) Nyquist.
    large[0].im = 0.0;
    if num.is_multiple_of(2) {
        large[n_large_f - 1].im = 0.0;
    }
    let ifft = planner.plan_fft_inverse(num);
    let mut out = vec![0.0; num];
    ifft.process(&mut large, &mut out)
        .expect("buffers of the plan's lengths");
    let scale = 1.0 / num as f64;
    let ratio = num as f64 / npts as f64;
    for v in &mut out {
        *v = *v * scale * ratio;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_rates_without_a_frequency_step() {
        // 1 / (1 / f64::MAX) overflows: ObsPy's frequencies would be NaN.
        let e = resample(&[1.0], f64::MAX, 100.0, true).unwrap_err();
        assert!(e.to_string().contains("frequency step"), "{e}");
    }

    #[test]
    fn interp_matches_numpy() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [1.0, 3.0, 2.0];
        assert_eq!(interp(-1.0, &xp, &fp), 1.0);
        assert_eq!(interp(5.0, &xp, &fp), 2.0);
        assert_eq!(interp(0.5, &xp, &fp), 2.0);
        assert_eq!(interp(1.0, &xp, &fp), 3.0);
        assert_eq!(interp(2.0, &xp, &fp), 2.0);
        assert_eq!(interp(1.5, &xp, &fp), 2.5);
        assert!(interp(f64::NAN, &xp, &fp).is_nan());
        assert_eq!(interp(3.0, &[1.0], &[4.0]), 4.0);
        // Infinite values: numpy tries the other end, then the equal value.
        let fp = [f64::INFINITY, f64::INFINITY, 0.0];
        assert_eq!(interp(0.5, &xp, &fp), f64::INFINITY);
        let fp = [0.0, f64::INFINITY, 0.0];
        assert!(interp(0.5, &xp, &fp).is_infinite());
    }

    #[test]
    fn obspy_doc_example() {
        // ObsPy's docstring: [0.5, 0, 0.5, 1, 0.5, 0, 0.5, 1] at 1 Hz to 4 Hz.
        let x = [0.5, 0.0, 0.5, 1.0, 0.5, 0.0, 0.5, 1.0];
        let y = fourier(&x, 1.0, 4.0, 32);
        assert_eq!(y.len(), 32);
        let want = [0.5, 0.404_329_14, 0.323_223_3, 0.269_030_12, 0.25];
        for (a, b) in y.iter().zip(want) {
            assert!((a - b).abs() < 1e-8, "{a} {b}");
        }
    }

    #[test]
    fn rates_as_ratios() {
        assert_eq!(ratio(100.0, 100.0), Some((1, 1)));
        assert_eq!(ratio(500.0, 100.0), Some((5, 1)));
        assert_eq!(ratio(125.0, 100.0), Some((5, 4)));
        assert_eq!(ratio(40.0, 100.0), Some((2, 5)));
        assert_eq!(ratio(1.0 / 0.015, 100.0), Some((2, 3)));
        assert_eq!(ratio(0.01, 100.0), Some((1, 10_000)));
        assert_eq!(ratio(0.001, 100.0), None);
        assert_eq!(ratio(1.0 / f64::from(0.013_f32), 100.0), None);
        assert_eq!(ratio(40.96, 100.0), Some((256, 625)));
        assert_eq!(ratio(99.98, 100.0), Some((4999, 5000)));
        assert_eq!(ratio(1e6, 100.0), Some((10_000, 1)));
        assert_eq!(ratio(2e6, 100.0), None);
    }

    #[test]
    fn the_last_samples_do_not_count() {
        // An 8 Hz wavelet in the middle of ten minutes: ObsPy takes 8 % of it
        // away where the length is odd (seis issue #114).
        for (rate, i, o) in [(40.0, 2, 5), (125.0, 5, 4), (1.0 / 0.015, 2, 3)] {
            let n = (600.0 * rate) as usize / i * i;
            let x: Vec<f64> = (0..n + i)
                .map(|k| {
                    let u = (std::f64::consts::PI * 8.0 * (k as f64 / rate - 300.0)).powi(2);
                    (1.0 - 2.0 * u) * (-u).exp()
                })
                .collect();
            let of = |n: usize| resample(&x[..n], rate, 100.0, true).unwrap().unwrap().data;
            let want = of(n);
            assert_eq!(want, fourier(&x[..n], rate, 100.0, n / i * o));
            assert_eq!(samples(n, rate, 100.0), want.len());
            for more in 1..i {
                assert_eq!(whole(n + more, rate, 100.0), n);
                assert_eq!(of(n + more), want);
            }
            let next = of(n + i);
            assert_eq!(next.len(), want.len() + o);
            for (a, b) in want.iter().zip(&next) {
                // (of an odd length ObsPy's window is half a step off)
                assert!((a - b).abs() < 3e-5, "{a} {b}");
            }
            // ObsPy of one sample fewer.
            let odd = ((n - 1) as f64 * 100.0 / rate) as usize;
            let odd = fourier(&x[..n - 1], rate, 100.0, odd);
            let off = want.iter().zip(&odd).map(|(a, b)| (a - b).abs());
            assert!(off.fold(0.0, f64::max) > 0.05);
        }
        // Less than one whole number, or a second and more to cut: as ObsPy.
        assert_eq!((whole(1, 40.0, 100.0), samples(1, 40.0, 100.0)), (1, 2));
        assert_eq!((whole(1, 250.0, 100.0), samples(1, 250.0, 100.0)), (1, 1));
        assert_eq!(
            (whole(102, 101.0, 100.0), whole(52, 40.8, 100.0)),
            (101, 52)
        );
        assert_eq!(whole(5001, 99.98, 100.0), 5001);
        assert_eq!(samples(5001, 99.98, 100.0), 5002);
        // Decimation needs none.
        assert_eq!((whole(7, 200.0, 100.0), samples(7, 200.0, 100.0)), (7, 4));
    }

    #[test]
    fn decimates_and_keeps_rates() {
        let x: Vec<f64> = (0..400).map(|i| (i as f64 * 0.05).sin()).collect();
        assert_eq!(resample(&x, 100.0, 100.0, true).unwrap(), None);
        let r = resample(&x, 200.0, 100.0, true).unwrap().unwrap();
        assert_eq!(r.sampling_rate, 100.0);
        assert_eq!(r.data.len(), 200);
        let r = resample(&x, 40.0, 100.0, true).unwrap().unwrap();
        assert_eq!((r.sampling_rate, r.data.len()), (100.0, 1000));
        let r = resample(&x[..1], 250.0, 3.0, true).unwrap().unwrap();
        assert!(r.one_sample);
        assert_eq!(r.data.len(), 1);
        assert_eq!(fourier(&[], 1.0, 2.0, 0), Vec::<f64>::new());
        // At most 1000 times as many, however few they are.
        let r = resample(&x[..1], 0.1, 100.0, true).unwrap().unwrap();
        assert_eq!(r.data.len(), 1000);
        let e = resample(&x[..1], 0.099, 100.0, true).unwrap_err();
        assert!(e.to_string().contains("more than 1000 times"), "{e}");
        let e = check(crate::MAX_SAMPLES, 99.98, 100.0).unwrap_err();
        assert!(e.to_string().contains("or than 2147483648"), "{e}");
        // An odd number of samples, both ways.
        for (from, to, n) in [(100.0, 30.0, 90), (30.0, 100.0, 1000)] {
            let r = resample(&x[..301], from, to, true).unwrap().unwrap();
            assert_eq!(r.data.len(), n);
            assert_eq!(samples(301, from, to), n);
        }
    }
}
