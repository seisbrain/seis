//! SeisBench's ``WaveformModel.resample``: decimation by an integer factor
//! after a low-pass, or ObsPy's Fourier ``Trace.resample``.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use seis_waveform::filter::{Band, Butterworth};
use seis_waveform::time::py_mod;
use seis_waveform::window::Window;

use crate::error::{MlError, Result};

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

/// The samples that [`resample`] makes of `npts`.
#[must_use]
pub(crate) fn samples(npts: usize, sampling_rate: f64, target: f64) -> usize {
    if sampling_rate == target || npts == 0 {
        npts
    } else if py_mod(sampling_rate, target) == 0.0 {
        npts.div_ceil((sampling_rate / target) as usize)
    } else {
        ((npts as f64 / (sampling_rate / target)) as usize).max(1)
    }
}

/// SeisBench's resampling of one trace at `sampling_rate` to `target`:
/// unchanged at the target rate; for a whole multiple of it, ObsPy's
/// ``lowpass`` at half the target rate (4 corners, zero-phase if
/// `zerophase`) and every ``factor``-th sample (``decimate(factor,
/// no_filter=True)``); otherwise ObsPy's ``resample(target,
/// no_filter=True)``. `None` when the rate is the target's.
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
    if samples > crate::MAX_SAMPLES as f64 {
        return Err(MlError::input(format!(
            "resampling {npts} samples from {sampling_rate} Hz to {target} Hz gives {samples:.0}, more than {}",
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
        let e = resample(&x, 1e-6, 100.0, true).unwrap_err();
        assert!(e.to_string().contains("more than"), "{e}");
        // An odd number of samples, both ways.
        for (from, to, n) in [(100.0, 30.0, 90), (30.0, 100.0, 1003)] {
            let r = resample(&x[..301], from, to, true).unwrap().unwrap();
            assert_eq!(r.data.len(), n);
            assert_eq!(samples(301, from, to), n);
        }
    }
}
