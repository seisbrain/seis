//! ``Trace.filter`` with Butterworth filters: ObsPy's ``bandpass``,
//! ``bandstop``, ``lowpass`` and ``highpass`` (``obspy.signal.filter``),
//! designed as SciPy's ``iirfilter(..., ftype="butter", output="sos")``
//! (``buttap``, ``lp2*_zpk``, ``bilinear_zpk``, ``zpk2sos`` with nearest
//! pairing) and applied as ``sosfilt``, forwards or forwards and backwards
//! (``zerophase``).

use std::f64::consts::PI;

use crate::complex::{C, prod};
use crate::error::{Result, WaveformError};

/// Largest number of corners (filter order); far beyond any useful
/// Butterworth filter, it bounds the design's memory and time.
pub const MAX_CORNERS: usize = 1000;

/// The band of a Butterworth filter, in Hz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Band {
    /// Pass below the corner.
    Lowpass(f64),
    /// Pass above the corner.
    Highpass(f64),
    /// Pass between the corners.
    Bandpass(f64, f64),
    /// Stop between the corners.
    Bandstop(f64, f64),
}

/// A Butterworth filter as ``Trace.filter`` applies it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Butterworth {
    /// The band.
    pub band: Band,
    /// Filter order (``corners``).
    pub corners: usize,
    /// Filter forwards and backwards (zero phase, twice the order).
    pub zerophase: bool,
}

/// Second-order sections ``[b0, b1, b2, 1, a1, a2]``.
pub type Sos = Vec<[f64; 6]>;

/// A designed filter.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    /// The sections.
    pub sos: Sos,
    /// A bandpass whose upper corner is at or above Nyquist became a
    /// highpass (ObsPy warns).
    pub became_highpass: bool,
}

/// The band type of SciPy's ``iirfilter``.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BType {
    Low,
    High,
    Pass,
    Stop,
}

/// Designs the filter for `sampling_rate` with ObsPy's checks.
pub fn design(spec: &Butterworth, sampling_rate: f64) -> Result<Design> {
    if spec.corners > MAX_CORNERS {
        return Err(WaveformError::invalid(format!(
            "corners must be at most {MAX_CORNERS}"
        )));
    }
    if !(sampling_rate.is_finite() && sampling_rate > 0.0) {
        return Err(WaveformError::invalid(format!(
            "sampling rate must be positive and finite, not {sampling_rate}"
        )));
    }
    let fe = 0.5 * sampling_rate;
    let finite = |f: &[f64]| {
        if f.iter().all(|f| f.is_finite()) {
            Ok(())
        } else {
            Err(WaveformError::invalid("filter frequencies must be finite"))
        }
    };
    let mut became_highpass = false;
    let (btype, wn): (BType, Vec<f64>) = match spec.band {
        Band::Bandpass(lo, hi) => {
            finite(&[lo, hi])?;
            if hi / fe - 1.0 > -1e-6 {
                became_highpass = true;
                highpass_wn(lo, fe)?
            } else {
                if lo / fe > 1.0 {
                    return Err(WaveformError::invalid(
                        "Selected low corner frequency is above Nyquist.",
                    ));
                }
                (BType::Pass, vec![lo / fe, hi / fe])
            }
        }
        Band::Bandstop(lo, hi) => {
            finite(&[lo, hi])?;
            if lo / fe > 1.0 {
                return Err(WaveformError::invalid(
                    "Selected low corner frequency is above Nyquist.",
                ));
            }
            (BType::Stop, vec![lo / fe, hi / fe])
        }
        Band::Lowpass(f) => {
            finite(&[f])?;
            (BType::Low, vec![f / fe])
        }
        Band::Highpass(f) => {
            finite(&[f])?;
            highpass_wn(f, fe)?
        }
    };
    let sos = iirfilter(spec.corners, &wn, btype)?;
    Ok(Design {
        sos,
        became_highpass,
    })
}

fn highpass_wn(f: f64, fe: f64) -> Result<(BType, Vec<f64>)> {
    if f / fe > 1.0 {
        return Err(WaveformError::invalid(
            "Selected corner frequency is above Nyquist.",
        ));
    }
    Ok((BType::High, vec![f / fe]))
}

/// SciPy's ``iirfilter(n, wn, btype=..., ftype="butter", output="sos")``.
fn iirfilter(n: usize, wn: &[f64], btype: BType) -> Result<Sos> {
    if wn.iter().any(|w| !w.is_finite()) {
        return Err(WaveformError::invalid(
            "filter corners relative to Nyquist are not finite (sampling rate too small?)",
        ));
    }
    if wn.iter().any(|&w| w <= 0.0) {
        return Err(WaveformError::invalid(
            "filter critical frequencies must be greater than 0",
        ));
    }
    if wn.len() > 1 && wn[0] >= wn[1] {
        return Err(WaveformError::invalid("Wn[0] must be less than Wn[1]"));
    }
    if wn.iter().any(|&w| w >= 1.0) {
        return Err(WaveformError::invalid(
            "Digital filter critical frequencies must be 0 < Wn < 1 (the corners must be \
             below Nyquist)",
        ));
    }
    let (z, p, k) = buttap(n);
    let warped: Vec<f64> = wn.iter().map(|w| 4.0 * (PI * w / 2.0).tan()).collect();
    let (z, p, k) = match btype {
        BType::Low => lp2lp(&z, &p, k, warped[0]),
        BType::High => lp2hp(&z, &p, k, warped[0]),
        BType::Pass | BType::Stop => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            if btype == BType::Pass {
                lp2bp(&z, &p, k, wo, bw)
            } else {
                lp2bs(&z, &p, k, wo, bw)
            }
        }
    };
    let (z, p, k) = bilinear(&z, &p, k, 2.0);
    zpk2sos(z, p, k)
}

type Zpk = (Vec<C>, Vec<C>, f64);

fn buttap(n: usize) -> Zpk {
    // p = -exp(1j * pi * m / (2 * N)), m = -N+1, -N+3, ..., N-1; numpy
    // divides the complex by 2N with Smith's algorithm, i.e. multiplies the
    // imaginary part by 1 / (2N).
    let scale = 1.0 / (2.0 * n as f64);
    let p = (0..n)
        .map(|i| {
            let m = -(n as f64) + 1.0 + 2.0 * i as f64;
            -C::expi((PI * m) * scale)
        })
        .collect();
    (Vec::new(), p, 1.0)
}

fn lp2lp(z: &[C], p: &[C], k: f64, wo: f64) -> Zpk {
    let degree = p.len() - z.len();
    let s = C::real(wo);
    (
        z.iter().map(|&z| s * z).collect(),
        p.iter().map(|&p| s * p).collect(),
        k * wo.powf(degree as f64),
    )
}

fn lp2hp(z: &[C], p: &[C], k: f64, wo: f64) -> Zpk {
    let degree = p.len() - z.len();
    let s = C::real(wo);
    let mut zh: Vec<C> = z.iter().map(|&z| s.div(z)).collect();
    zh.extend(std::iter::repeat_n(C::real(0.0), degree));
    let neg = |v: &[C]| v.iter().map(|&x| -x).collect::<Vec<_>>();
    let kh = k * prod(&neg(z)).div(prod(&neg(p))).re;
    (zh, p.iter().map(|&p| s.div(p)).collect(), kh)
}

/// ``x + sqrt(x^2 - wo^2)`` for every `x`, then ``x - sqrt(...)``.
fn split_roots(x: &[C], wo: f64) -> Vec<C> {
    let wo2 = wo.powf(2.0);
    let roots: Vec<C> = x.iter().map(|&x| (x * x - C::real(wo2)).sqrt()).collect();
    let mut out: Vec<C> = x.iter().zip(&roots).map(|(&x, &r)| x + r).collect();
    out.extend(x.iter().zip(&roots).map(|(&x, &r)| x - r));
    out
}

fn lp2bp(z: &[C], p: &[C], k: f64, wo: f64, bw: f64) -> Zpk {
    let degree = p.len() - z.len();
    let half = |v: &[C]| {
        v.iter()
            .map(|&x| (x * C::real(bw)).div(C::real(2.0)))
            .collect::<Vec<_>>()
    };
    let mut zb = split_roots(&half(z), wo);
    zb.extend(std::iter::repeat_n(C::real(0.0), degree));
    (zb, split_roots(&half(p), wo), k * bw.powf(degree as f64))
}

fn lp2bs(z: &[C], p: &[C], k: f64, wo: f64, bw: f64) -> Zpk {
    let degree = p.len() - z.len();
    let inv = |v: &[C]| {
        v.iter()
            .map(|&x| C::real(bw / 2.0).div(x))
            .collect::<Vec<_>>()
    };
    let mut zb = split_roots(&inv(z), wo);
    zb.extend(std::iter::repeat_n(C::new(0.0, wo), degree));
    zb.extend(std::iter::repeat_n(C::new(-0.0, -wo), degree));
    let neg = |v: &[C]| v.iter().map(|&x| -x).collect::<Vec<_>>();
    let kb = k * prod(&neg(z)).div(prod(&neg(p))).re;
    (zb, split_roots(&inv(p), wo), kb)
}

fn bilinear(z: &[C], p: &[C], k: f64, fs: f64) -> Zpk {
    let degree = p.len() - z.len();
    let fs2 = C::real(2.0 * fs);
    let map = |v: &[C]| {
        v.iter()
            .map(|&x| (fs2 + x).div(fs2 - x))
            .collect::<Vec<_>>()
    };
    let mut zz = map(z);
    zz.extend(std::iter::repeat_n(C::real(-1.0), degree));
    let diff = |v: &[C]| v.iter().map(|&x| fs2 - x).collect::<Vec<_>>();
    let kz = k * prod(&diff(z)).div(prod(&diff(p))).re;
    (zz, map(p), kz)
}

/// SciPy's ``_cplxreal``: one of each conjugate pair (positive imaginary
/// part, sorted), then the real values.
fn cplxreal(z: &[C]) -> Result<Vec<C>> {
    let tol = 100.0 * f64::EPSILON;
    let mut z = z.to_vec();
    z.sort_by(|a, b| {
        a.re.total_cmp(&b.re)
            .then(a.im.abs().total_cmp(&b.im.abs()))
    });
    let (real, rest): (Vec<C>, Vec<C>) = z.iter().partition(|x| x.im.abs() <= tol * x.abs());
    let zr: Vec<C> = real.iter().map(|x| C::real(x.re)).collect();
    if rest.is_empty() {
        return Ok(zr);
    }
    let mut zp: Vec<C> = rest.iter().copied().filter(|x| x.im > 0.0).collect();
    let mut zn: Vec<C> = rest.iter().copied().filter(|x| x.im < 0.0).collect();
    let unmatched = || WaveformError::invalid("complex value with no matching conjugate");
    if zp.len() != zn.len() {
        return Err(unmatched());
    }
    // Runs of equal real parts are sorted by |imag|.
    let mut start = 0;
    while start < zp.len() {
        let mut stop = start;
        while stop + 1 < zp.len() && zp[stop + 1].re - zp[stop].re <= tol * zp[stop].abs() {
            stop += 1;
        }
        if stop > start {
            for chunk in [&mut zp[start..=stop], &mut zn[start..=stop]] {
                chunk.sort_by(|a, b| a.im.abs().total_cmp(&b.im.abs()));
            }
        }
        start = stop + 1;
    }
    if zp
        .iter()
        .zip(&zn)
        .any(|(p, n)| (*p - n.conj()).abs() > tol * n.abs())
    {
        return Err(unmatched());
    }
    let mut out: Vec<C> = zp
        .iter()
        .zip(&zn)
        .map(|(&p, &n)| (p + n.conj()).div(C::real(2.0)))
        .collect();
    out.extend(zr);
    Ok(out)
}

/// ``np.poly``: coefficients of the monic polynomial with these roots
/// (real parts; the roots are conjugate-closed).
fn poly(roots: &[C]) -> Vec<f64> {
    let mut a = vec![C::real(1.0)];
    for &r in roots {
        let mut next = vec![C::real(0.0); a.len() + 1];
        for (i, &ai) in a.iter().enumerate() {
            next[i] = next[i] + ai;
            next[i + 1] = next[i + 1] + ai * -r;
        }
        a = next;
    }
    a.iter().map(|c| c.re).collect()
}

/// SciPy's ``_single_zpksos`` with unit gain.
fn section(z: &[C], p: &[C]) -> [f64; 6] {
    let (b, a) = (poly(z), poly(p));
    let mut s = [0.0; 6];
    s[3 - b.len()..3].copy_from_slice(&b);
    s[6 - a.len()..6].copy_from_slice(&a);
    s
}

/// Index of the element of `fro` nearest to `to` that is real, complex or
/// either (SciPy's ``_nearest_real_complex_idx``, stable on ties).
fn nearest(fro: &[C], to: C, which: Option<bool>) -> usize {
    let mut order: Vec<usize> = (0..fro.len()).collect();
    order.sort_by(|&a, &b| (fro[a] - to).abs().total_cmp(&(fro[b] - to).abs()));
    *order
        .iter()
        .find(|&&i| which.is_none_or(|real| fro[i].is_real() == real))
        .expect("a zero of the requested kind remains")
}

/// The pole nearest to the unit circle (first on ties).
fn worst(p: &[C]) -> usize {
    let mut best = 0;
    for (i, x) in p.iter().enumerate() {
        if (1.0 - x.abs()).abs() < (1.0 - p[best].abs()).abs() {
            best = i;
        }
    }
    best
}

/// SciPy's ``zpk2sos(z, p, k)`` for a digital filter (``pairing="nearest"``).
fn zpk2sos(mut z: Vec<C>, mut p: Vec<C>, k: f64) -> Result<Sos> {
    if z.is_empty() && p.is_empty() {
        return Ok(vec![[k, 0.0, 0.0, 1.0, 0.0, 0.0]]);
    }
    let len = z.len().max(p.len());
    z.resize(len, C::real(0.0));
    p.resize(len, C::real(0.0));
    let n_sections = len.div_ceil(2);
    if len % 2 == 1 {
        z.push(C::real(0.0));
        p.push(C::real(0.0));
    }
    if z.iter()
        .chain(&p)
        .any(|x| !(x.re.is_finite() && x.im.is_finite()))
        || !k.is_finite()
    {
        return Err(WaveformError::invalid("filter design is not finite"));
    }
    let mut z = cplxreal(&z)?;
    let mut p = cplxreal(&p)?;
    let n_real = |v: &[C]| v.iter().filter(|x| x.is_real()).count();
    let mut sos = vec![[0.0; 6]; n_sections];
    for si in (0..n_sections).rev() {
        let p1 = p.remove(worst(&p));
        if p1.is_real() && n_real(&p) == 0 {
            // The last remaining real pole.
            let z1 = z.remove(nearest(&z, p1, Some(true)));
            sos[si] = section(&[z1, C::real(0.0)], &[p1, C::real(0.0)]);
        } else if p.len() + 1 == z.len() && !p1.is_real() && n_real(&p) == 1 && n_real(&z) == 1 {
            // One real pole and one real zero left: pair with a complex zero.
            let z1 = z.remove(nearest(&z, p1, Some(false)));
            sos[si] = section(&[z1, z1.conj()], &[p1, p1.conj()]);
        } else {
            let p2 = if p1.is_real() {
                let reals: Vec<usize> = (0..p.len()).filter(|&i| p[i].is_real()).collect();
                let pr: Vec<C> = reals.iter().map(|&i| p[i]).collect();
                p.remove(reals[worst(&pr)])
            } else {
                p1.conj()
            };
            if z.is_empty() {
                sos[si] = section(&[], &[p1, p2]);
            } else {
                let z1 = z.remove(nearest(&z, p1, None));
                if !z1.is_real() {
                    sos[si] = section(&[z1, z1.conj()], &[p1, p2]);
                } else if z.is_empty() {
                    sos[si] = section(&[z1], &[p1, p2]);
                } else {
                    let z2 = z.remove(nearest(&z, p1, Some(true)));
                    sos[si] = section(&[z1, z2], &[p1, p2]);
                }
            }
        }
    }
    debug_assert!(z.is_empty() && p.is_empty());
    for c in &mut sos[0][..3] {
        *c *= k;
    }
    Ok(sos)
}

/// SciPy's ``sosfilt`` with zero initial state, in place (``reverse``
/// runs from the last sample to the first, i.e. on the flipped data).
pub fn sosfilt(sos: &[[f64; 6]], x: &mut [f64], reverse: bool) {
    let mut zi = vec![[0.0_f64; 2]; sos.len()];
    let mut step = |v: &mut f64| {
        let mut xn = *v;
        for (s, z) in sos.iter().zip(zi.iter_mut()) {
            let y = s[0] * xn + z[0];
            z[0] = s[1] * xn - s[4] * y + z[1];
            z[1] = s[2] * xn - s[5] * y;
            xn = y;
        }
        *v = xn;
    };
    if reverse {
        x.iter_mut().rev().for_each(&mut step);
    } else {
        x.iter_mut().for_each(&mut step);
    }
}

/// Filters `data` in place with a designed filter.
pub fn apply(sos: &[[f64; 6]], data: &mut [f64], zerophase: bool) {
    sosfilt(sos, data, false);
    if zerophase {
        sosfilt(sos, data, true);
    }
}

/// Designs and applies the filter (see [`design`] and [`apply`]).
pub fn filter(data: &mut [f64], sampling_rate: f64, spec: &Butterworth) -> Result<Design> {
    let d = design(spec, sampling_rate)?;
    apply(&d.sos, data, spec.zerophase);
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn bw(band: Band, corners: usize) -> Butterworth {
        Butterworth {
            band,
            corners,
            zerophase: false,
        }
    }

    fn assert_sos(got: &Sos, want: &[[f64; 6]]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            for (a, b) in g.iter().zip(w) {
                assert_relative_eq!(*a, *b, epsilon = 1e-15, max_relative = 1e-12);
            }
        }
    }

    #[test]
    fn designs_match_scipy() {
        // scipy.signal.iirfilter(2, 0.2, btype="lowpass", ftype="butter", output="sos")
        let d = design(&bw(Band::Lowpass(10.0), 2), 100.0).unwrap();
        assert_sos(
            &d.sos,
            &[[
                0.067_455_273_889_071_9,
                0.134_910_547_778_143_8,
                0.067_455_273_889_071_9,
                1.0,
                -1.142_980_502_539_901_1,
                0.412_801_598_096_188_8,
            ]],
        );
        // Order 3 high-pass: one first-order section.
        let d = design(&bw(Band::Highpass(10.0), 3), 100.0).unwrap();
        assert_eq!(d.sos.len(), 2);
        assert_eq!(d.sos[0][2], 0.0);
        assert_eq!(d.sos[0][5], 0.0);
        // Order 0 is the identity.
        let d = design(&bw(Band::Bandpass(1.0, 10.0), 0), 100.0).unwrap();
        assert_eq!(d.sos, vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]);
    }

    #[test]
    fn unit_gain_in_the_passband() {
        // A constant passes a low-pass and a band-stop unchanged; a band-pass
        // and a high-pass remove it.
        for (band, dc) in [
            (Band::Lowpass(5.0), 1.0),
            (Band::Bandstop(2.0, 5.0), 1.0),
            (Band::Bandpass(2.0, 5.0), 0.0),
            (Band::Highpass(5.0), 0.0),
        ] {
            for corners in 1..6 {
                let mut x = vec![1.0; 4000];
                filter(
                    &mut x,
                    100.0,
                    &Butterworth {
                        band,
                        corners,
                        zerophase: true,
                    },
                )
                .unwrap();
                assert!(
                    (x[2000] - dc).abs() < 1e-9,
                    "{band:?} {corners}: {}",
                    x[2000]
                );
            }
        }
    }

    #[test]
    fn obspy_checks() {
        let d = design(&bw(Band::Bandpass(1.0, 50.0), 4), 100.0).unwrap();
        assert!(d.became_highpass);
        assert!(design(&bw(Band::Bandpass(60.0, 70.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Bandpass(5.0, 2.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Bandpass(0.0, 2.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Bandstop(1.0, 50.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Bandstop(60.0, 70.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Lowpass(50.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Highpass(60.0), 4), 100.0).is_err());
        assert!(design(&bw(Band::Highpass(f64::NAN), 4), 100.0).is_err());
        assert!(design(&bw(Band::Highpass(1.0), 4), 0.0).is_err());
        assert!(design(&bw(Band::Highpass(1.0), MAX_CORNERS + 1), 100.0).is_err());
    }

    #[test]
    fn conjugate_pairs() {
        let z = vec![C::new(1.0, 2.0), C::new(1.0, -2.0), C::real(3.0)];
        let c = cplxreal(&z).unwrap();
        assert_eq!(c, vec![C::new(1.0, 2.0), C::real(3.0)]);
        assert!(cplxreal(&[C::new(1.0, 2.0)]).is_err());
        assert!(cplxreal(&[C::new(1.0, 2.0), C::new(1.5, -2.0)]).is_err());
        assert_eq!(poly(&[C::real(1.0), C::real(2.0)]), vec![1.0, -3.0, 2.0]);
    }
    /// Sections from scipy.signal.iirfilter(..., ftype='butter', output='sos').
    #[test]
    fn sections_match_scipy_for_odd_and_even_orders() {
        close_sos(
            &design(&bw(Band::Lowpass(10.0), 1), 100.0).unwrap().sos,
            &[[
                0.24523727525278557,
                0.24523727525278557,
                0.0,
                1.0,
                -0.5095254494944288,
                0.0,
            ]],
        );
        close_sos(
            &design(&bw(Band::Lowpass(10.0), 2), 100.0).unwrap().sos,
            &[[
                0.0674552738890719,
                0.1349105477781438,
                0.0674552738890719,
                1.0,
                -1.1429805025399011,
                0.41280159809618877,
            ]],
        );
        close_sos(
            &design(&bw(Band::Lowpass(10.0), 3), 100.0).unwrap().sos,
            &[
                [
                    0.018098933007514428,
                    0.036197866015028855,
                    0.018098933007514428,
                    1.0,
                    -0.5095254494944288,
                    0.0,
                ],
                [1.0, 1.0, 0.0, 1.0, -1.2505164308487402, 0.5457233155094579],
            ],
        );
        close_sos(
            &design(&bw(Band::Lowpass(10.0), 5), 100.0).unwrap().sos,
            &[
                [
                    0.001282581078960685,
                    0.00256516215792137,
                    0.001282581078960685,
                    1.0,
                    -0.5095254494944288,
                    0.0,
                ],
                [1.0, 2.0, 1.0, 1.0, -1.0965794655679617, 0.3554467621723905],
                [1.0, 1.0, 0.0, 1.0, -1.3693171946832927, 0.6925691353878634],
            ],
        );
        close_sos(
            &design(&bw(Band::Highpass(10.0), 1), 100.0).unwrap().sos,
            &[[
                0.7547627247472144,
                -0.7547627247472144,
                0.0,
                1.0,
                -0.5095254494944288,
                0.0,
            ]],
        );
        close_sos(
            &design(&bw(Band::Highpass(10.0), 2), 100.0).unwrap().sos,
            &[[
                0.6389455251590224,
                -1.2778910503180447,
                0.6389455251590224,
                1.0,
                -1.1429805025399011,
                0.41280159809618877,
            ]],
        );
        close_sos(
            &design(&bw(Band::Highpass(10.0), 3), 100.0).unwrap().sos,
            &[
                [
                    0.5276243825019431,
                    -0.5276243825019431,
                    0.0,
                    1.0,
                    -0.5095254494944288,
                    0.0,
                ],
                [1.0, -2.0, 1.0, 1.0, -1.2505164308487402, 0.5457233155094577],
            ],
        );
        close_sos(
            &design(&bw(Band::Highpass(10.0), 5), 100.0).unwrap().sos,
            &[
                [
                    0.35416418109342984,
                    -0.35416418109342984,
                    0.0,
                    1.0,
                    -0.5095254494944288,
                    0.0,
                ],
                [1.0, -2.0, 1.0, 1.0, -1.0965794655679617, 0.3554467621723905],
                [1.0, -2.0, 1.0, 1.0, -1.3693171946832927, 0.6925691353878634],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandpass(5.0, 20.0), 1), 100.0)
                .unwrap()
                .sos,
            &[[
                0.33754015188354686,
                0.0,
                -0.33754015188354686,
                1.0,
                -1.051462224238267,
                0.3249196962329061,
            ]],
        );
        close_sos(
            &design(&bw(Band::Bandpass(5.0, 20.0), 2), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.13110643991662602,
                    0.26221287983325203,
                    0.13110643991662602,
                    1.0,
                    -0.578864087474264,
                    0.3841299062257851,
                ],
                [1.0, -2.0, 1.0, 1.0, -1.6017937511285352, 0.7086533318887278],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandpass(5.0, 20.0), 3), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.04953299635725319,
                    0.09906599271450638,
                    0.04953299635725319,
                    1.0,
                    -1.051462224238267,
                    0.3249196962329061,
                ],
                [1.0, 0.0, -1.0, 1.0, -0.5443197859646327, 0.5265652055284296],
                [1.0, -2.0, 1.0, 1.0, -1.7071344057278224, 0.8051912365191807],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandpass(5.0, 20.0), 5), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.006933196130142606,
                    0.013866392260285212,
                    0.006933196130142606,
                    1.0,
                    -0.6201902254923081,
                    0.3226000041459631,
                ],
                [1.0, 2.0, 1.0, 1.0, -1.051462224238267, 0.3249196962329061],
                [1.0, 0.0, -1.0, 1.0, -1.5308950037330553, 0.6472976048244168],
                [1.0, -2.0, 1.0, 1.0, -0.5479092107300648, 0.6809151460622139],
                [1.0, -2.0, 1.0, 1.0, -1.7856502036760333, 0.881167063869628],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandstop(5.0, 20.0), 1), 100.0)
                .unwrap()
                .sos,
            &[[
                0.6624598481164531,
                -1.0514622242382672,
                0.6624598481164531,
                1.0,
                -1.051462224238267,
                0.3249196962329061,
            ]],
        );
        close_sos(
            &design(&bw(Band::Bandstop(5.0, 20.0), 2), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.5050010290458777,
                    -0.8015421715790544,
                    0.5050010290458777,
                    1.0,
                    -0.578864087474264,
                    0.3841299062257851,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -1.6017937511285352,
                    0.7086533318887278,
                ],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandstop(5.0, 20.0), 3), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.3744526925901594,
                    -0.5943346787617609,
                    0.3744526925901594,
                    1.0,
                    -1.051462224238267,
                    0.3249196962329061,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -0.5443197859646327,
                    0.5265652055284296,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -1.7071344057278222,
                    0.8051912365191805,
                ],
            ],
        );
        close_sos(
            &design(&bw(Band::Bandstop(5.0, 20.0), 5), 100.0)
                .unwrap()
                .sos,
            &[
                [
                    0.20188501386988633,
                    -0.32043370828821705,
                    0.20188501386988633,
                    1.0,
                    -0.6201902254923083,
                    0.32260000414596335,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -1.051462224238267,
                    0.3249196962329061,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -1.5308950037330553,
                    0.6472976048244168,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -0.5479092107300648,
                    0.6809151460622139,
                ],
                [
                    1.0,
                    -1.5872089866696824,
                    1.0,
                    1.0,
                    -1.7856502036760333,
                    0.8811670638696278,
                ],
            ],
        );
    }

    fn close_sos(got: &Sos, want: &[[f64; 6]]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            for (a, b) in g.iter().zip(w) {
                assert!(
                    (a - b).abs() <= 1e-13 * b.abs().max(1e-3),
                    "{got:?} != {want:?}"
                );
            }
        }
    }

    #[test]
    fn low_corner_above_nyquist() {
        let e = design(&bw(Band::Bandpass(60.0, 40.0), 2), 100.0).unwrap_err();
        assert!(e.to_string().contains("above Nyquist"));
    }

    #[test]
    fn subnormal_sampling_rates_are_rejected() {
        // Found by fuzzing: 0.5 * 5e-324 is 0, so freq / fe is NaN.
        let e = design(&bw(Band::Lowpass(0.0), 8), 5e-324).unwrap_err();
        assert!(e.to_string().contains("not finite"));
        assert!(zpk2sos(vec![C::real(f64::NAN)], vec![C::real(0.5)], 1.0).is_err());
    }
}
