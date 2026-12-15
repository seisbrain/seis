//! The taper windows of ``Trace.taper``: SciPy's ``scipy.signal.windows``
//! (symmetric by default, ``sym=False`` for periodic) and ObsPy's
//! ``cosine_taper``.

use std::f64::consts::PI;

use crate::error::{Result, WaveformError};

/// A window type with its parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Window {
    /// ``barthann``
    Barthann,
    /// ``bartlett``
    Bartlett,
    /// ``blackman``
    Blackman,
    /// ``blackmanharris``
    Blackmanharris,
    /// ``bohman``
    Bohman,
    /// ``boxcar``
    Boxcar,
    /// ObsPy's ``cosine_taper`` with ``p = 1`` (as ``Trace.taper`` calls it;
    /// [`cosine_taper`] takes any fraction).
    Cosine {
        /// Half-cosine (``True``, the default) or quarter-cosine taper.
        halfcosine: bool,
        /// SAC's convention: the second and third indices are already
        /// tapered.
        sactaper: bool,
    },
    /// ``flattop``
    Flattop,
    /// ``gaussian`` with standard deviation ``std`` (samples).
    Gaussian {
        /// Standard deviation in samples.
        std: f64,
    },
    /// ``general_gaussian`` with shape ``p`` and width ``sig``.
    GeneralGaussian {
        /// Shape parameter (1 is a Gaussian).
        p: f64,
        /// Standard deviation in samples.
        sig: f64,
    },
    /// ``hamming``
    Hamming,
    /// ``hann``
    Hann,
    /// ``kaiser`` with shape ``beta``.
    Kaiser {
        /// Shape parameter.
        beta: f64,
    },
    /// ``nuttall``
    Nuttall,
    /// ``parzen``
    Parzen,
    /// ``triang``
    Triang,
}

/// ``np.linspace(start, stop, num)``.
pub(crate) fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let div = num.saturating_sub(1) as f64;
    let delta = stop - start;
    if num == 1 {
        // numpy: an undefined step; y = [0] * delta + start.
        return vec![0.0 * delta + start];
    }
    let step = delta / div;
    let mut y: Vec<f64> = if step == 0.0 {
        (0..num).map(|i| i as f64 / div * delta + start).collect()
    } else {
        (0..num).map(|i| i as f64 * step + start).collect()
    };
    y[num - 1] = stop;
    y
}

fn general_cosine(m: usize, a: &[f64]) -> Vec<f64> {
    let fac = linspace(-PI, PI, m);
    let mut w = Vec::new();
    crate::par::map_into(&fac, &mut w, |f| {
        let mut w = 0.0;
        for (k, &ak) in a.iter().enumerate() {
            w += ak * (k as f64 * f).cos();
        }
        w
    });
    w
}

/// The modified Bessel function of the first kind of order 0 (power
/// series; every term is positive, so it is accurate to a few ulp).
fn i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut term, mut sum, mut k) = (1.0_f64, 1.0_f64, 1.0_f64);
    loop {
        term *= q / (k * k);
        sum += term;
        if term <= sum * 1e-17 || !sum.is_finite() {
            return sum;
        }
        k += 1.0;
    }
}

/// ObsPy's ``cosine_taper(npts, p, halfcosine=..., sactaper=...)``
/// (``obspy.signal.invsim``): `p` is the tapered fraction of the trace,
/// half at each end, in [0, 1] (checked by the caller; ObsPy raises
/// ``ValueError`` outside). For one sample, where ObsPy's numpy slices fail
/// to broadcast, the single value is the taper's end value (about 6e-17).
#[must_use]
pub fn cosine_taper(npts: usize, p: f64, halfcosine: bool, sactaper: bool) -> Vec<f64> {
    let mut w = vec![1.0; npts];
    cosine_taper_apply(&mut w, p, halfcosine, sactaper);
    w
}

/// Multiplies `data` by [`cosine_taper`]`(data.len(), ...)` without
/// building it: the window is exactly 1 between the tapered ends, so only
/// the ends are touched (with the window's numpy assignment order: later
/// ranges overwrite earlier ones, samples outside every range are 0).
pub fn cosine_taper_apply(data: &mut [f64], p: f64, halfcosine: bool, sactaper: bool) {
    debug_assert!(
        (0.0..=1.0).contains(&p),
        "taper fraction {p} outside [0, 1]"
    );
    let npts = data.len();
    let n = npts as i64;
    // int(npts * p / 2.0), rounded half up except for p of 0 or 1.
    let frac = if p == 0.0 || p == 1.0 {
        (npts as f64 * p / 2.0) as i64
    } else {
        (npts as f64 * p / 2.0 + 0.5) as i64
    };
    let (idx1, mut idx2, mut idx3, idx4) = (0_i64, frac - 1, n - frac, n - 1);
    if sactaper {
        idx2 += 1;
        idx3 -= 1;
    }
    if idx1 == idx2 {
        idx2 += 1;
    }
    if idx3 == idx4 {
        idx3 -= 1;
    }
    // numpy slice assignment with Python slice semantics.
    let range = |a: i64, b: i64| crate::pyslice::range(npts, Some(a), Some(b));
    let (head, middle, tail) = (
        range(idx1, idx2 + 1),
        range(idx2 + 1, idx3),
        range(idx3, idx4 + 1),
    );
    let head_value = |i: usize| {
        let x = i as f64;
        if halfcosine {
            0.5 * (1.0 - (PI * (x - idx1 as f64) / (idx2 - idx1) as f64).cos())
        } else {
            (-(PI / 2.0 * (idx2 as f64 - x) / (idx2 - idx1) as f64)).cos()
        }
    };
    let tail_value = |i: usize| {
        let x = i as f64;
        if halfcosine {
            0.5 * (1.0 + (PI * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos())
        } else {
            (PI / 2.0 * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos()
        }
    };
    for i in head.clone() {
        if !middle.contains(&i) && !tail.contains(&i) {
            data[i] *= head_value(i);
        }
    }
    for i in tail.clone() {
        data[i] *= tail_value(i);
    }
    // Samples no range covers are 0 (only for tiny or degenerate tapers).
    let mut spans = [head, middle, tail];
    spans.sort_by_key(|r| r.start);
    let mut covered = 0;
    for r in spans {
        if r.start > covered {
            data[covered..r.start].iter_mut().for_each(|x| *x *= 0.0);
        }
        covered = covered.max(r.end);
    }
    data[covered..].iter_mut().for_each(|x| *x *= 0.0);
}

impl Window {
    /// The window of `m` points; `sym = false` gives the periodic window
    /// (SciPy's ``sym=False``; ignored by ``cosine``).
    pub fn values(&self, m: usize, sym: bool) -> Vec<f64> {
        if let Self::Cosine {
            halfcosine,
            sactaper,
        } = *self
        {
            return cosine_taper(m, 1.0, halfcosine, sactaper);
        }
        if m <= 1 {
            return vec![1.0; m];
        }
        let mm = if sym { m } else { m + 1 };
        let mf = mm as f64;
        let n = || (0..mm).map(|i| i as f64);
        let mut w: Vec<f64> = match *self {
            Self::Boxcar => vec![1.0; mm],
            Self::Hann => general_cosine(mm, &[0.5, 0.5]),
            Self::Hamming => general_cosine(mm, &[0.54, 0.46]),
            Self::Blackman => general_cosine(mm, &[0.42, 0.5, 0.08]),
            Self::Nuttall => {
                general_cosine(mm, &[0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1])
            }
            Self::Blackmanharris => general_cosine(mm, &[0.358_75, 0.488_29, 0.141_28, 0.011_68]),
            Self::Flattop => general_cosine(
                mm,
                &[
                    0.215_578_95,
                    0.416_631_58,
                    0.277_263_158,
                    0.083_578_947,
                    0.006_947_368,
                ],
            ),
            Self::Triang => {
                let half = mm.div_ceil(2);
                let w: Vec<f64> = (1..=half)
                    .map(|k| {
                        let k = k as f64;
                        if mm % 2 == 0 {
                            (2.0 * k - 1.0) / mf
                        } else {
                            2.0 * k / (mf + 1.0)
                        }
                    })
                    .collect();
                let tail = if mm % 2 == 0 { half } else { half - 1 };
                let mut out = w.clone();
                out.extend(w[..tail].iter().rev());
                out
            }
            Self::Parzen => n()
                .map(|i| {
                    let a = (i - (mf - 1.0) / 2.0).abs();
                    let r = a / (mf / 2.0);
                    if a <= (mf - 1.0) / 4.0 {
                        1.0 - 6.0 * (r * r) + 6.0 * r.powf(3.0)
                    } else {
                        2.0 * (1.0 - r).powf(3.0)
                    }
                })
                .collect(),
            Self::Bohman => {
                let fac = linspace(-1.0, 1.0, mm);
                let mut w = vec![0.0; mm];
                for i in 1..mm - 1 {
                    let f = fac[i].abs();
                    w[i] = (1.0 - f) * (PI * f).cos() + 1.0 / PI * (PI * f).sin();
                }
                w
            }
            Self::Bartlett => n()
                .map(|i| {
                    if i <= (mf - 1.0) / 2.0 {
                        2.0 * i / (mf - 1.0)
                    } else {
                        2.0 - 2.0 * i / (mf - 1.0)
                    }
                })
                .collect(),
            Self::Barthann => n()
                .map(|i| {
                    let fac = (i / (mf - 1.0) - 0.5).abs();
                    0.62 - 0.48 * fac + 0.38 * (2.0 * PI * fac).cos()
                })
                .collect(),
            Self::Kaiser { beta } => {
                let alpha = (mf - 1.0) / 2.0;
                let d = i0(beta);
                n().map(|i| {
                    let r = (i - alpha) / alpha;
                    i0(beta * (1.0 - r * r).sqrt()) / d
                })
                .collect()
            }
            Self::Gaussian { std } => {
                let sig2 = 2.0 * std * std;
                n().map(|i| {
                    let x = i - (mf - 1.0) / 2.0;
                    (-(x * x) / sig2).exp()
                })
                .collect()
            }
            Self::GeneralGaussian { p, sig } => n()
                .map(|i| {
                    let x = i - (mf - 1.0) / 2.0;
                    (-0.5 * (x / sig).abs().powf(2.0 * p)).exp()
                })
                .collect(),
            Self::Cosine { .. } => unreachable!("handled above"),
        };
        if !sym {
            w.pop();
        }
        w
    }

    /// The window named as in ObsPy's ``taper`` entry points, with its
    /// parameters (``None`` where it takes none or one is missing).
    pub fn from_name(name: &str, params: &WindowParams) -> Result<Self> {
        let need = |v: Option<f64>, what: &str| {
            v.ok_or_else(|| WaveformError::invalid(format!("taper type '{name}' needs '{what}'")))
        };
        Ok(match name {
            "barthann" => Self::Barthann,
            "bartlett" => Self::Bartlett,
            "blackman" => Self::Blackman,
            "blackmanharris" => Self::Blackmanharris,
            "bohman" => Self::Bohman,
            "boxcar" => Self::Boxcar,
            "cosine" => Self::Cosine {
                halfcosine: params.halfcosine,
                sactaper: params.sactaper,
            },
            "flattop" => Self::Flattop,
            "gaussian" => Self::Gaussian {
                std: need(params.std, "std")?,
            },
            "general_gaussian" => Self::GeneralGaussian {
                p: need(params.p, "p")?,
                sig: need(params.sig, "sig")?,
            },
            "hamming" => Self::Hamming,
            "hann" => Self::Hann,
            "kaiser" => Self::Kaiser {
                beta: need(params.beta, "beta")?,
            },
            "nuttall" => Self::Nuttall,
            "parzen" => Self::Parzen,
            "triang" => Self::Triang,
            other => {
                return Err(WaveformError::invalid(format!(
                    "unknown taper type '{other}'"
                )));
            }
        })
    }
}

/// Parameters of the windows that take any (see [`Window::from_name`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowParams {
    /// ``gaussian`` standard deviation.
    pub std: Option<f64>,
    /// ``general_gaussian`` shape.
    pub p: Option<f64>,
    /// ``general_gaussian`` width.
    pub sig: Option<f64>,
    /// ``kaiser`` shape.
    pub beta: Option<f64>,
    /// ``cosine``: half-cosine taper.
    pub halfcosine: bool,
    /// ``cosine``: SAC convention.
    pub sactaper: bool,
}

impl Default for WindowParams {
    fn default() -> Self {
        Self {
            std: None,
            p: None,
            sig: None,
            beta: None,
            halfcosine: true,
            sactaper: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_abs_diff_eq!(*x, *y, epsilon = 1e-12);
        }
    }

    #[test]
    fn known_windows() {
        // Values from scipy.signal.windows 1.18.
        close(&Window::Hann.values(5, true), &[0.0, 0.5, 1.0, 0.5, 0.0]);
        close(&Window::Hann.values(4, false), &[0.0, 0.5, 1.0, 0.5]);
        close(&Window::Triang.values(4, true), &[0.25, 0.75, 0.75, 0.25]);
        close(
            &Window::Triang.values(5, true),
            &[1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0],
        );
        close(
            &Window::Bartlett.values(5, true),
            &[0.0, 0.5, 1.0, 0.5, 0.0],
        );
        close(&Window::Boxcar.values(3, true), &[1.0; 3]);
        close(&Window::Bohman.values(3, true), &[0.0, 1.0, 0.0]);
        close(&Window::Kaiser { beta: 0.0 }.values(4, true), &[1.0; 4]);
        close(&Window::Hann.values(1, true), &[1.0]);
        assert!(Window::Hann.values(0, true).is_empty());
        close(
            &Window::Cosine {
                halfcosine: true,
                sactaper: false,
            }
            .values(2, true),
            &[1.0, 0.0],
        );
        close(
            &Window::Cosine {
                halfcosine: true,
                sactaper: false,
            }
            .values(5, true),
            &[0.0, 1.0, 1.0, 1.0, 0.0],
        );
        assert_abs_diff_eq!(i0(1.0), 1.266_065_877_752_008_4, epsilon = 1e-15);
        assert_abs_diff_eq!(i0(20.0) / 4.355_828_255_955_353e7, 1.0, epsilon = 1e-14);
    }

    #[test]
    fn names() {
        let p = WindowParams::default();
        assert_eq!(Window::from_name("hann", &p).unwrap(), Window::Hann);
        assert!(Window::from_name("kaiser", &p).is_err());
        assert!(Window::from_name("chebwin", &p).is_err());
        let p = WindowParams {
            beta: Some(2.0),
            ..p
        };
        assert_eq!(
            Window::from_name("kaiser", &p).unwrap(),
            Window::Kaiser { beta: 2.0 }
        );
    }

    #[test]
    fn linspace_matches_numpy() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(2.0, 2.0, 3), vec![2.0; 3]);
        assert_eq!(linspace(0.0, 1.0, 1), vec![0.0]);
        assert!(linspace(0.0, 1.0, 0).is_empty());
    }

    #[test]
    fn more_windows_match_scipy() {
        // scipy.signal.windows 1.18 (sym=True for 7 points, False for 6).
        close(
            &Window::Barthann.values(7, true),
            &[
                0.0,
                0.2699999999999999,
                0.73,
                1.0,
                0.7300000000000002,
                0.2699999999999999,
                0.0,
            ],
        );
        close(
            &Window::Barthann.values(6, false),
            &[
                0.0,
                0.2699999999999999,
                0.73,
                1.0,
                0.7300000000000002,
                0.2699999999999999,
            ],
        );
        close(
            &Window::Blackman.values(7, true),
            &[
                -1.3877787807814457e-17,
                0.1299999999999999,
                0.6299999999999999,
                0.9999999999999999,
                0.6300000000000002,
                0.1300000000000002,
                -1.3877787807814457e-17,
            ],
        );
        close(
            &Window::Blackman.values(6, false),
            &[
                -1.3877787807814457e-17,
                0.1299999999999999,
                0.6299999999999999,
                0.9999999999999999,
                0.6300000000000002,
                0.1300000000000002,
            ],
        );
        close(
            &Window::Blackmanharris.values(7, true),
            &[
                6.0000000000001025e-05,
                0.05564499999999996,
                0.5205749999999999,
                1.0,
                0.5205750000000002,
                0.05564500000000015,
                6.0000000000001025e-05,
            ],
        );
        close(
            &Window::Blackmanharris.values(6, false),
            &[
                6.0000000000001025e-05,
                0.05564499999999996,
                0.5205749999999999,
                1.0,
                0.5205750000000002,
                0.05564500000000015,
            ],
        );
        close(
            &Window::Flattop.values(7, true),
            &[
                -0.0004210510000000013,
                -0.05126315599999999,
                0.19821052999999986,
                1.000000003,
                0.1982105300000003,
                -0.05126315600000008,
                -0.0004210510000000013,
            ],
        );
        close(
            &Window::Flattop.values(6, false),
            &[
                -0.0004210510000000013,
                -0.05126315599999999,
                0.19821052999999986,
                1.000000003,
                0.1982105300000003,
                -0.05126315600000008,
            ],
        );
        close(
            &Window::Hamming.values(7, true),
            &[
                0.08000000000000007,
                0.30999999999999994,
                0.77,
                1.0,
                0.7700000000000002,
                0.31000000000000033,
                0.08000000000000007,
            ],
        );
        close(
            &Window::Hamming.values(6, false),
            &[
                0.08000000000000007,
                0.30999999999999994,
                0.77,
                1.0,
                0.7700000000000002,
                0.31000000000000033,
            ],
        );
        close(
            &Window::Nuttall.values(7, true),
            &[
                0.0003628000000000381,
                0.06133449999999996,
                0.5292298,
                1.0,
                0.5292298000000003,
                0.06133450000000015,
                0.0003628000000000381,
            ],
        );
        close(
            &Window::Nuttall.values(6, false),
            &[
                0.0003628000000000381,
                0.06133449999999996,
                0.5292298,
                1.0,
                0.5292298000000003,
                0.06133450000000015,
            ],
        );
        close(
            &Window::Parzen.values(7, true),
            &[
                0.0058309037900874695,
                0.15743440233236156,
                0.6501457725947521,
                1.0,
                0.6501457725947521,
                0.15743440233236156,
                0.0058309037900874695,
            ],
        );
        close(
            &Window::Parzen.values(6, false),
            &[
                0.0058309037900874695,
                0.15743440233236156,
                0.6501457725947521,
                1.0,
                0.6501457725947521,
                0.15743440233236156,
            ],
        );
        close(
            &Window::Gaussian { std: 1.5 }.values(7, true),
            &[
                0.1353352832366127,
                0.41111229050718745,
                0.8007374029168081,
                1.0,
                0.8007374029168081,
                0.41111229050718745,
                0.1353352832366127,
            ],
        );
        close(
            &Window::Gaussian { std: 1.5 }.values(6, false),
            &[
                0.1353352832366127,
                0.41111229050718745,
                0.8007374029168081,
                1.0,
                0.8007374029168081,
                0.41111229050718745,
            ],
        );
        close(
            &Window::GeneralGaussian { p: 1.5, sig: 2.0 }.values(7, true),
            &[
                0.18498139990730428,
                0.6065306597126334,
                0.9394130628134758,
                1.0,
                0.9394130628134758,
                0.6065306597126334,
                0.18498139990730428,
            ],
        );
        close(
            &Window::GeneralGaussian { p: 1.5, sig: 2.0 }.values(6, false),
            &[
                0.18498139990730428,
                0.6065306597126334,
                0.9394130628134758,
                1.0,
                0.9394130628134758,
                0.6065306597126334,
            ],
        );
        close(
            &Window::Kaiser { beta: 4.0 }.values(7, true),
            &[
                0.08848052607644988,
                0.42541136047056394,
                0.8216091340006108,
                1.0,
                0.8216091340006108,
                0.42541136047056394,
                0.08848052607644988,
            ],
        );
        close(
            &Window::Kaiser { beta: 4.0 }.values(6, false),
            &[
                0.08848052607644988,
                0.42541136047056394,
                0.8216091340006108,
                1.0,
                0.8216091340006108,
                0.42541136047056394,
            ],
        );
        close(
            &Window::Bohman.values(7, true),
            &[
                0.0,
                0.10899778104422927,
                0.6089977810442293,
                1.0,
                0.6089977810442295,
                0.10899778104422961,
                0.0,
            ],
        );
        close(
            &Window::Bohman.values(6, false),
            &[
                0.0,
                0.10899778104422927,
                0.6089977810442293,
                1.0,
                0.6089977810442295,
                0.10899778104422961,
            ],
        );
    }

    #[test]
    fn cosine_taper_fractions_match_obspy() {
        // obspy.signal.invsim.cosine_taper(n, p, sactaper=True,
        // halfcosine=False), as Trace.remove_response calls it.
        let e = f64::from_bits(0x3c91_a626_3314_5c07); // cos(-pi / 2)
        let h = f64::from_bits(0x3fe0_0000_0000_0001);
        let r = f64::from_bits(0x3feb_b67a_e858_4cab);
        let q = f64::from_bits(0x3fe6_a09e_667f_3bcd);
        let mut want = vec![1.0; 20];
        want[..3].copy_from_slice(&[e, h, r]);
        want[17..].copy_from_slice(&[r, h, e]);
        assert_eq!(cosine_taper(20, 0.3, false, true), want);
        let ends = |n: usize| {
            let mut w = vec![1.0; n];
            w[0] = e;
            w[n - 1] = e;
            w
        };
        assert_eq!(cosine_taper(10, 0.05, false, true), ends(10));
        assert_eq!(cosine_taper(7, 0.0, false, true), ends(7));
        assert_eq!(cosine_taper(9, 0.25, false, true), ends(9));
        assert_eq!(
            cosine_taper(6, 0.5, false, true),
            vec![e, q, 1.0, 1.0, q, e]
        );
        // One sample: ObsPy's slices fail to broadcast; the end value.
        assert_eq!(cosine_taper(1, 0.05, false, true), vec![e]);
    }

    /// ObsPy's ``cosine_taper`` built as numpy does: zeros, then the three
    /// slice assignments in order.
    fn cosine_taper_reference(npts: usize, p: f64, halfcosine: bool, sactaper: bool) -> Vec<f64> {
        let n = npts as i64;
        let frac = if p == 0.0 || p == 1.0 {
            (npts as f64 * p / 2.0) as i64
        } else {
            (npts as f64 * p / 2.0 + 0.5) as i64
        };
        let (idx1, mut idx2, mut idx3, idx4) = (0_i64, frac - 1, n - frac, n - 1);
        if sactaper {
            idx2 += 1;
            idx3 -= 1;
        }
        if idx1 == idx2 {
            idx2 += 1;
        }
        if idx3 == idx4 {
            idx3 -= 1;
        }
        let mut w = vec![0.0; npts];
        let range = |a: i64, b: i64| crate::pyslice::range(npts, Some(a), Some(b));
        for i in range(idx1, idx2 + 1) {
            let x = i as f64;
            w[i] = if halfcosine {
                0.5 * (1.0 - (PI * (x - idx1 as f64) / (idx2 - idx1) as f64).cos())
            } else {
                (-(PI / 2.0 * (idx2 as f64 - x) / (idx2 - idx1) as f64)).cos()
            };
        }
        for i in range(idx2 + 1, idx3) {
            w[i] = 1.0;
        }
        for i in range(idx3, idx4 + 1) {
            let x = i as f64;
            w[i] = if halfcosine {
                0.5 * (1.0 + (PI * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos())
            } else {
                (PI / 2.0 * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos()
            };
        }
        w
    }

    #[test]
    fn cosine_taper_in_place_matches_the_full_window() {
        for npts in 0..60 {
            for p in [0.0, 0.01, 0.05, 0.1, 0.25, 0.33, 0.5, 0.75, 0.99, 1.0] {
                for (halfcosine, sactaper) in
                    [(false, true), (true, false), (false, false), (true, true)]
                {
                    let want = cosine_taper_reference(npts, p, halfcosine, sactaper);
                    let data: Vec<f64> = (0..npts).map(|i| 1.5 + i as f64).collect();
                    let mut got = data.clone();
                    cosine_taper_apply(&mut got, p, halfcosine, sactaper);
                    let expect: Vec<f64> = data.iter().zip(&want).map(|(x, w)| x * w).collect();
                    assert_eq!(got, expect, "{npts} {p} {halfcosine} {sactaper}");
                    assert_eq!(cosine_taper(npts, p, halfcosine, sactaper), want);
                }
            }
        }
    }

    #[test]
    fn cosine_taper_options_match_obspy() {
        // obspy.signal.invsim.cosine_taper(n, p=1.0, halfcosine, sactaper).
        close(
            &cosine_taper(10, 1.0, false, false),
            &[
                6.123233995736766e-17,
                0.38268343236508984,
                std::f64::consts::FRAC_1_SQRT_2,
                0.9238795325112867,
                1.0,
                1.0,
                0.9238795325112867,
                std::f64::consts::FRAC_1_SQRT_2,
                0.38268343236508984,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(10, 1.0, true, true),
            &[
                0.0,
                0.09549150281252627,
                0.3454915028125263,
                0.6545084971874737,
                1.0,
                0.9045084971874737,
                0.6545084971874737,
                0.34549150281252633,
                0.09549150281252633,
                0.0,
            ],
        );
        close(
            &cosine_taper(10, 1.0, false, true),
            &[
                6.123233995736766e-17,
                0.30901699437494745,
                0.5877852522924731,
                0.8090169943749475,
                1.0,
                0.9510565162951535,
                0.8090169943749475,
                0.5877852522924731,
                0.30901699437494745,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(11, 1.0, false, false),
            &[
                6.123233995736766e-17,
                0.38268343236508984,
                std::f64::consts::FRAC_1_SQRT_2,
                0.9238795325112867,
                1.0,
                1.0,
                1.0,
                0.9238795325112867,
                std::f64::consts::FRAC_1_SQRT_2,
                0.38268343236508984,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(11, 1.0, true, true),
            &[
                0.0,
                0.09549150281252627,
                0.3454915028125263,
                0.6545084971874737,
                0.9045084971874737,
                1.0,
                0.9045084971874737,
                0.6545084971874737,
                0.34549150281252633,
                0.09549150281252633,
                0.0,
            ],
        );
        close(
            &cosine_taper(11, 1.0, false, true),
            &[
                6.123233995736766e-17,
                0.30901699437494745,
                0.5877852522924731,
                0.8090169943749475,
                0.9510565162951535,
                1.0,
                0.9510565162951535,
                0.8090169943749475,
                0.5877852522924731,
                0.30901699437494745,
                6.123233995736766e-17,
            ],
        );
    }

    #[test]
    fn every_name_is_known() {
        let params = WindowParams {
            std: Some(1.0),
            p: Some(1.0),
            sig: Some(1.0),
            beta: Some(1.0),
            ..WindowParams::default()
        };
        for name in [
            "barthann",
            "bartlett",
            "blackman",
            "blackmanharris",
            "bohman",
            "boxcar",
            "cosine",
            "flattop",
            "gaussian",
            "general_gaussian",
            "hamming",
            "hann",
            "kaiser",
            "nuttall",
            "parzen",
            "triang",
        ] {
            assert_eq!(
                Window::from_name(name, &params)
                    .unwrap()
                    .values(4, true)
                    .len(),
                4
            );
        }
        for name in ["gaussian", "general_gaussian", "kaiser"] {
            assert!(Window::from_name(name, &WindowParams::default()).is_err());
        }
    }
}
