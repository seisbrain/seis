//! The Baer & Kradolfer (1987) P picker, translated from ObsPy's
//! ``pk_mbaer.c`` (A. Rietbrock and J. Wassermann, after M. Baer's Fortran)
//! in double precision.
//!
//! The characteristic function is the envelope `E = (y² + ω y'²)²`
//! (`ω = Σy² / Σy'²`, updated each sample) standardized by its running mean
//! and standard deviation, which are updated while it stays below
//! `update_threshold` (and always over the first `2 · noise_window`
//! samples). A trigger starts where it exceeds `trigger_threshold`
//! (after the first `2 · noise_window` samples) and becomes the pick once
//! it has lasted at least `min_up` samples without dropping below the
//! threshold for more than `max_down` samples (the bonus samples of the
//! Fortran original for very strong values are commented out in
//! ``pk_mbaer.c``, and left out here too). Only the first pick of a trace is returned.

use crate::error::{PickError, check_finite, positive};

/// Parameters in samples, as ObsPy's ``pk_baer`` takes them.
#[derive(Clone, Debug, PartialEq)]
pub struct BaerParams {
    /// ``tdownmax``: samples the function may stay below the trigger
    /// threshold before the trigger is examined.
    pub max_down: usize,
    /// ``tupevent``: samples a trigger must last to become a pick.
    pub min_up: usize,
    /// ``thr1``: trigger threshold.
    pub trigger_threshold: f64,
    /// ``thr2``: the mean and deviation are updated while the function is
    /// below this.
    pub update_threshold: f64,
    /// ``preset_len``: samples of the initial noise estimate.
    pub noise_window: usize,
    /// ``p_dur``: samples after the trigger over which the maximum
    /// amplitude is taken.
    pub amplitude_window: usize,
}

/// The pick of [`baer`].
#[derive(Clone, Debug, PartialEq)]
pub struct BaerPick {
    /// Sample of the pick (ObsPy returns one more).
    pub index: usize,
    /// First motion: 1 up, -1 down, 0 none.
    pub polarity: i8,
    /// Quality class 0 (best) to 4 from `amplitude_ratio`.
    pub quality: u8,
    /// Largest amplitude from the start of the trace to `amplitude_window`
    /// after the pick, divided by the largest up to and including the first
    /// sample above the trigger threshold (amplitudes rounded as
    /// pk_mbaer.c's; infinite or NaN when the latter is 0).
    pub amplitude_ratio: f64,
}

impl BaerPick {
    /// Impulsive onset (quality 0 or 1), ObsPy's leading ``I``.
    pub fn impulsive(&self) -> bool {
        self.quality <= 1
    }
}

/// Quality class of an amplitude ratio (pk_mbaer.c's last character).
fn quality(ratio: f64) -> u8 {
    match ratio {
        r if r > 8.0 => 0,
        r if r > 6.0 => 1,
        r if r > 4.0 => 2,
        r if r > 1.5 => 3,
        _ => 4,
    }
}

/// The Baer-Kradolfer pick of `x` (sampling rate `sampling_rate`, Hz) and,
/// when `cf` is given (of the data's length), the characteristic function
/// up to the pick (0 after it, and at sample 0, which the picker skips).
pub fn baer(
    x: &[f64],
    sampling_rate: f64,
    p: &BaerParams,
    cf: Option<&mut [f64]>,
) -> Result<Option<BaerPick>, PickError> {
    check_finite("data", x)?;
    // The picker does not depend on the scale of the data, but the fourth
    // powers in its envelope overflow or underflow far from unit scale.
    let x = &*crate::util::safely_scaled(x);
    let sps = positive("sampling_rate", sampling_rate)?;
    let thr1 = crate::error::finite("trigger_threshold", p.trigger_threshold)?;
    let thr2 = crate::error::finite("update_threshold", p.update_threshold)?;
    let mut sink = Vec::new();
    let cf = match cf {
        Some(cf) if cf.len() != x.len() => {
            return Err(PickError::LengthMismatch {
                name: "cf",
                got: cf.len(),
                expected: x.len(),
            });
        }
        Some(cf) => {
            cf.fill(0.0);
            cf
        }
        None => {
            sink.resize(x.len(), 0.0);
            &mut sink[..]
        }
    };
    if x.len() < 2 {
        return Ok(None);
    }
    // Samples 1 ..= npts, as the C code (the first sample is skipped).
    let npts = x.len() - 1;
    let scale = x[1..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let amp_of = |v: f64| {
        if scale > 0.0 {
            (256.0 * v / scale + 0.5).trunc().abs()
        } else {
            0.0
        }
    };

    // preset(): the first `noise_window` samples (at most the data).
    let n = p.noise_window.min(npts);
    let mut ysv = x[1];
    let mut rawold = ysv;
    let mut sumx = ysv;
    let (mut y2, mut yt) = (0.0, 0.0);
    for &v in x.iter().take(n + 1).skip(2) {
        let dy = (v - ysv) * sps;
        ysv = v;
        sumx += ysv;
        y2 += v * v;
        yt += dy * dy;
    }
    let nf = n as f64;
    // pk_mbaer.c's expression, misplaced parenthesis included; it only
    // scales the function's first value.
    let mut sdev = if n > 0 && (nf * y2 - sumx * sumx) / (nf * nf) > 0.0 {
        (nf * y2 - sumx * sumx).sqrt() / (nf * nf)
    } else {
        1.0
    };
    let mut omega = if yt > 0.0 { y2 / yt } else { 1.0 };
    let len2 = 2 * p.noise_window;
    let (mut ssx, mut ssx2, mut mean, mut num) = (0.0, 0.0, 0.0, 0.0);
    let (mut amp, mut pamp, mut noise) = (0.0f64, 0.0, 0.0);
    let (mut itar, mut ipkflg, mut dtime, mut end_dur) = (0usize, 0usize, 0usize, 0usize);
    let mut ifrst = 0i8;
    let mut edev = 0.0;
    let pick = |itar: usize, ifrst: i8, pamp: f64, noise: f64| {
        let ratio = pamp / noise;
        BaerPick {
            index: itar,
            polarity: -ifrst,
            quality: quality(ratio),
            amplitude_ratio: ratio,
        }
    };
    for i in 1..=npts {
        let rdat = x[i];
        let rdif = (rdat - rawold) * sps;
        rawold = rdat;
        let (rda2, rdi2) = (rdat * rdat, rdif * rdif);
        y2 += rda2;
        yt += rdi2;
        let mut edat = rda2 + omega * rdi2;
        edat *= edat;
        omega = if yt > 0.0 { y2 / yt } else { 1.0 };
        if sdev > 0.0 {
            edev = (edat - mean) / sdev;
        }
        cf[i] = edev;
        amp = amp.max(amp_of(x[i]));
        if i <= end_dur {
            pamp = amp;
        }
        if edev > thr1 && i > len2 {
            if ipkflg == 0 {
                itar = i;
                ipkflg = 1;
                end_dur = itar.saturating_add(p.amplitude_window);
                if noise == 0.0 {
                    noise = amp;
                }
                if rdif < 0.0 {
                    ifrst = 1;
                }
                if rdif > 0.0 {
                    ifrst = -1;
                }
            }
            dtime = 0;
        } else if ipkflg != 0 {
            dtime += 1;
            if dtime > p.max_down {
                // itrm = i - itar - dtime + ipkflg, never negative here.
                if i + ipkflg >= itar + dtime + p.min_up {
                    return Ok(Some(pick(itar, ifrst, pamp, noise)));
                }
                itar = 0;
                ipkflg = 0;
            }
        }
        if edev < thr2 || i <= len2 {
            ssx += edat;
            ssx2 += edat * edat;
            let sum = num + 1.0;
            let v = (sum * ssx2 - ssx * ssx) / (sum * sum);
            sdev = if v >= 0.0 { v.sqrt() } else { 1.0 };
            mean = ssx / sum;
            num = sum;
        }
    }
    // A trigger still on at the end of the data.
    let i = npts + 1;
    if itar != 0 && i + ipkflg >= itar + dtime + p.min_up {
        return Ok(Some(pick(itar, ifrst, pamp, noise)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn params() -> BaerParams {
        BaerParams {
            max_down: 20,
            min_up: 60,
            trigger_threshold: 7.0,
            update_threshold: 12.0,
            noise_window: 100,
            amplitude_window: 100,
        }
    }

    fn event(sign: f64) -> Vec<f64> {
        let mut x: Vec<f64> = (0..3000)
            .map(|i| ((i * 7919) % 211) as f64 / 211.0 - 0.5)
            .collect();
        for (k, v) in x[2000..].iter_mut().enumerate() {
            *v += sign * 50.0 * (k as f64 * 0.3 + 0.5).sin();
        }
        x
    }

    #[test]
    fn picks_the_first_signal_sample() {
        let x = event(1.0);
        let mut cf = vec![0.0; x.len()];
        let pk = baer(&x, 100.0, &params(), Some(&mut cf)).unwrap().unwrap();
        assert_eq!(pk.index, 2000);
        assert_eq!(pk.polarity, 1);
        // The noise amplitude includes the trigger sample, as pk_mbaer.c.
        assert!(pk.quality <= 4 && pk.amplitude_ratio > 1.0);
        assert_eq!(pk.impulsive(), pk.quality <= 1);
        assert!(cf[2000] > 7.0 && cf[0] == 0.0);
        let pk = baer(&event(-1.0), 100.0, &params(), None).unwrap().unwrap();
        assert_eq!(pk.polarity, -1);
    }

    #[test]
    fn scale_does_not_change_the_pick() {
        let x = event(1.0);
        let mut want = vec![0.0; x.len()];
        let pick = baer(&x, 100.0, &params(), Some(&mut want)).unwrap();
        assert!(pick.is_some());
        for k in [-300, 300] {
            let y: Vec<f64> = x.iter().map(|v| v * 2f64.powi(k)).collect();
            let mut got = vec![0.0; x.len()];
            assert_eq!(baer(&y, 100.0, &params(), Some(&mut got)).unwrap(), pick);
            // The first values depend on the scale (pk_mbaer.c's initial
            // deviation is not a fourth power); the rest do not.
            assert_eq!(got[3..], want[3..]);
        }
    }

    #[test]
    fn quality_classes() {
        let q: Vec<u8> = [9.0, 7.0, 5.0, 2.0, 1.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .map(quality)
            .collect();
        assert_eq!(q, [0, 1, 2, 3, 4, 4, 0]);
    }

    #[test]
    fn trigger_at_the_end_and_none() {
        let mut x = event(1.0);
        x.truncate(2070);
        let pk = baer(&x, 100.0, &params(), None).unwrap().unwrap();
        assert_eq!(pk.index, 2000);
        x.truncate(2005);
        assert_eq!(baer(&x, 100.0, &params(), None).unwrap(), None);
        assert_eq!(baer(&[1.0], 100.0, &params(), None).unwrap(), None);
        assert_eq!(baer(&[0.0; 500], 100.0, &params(), None).unwrap(), None);
        // A noise window longer than the data, and none.
        let long = BaerParams {
            noise_window: 10_000,
            ..params()
        };
        assert_eq!(baer(&x, 100.0, &long, None).unwrap(), None);
        let none = BaerParams {
            noise_window: 0,
            ..params()
        };
        assert!(baer(&event(1.0), 100.0, &none, None).unwrap().is_some());
    }

    #[test]
    fn short_triggers_are_dropped() {
        // A burst shorter than min_up, then nothing.
        let mut x: Vec<f64> = (0..3000)
            .map(|i| ((i * 7919) % 211) as f64 / 211.0 - 0.5)
            .collect();
        for v in &mut x[1500..1510] {
            *v *= 200.0;
        }
        assert_eq!(baer(&x, 100.0, &params(), None).unwrap(), None);
    }

    #[test]
    fn validation() {
        let p = params();
        assert!(baer(&[f64::NAN, 1.0], 100.0, &p, None).is_err());
        assert!(baer(&[1.0, 1.0], 0.0, &p, None).is_err());
        assert!(baer(&[1.0, 1.0], 100.0, &p, Some(&mut [0.0])).is_err());
        let bad = BaerParams {
            trigger_threshold: f64::NAN,
            ..p.clone()
        };
        assert!(baer(&[1.0, 1.0], 100.0, &bad, None).is_err());
        let bad = BaerParams {
            update_threshold: f64::INFINITY,
            ..p
        };
        assert!(baer(&[1.0, 1.0], 100.0, &bad, None).is_err());
    }

    proptest! {
        #[test]
        fn pick_is_inside_the_data(
            x in prop::collection::vec(-1e3f64..1e3, 0..600),
            max_down in 0usize..30,
            min_up in 0usize..80,
            noise in 0usize..100,
        ) {
            let p = BaerParams { max_down, min_up, noise_window: noise, ..params() };
            let mut cf = vec![0.0; x.len()];
            if let Some(pk) = baer(&x, 100.0, &p, Some(&mut cf)).unwrap() {
                prop_assert!(pk.index > 2 * noise && pk.index < x.len());
                prop_assert!(pk.quality <= 4);
            }
            prop_assert!(cf.iter().all(|v| !v.is_nan()));
        }
    }
}
