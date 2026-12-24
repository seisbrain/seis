//! Phase detectors and pickers on waveforms: FilterPicker, the STA/LTA
//! family, trigger on/off logic, AIC onsets, and the Baer-Kradolfer and
//! AR-AIC pickers; and the first-motion polarity of given picks.
//!
//! # Sources and licences
//!
//! **FilterPicker** ([`filterpicker`]) is a translation of
//! ``filterpicker`` 1.1.0 by Matteo Bagagli
//! (<https://github.com/mbagagli/filterpicker>), a NumPy implementation of
//! the method of Lomax, A., Satriano, C. & Vassallo, M. (2012), Automatic
//! picker developments and optimization: FilterPicker - a robust, broadband
//! picker for real-time seismic monitoring and earthquake early-warning,
//! *Seismological Research Letters* 83(3), 531-540,
//! doi:10.1785/gssrl.83.3.531. Its licence (also in
//! ``LICENSE-FILTERPICKER``):
//!
//! > MIT License
//! >
//! > Copyright (c) 2019 Bagagli Matteo
//! >
//! > Permission is hereby granted, free of charge, to any person obtaining
//! > a copy of this software and associated documentation files (the
//! > "Software"), to deal in the Software without restriction, including
//! > without limitation the rights to use, copy, modify, merge, publish,
//! > distribute, sublicense, and/or sell copies of the Software, and to
//! > permit persons to whom the Software is furnished to do so, subject to
//! > the following conditions:
//! >
//! > The above copyright notice and this permission notice shall be
//! > included in all copies or substantial portions of the Software.
//! >
//! > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! > EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//! > MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//! > IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! > CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! > TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//! > SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//!
//! **The STA/LTA functions, trigger on/off logic, AIC, Baer-Kradolfer and
//! AR-AIC pickers** ([`sta_lta`], [`onset`]) are translations of ObsPy's
//! ``obspy.signal.trigger`` and its C sources (``stalta.c``,
//! ``recstalta.c``, ``aic_simple.c``, ``pk_mbaer.c``, ``arpicker.c``,
//! ``filt_util.c``) by the ObsPy Development Team (M. Beyreuther,
//! T. Megies, J. Wassermann, A. Rietbrock, D. Ulianych and others),
//! licensed under the GNU Lesser General Public License, version 3; as
//! permitted by its section 2, they are distributed here under the GNU
//! General Public License, version 3, the licence of seis. Methods:
//! Allen (1978); Withers et al. (1998), *BSSA* 88(1), 95-106; Johnson et
//! al. (1995) (carlSTAtrig); Swindell & Snell (1977) (Z-detector); Maeda
//! (1985), *Zisin* 38, 365-379 (AIC); Baer & Kradolfer (1987), *BSSA*
//! 77(4), 1437-1445; Akazawa (2004), 13th WCEE, and Leonard & Kennett
//! (1999), *PEPI* 113, 247-263 (AR-AIC).
//!
//! **First-motion polarity** ([`polarity`]) is written from the
//! equations of Pugh, D. J., White, R. S. & Christie, P. A. F. (2016),
//! Automatic Bayesian polarity determination, *Geophysical Journal
//! International* 206(1), 275-291, doi:10.1093/gji/ggw146 (no code of any
//! implementation was used), with a sign-of-first-motion method on
//! FilterPicker's rule.
//!
//! Deliberate differences from the originals are listed in ``PORTING.md``.
//!
//! # Layout
//!
//! Functions work on one trace (`&[f64]`, finite) and return
//! [`PickError`] for invalid input instead of panicking. [`Characteristic`]
//! names a characteristic function with its windows in seconds;
//! [`par_traces`] runs one function per trace in parallel, with results
//! identical for any number of threads.

pub mod error;
pub mod filterpicker;
pub mod onset;
pub mod polarity;
pub mod sta_lta;
mod util;

use rayon::prelude::*;

pub use error::PickError;
pub use filterpicker::{FilterPick, FilterPickerParams, filterpicker};
pub use onset::ar::{ArParams, ArPicks, ar_aic};
pub use onset::baer::{BaerParams, BaerPick, baer};
pub use onset::{Trigger, aic, refine, trigger_onset};
pub use polarity::{FirstMotion, Method, PolarityParams, polarities, polarity};

use error::samples;

/// A characteristic function with its parameters (windows in seconds,
/// rounded to whole samples).
#[derive(Clone, Debug, PartialEq)]
pub enum Characteristic {
    Classic {
        sta: f64,
        lta: f64,
    },
    Recursive {
        sta: f64,
        lta: f64,
    },
    Delayed {
        sta: f64,
        lta: f64,
    },
    Carl {
        sta: f64,
        lta: f64,
        ratio: f64,
        quiet: f64,
    },
    Z {
        sta: f64,
    },
    FilterPicker(FilterPickerParams),
}

impl Characteristic {
    /// Fill `out` (the data's length) with the function of `x` sampled at
    /// `sampling_rate` Hz. The STA/LTA functions are those of `x` less its
    /// median: they compare energies, in which an offset hides an arrival.
    /// The samples while the averages warm up are NaN.
    pub fn compute(&self, x: &[f64], sampling_rate: f64, out: &mut [f64]) -> Result<(), PickError> {
        let r = error::rate(sampling_rate)?;
        error::check_finite("data", x)?;
        let level = match self {
            Self::FilterPicker(_) => 0.0,
            _ => seis_core::stats::median(x),
        };
        let less = || x.iter().map(|v| v - level).collect::<Vec<_>>();
        let windows = |sta: f64, lta: f64| -> Result<(usize, usize), PickError> {
            let (s, l) = (samples("sta", sta, r, 1)?, samples("lta", lta, r, 1)?);
            if s >= l {
                return Err(PickError::param(
                    "sta",
                    format!(
                        "must be shorter than lta ({lta} s), got {sta} s: \
                         {s} and {l} samples at {r} Hz"
                    ),
                ));
            }
            Ok((s, l))
        };
        let warm = match self {
            Self::Classic { sta, lta } => {
                let (s, l) = windows(*sta, *lta)?;
                sta_lta::classic(&less(), s, l, out)?;
                l - 1
            }
            Self::Recursive { sta, lta } => {
                let (s, l) = windows(*sta, *lta)?;
                sta_lta::recursive(x, level, s, l, out)?;
                l
            }
            Self::Delayed { sta, lta } => {
                let (s, l) = windows(*sta, *lta)?;
                sta_lta::delayed(&less(), s, l, out)?;
                s + l + 50
            }
            Self::Carl {
                sta,
                lta,
                ratio,
                quiet,
            } => {
                let (s, l) = windows(*sta, *lta)?;
                sta_lta::carl(&less(), s, l, *ratio, *quiet, out)?;
                l
            }
            Self::Z { sta } => {
                let s = samples("sta", *sta, r, 1)?;
                sta_lta::z_detect(&less(), s, out)?;
                s
            }
            Self::FilterPicker(p) => {
                if out.len() != x.len() {
                    return Err(PickError::LengthMismatch {
                        name: "out",
                        got: out.len(),
                        expected: x.len(),
                    });
                }
                filterpicker(x, 1.0 / r, p, Some(out))?;
                0 // (NaN there already)
            }
        };
        out[..warm.min(x.len())].fill(f64::NAN);
        Ok(())
    }

    /// The function of `x` as a new vector.
    pub fn of(&self, x: &[f64], sampling_rate: f64) -> Result<Vec<f64>, PickError> {
        let mut out = vec![0.0; x.len()];
        self.compute(x, sampling_rate, &mut out)?;
        Ok(out)
    }
}

/// `f(i)` for each trace `i < n`, in parallel. On error, the error of the
/// first failing trace (in trace order, so independent of scheduling),
/// wrapped in [`PickError::InTrace`].
pub fn par_traces<T, F>(n: usize, f: F) -> Result<Vec<T>, PickError>
where
    T: Send,
    F: Fn(usize) -> Result<T, PickError> + Sync + Send,
{
    let results: Vec<Result<T, PickError>> = (0..n)
        .into_par_iter()
        .map(|i| f(i).map_err(|e| e.in_trace(i)))
        .collect();
    results.into_iter().collect()
}

/// Defaults of the trigger thresholds and windows of each method, in
/// seconds: `(sta, lta, on, off)`. Chosen for local earthquakes at about
/// 100 Hz; Carl's and the Z-detector's from ObsPy's trigger tutorial.
pub mod defaults {
    /// Classic, recursive and delayed STA/LTA: `(sta, lta, on, off)`.
    pub const STA_LTA: (f64, f64, f64, f64) = (0.5, 10.0, 3.5, 1.5);
    /// carlSTAtrig: `(sta, lta, ratio, quiet, on, off)`.
    pub const CARL: (f64, f64, f64, f64, f64, f64) = (5.0, 10.0, 0.8, 0.8, 20.0, -20.0);
    /// Z-detector: `(sta, on, off)`.
    pub const Z: (f64, f64, f64) = (1.0, 3.0, 1.0);
    /// Baer-Kradolfer, ObsPy's tutorial at 100 Hz: `(max_down, min_up,
    /// trigger_threshold, update_threshold, noise_length,
    /// amplitude_window)`, windows in seconds.
    pub const BAER: (f64, f64, f64, f64, f64, f64) = (0.2, 0.6, 7.0, 12.0, 1.0, 1.0);
    /// AIC refinement window `(pre, post)` in seconds.
    pub const REFINE: (f64, f64) = (1.0, 0.5);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characteristic_dispatch() {
        // Its median is 0.
        let x: Vec<f64> = (0..2910).map(|i| ((i * 7919) % 97) as f64 - 48.0).collect();
        let methods = [
            Characteristic::Classic { sta: 0.1, lta: 1.0 },
            Characteristic::Recursive { sta: 0.1, lta: 1.0 },
            Characteristic::Delayed { sta: 0.1, lta: 1.0 },
            Characteristic::Carl {
                sta: 0.1,
                lta: 1.0,
                ratio: 0.8,
                quiet: 0.8,
            },
            Characteristic::Z { sta: 0.1 },
            Characteristic::FilterPicker(FilterPickerParams::default()),
        ];
        for (m, warm) in methods.iter().zip([99, 100, 160, 100, 10, 500]) {
            let mut out = m.of(&x, 100.0).unwrap();
            assert!(out[..warm].iter().all(|v| v.is_nan()), "{m:?}");
            assert!(out[warm..].iter().all(|v| v.is_finite()), "{m:?}");
            assert!(m.of(&x[..10], 100.0).unwrap().iter().all(|v| v.is_nan()));
            assert!(m.of(&x, 0.0).is_err());
            assert!(m.compute(&x, 100.0, &mut [0.0; 3]).is_err(), "{m:?}");
            // An offset changes none (and rounds nothing, being whole).
            let raw: Vec<f64> = x.iter().map(|v| v + 1e6).collect();
            if !matches!(m, Characteristic::FilterPicker(_)) {
                let of_raw = m.of(&raw, 100.0).unwrap();
                assert_eq!(of_raw[warm..], out.split_off(warm), "{m:?}");
            }
        }
        let mut direct = vec![0.0; x.len()];
        sta_lta::classic(&x, 10, 100, &mut direct).unwrap();
        assert_eq!(methods[0].of(&x, 100.0).unwrap()[99..], direct[99..]);
        assert!(
            Characteristic::Classic {
                sta: 0.001,
                lta: 1.0
            }
            .of(&x, 100.0)
            .is_err()
        );
        assert!(Characteristic::Z { sta: -1.0 }.of(&x, 100.0).is_err());
        for (sta, lta) in [(10.0, 0.5), (1.0, 1.0)] {
            let e = Characteristic::Recursive { sta, lta }.of(&x, 100.0);
            assert!(e.unwrap_err().to_string().contains("shorter than lta"));
        }
        // Different in seconds, the same in samples: a ratio of 1 everywhere.
        let windows = Characteristic::Classic {
            sta: 0.1,
            lta: 0.11,
        };
        assert_eq!(
            windows.of(&x, 10.0).unwrap_err().to_string(),
            "invalid parameter sta: must be shorter than lta (0.11 s), got 0.1 s: 1 and 1 samples at 10 Hz"
        );
        assert!(windows.of(&x, 100.0).is_ok());
    }

    #[test]
    fn par_traces_reports_the_first_error() {
        let r = par_traces(10, |i| {
            if i == 3 || i == 7 {
                Err(PickError::param("x", format!("{i}")))
            } else {
                Ok(i)
            }
        });
        assert_eq!(
            r.unwrap_err().to_string(),
            "trace 3: invalid parameter x: 3"
        );
        assert_eq!(par_traces(4, Ok).unwrap(), [0, 1, 2, 3]);
    }
}
