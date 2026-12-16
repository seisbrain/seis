//! Likelihood of a trial hypocenter (`ConstWeightMatrix`,
//! `CalcCenteredTimesObs`, `CalcCenteredTimesPred`,
//! `CalcSolutionQuality_EDT`, `CalcSolutionQuality_GAU_ANALYTIC`,
//! `calc_maximum_likelihood_ot`, `calc_likelihood_ot`,
//! `calc_variance_ot`, `NormalizeWeights`).

use super::{Gaussian, Gaussian2, Method};
use crate::error::Result;
use crate::locate::stats::invert;

const SMALL_DOUBLE: f64 = 1.0e-20;
const VERY_SMALL_DOUBLE: f64 = 1.0e-30;
const VERY_LARGE_DOUBLE: f64 = 1.0e30;

fn edt_ot_wt_floor() -> f64 {
    (0.00001f64).ln()
}

/// Static data of the arrivals used for location.
pub struct ArrivalData {
    /// Observed time (s after the event reference day start).
    pub obs: Vec<f64>,
    /// Pick error (s).
    pub error: Vec<f64>,
    /// A priori weight.
    pub prior: Vec<f64>,
    /// Pick has absolute timing.
    pub abs_time: Vec<bool>,
    /// Station + instrument id, to pair picks without absolute timing.
    pub sta_inst: Vec<(String, String)>,
    /// Phase label (for the covariance model).
    pub phase: Vec<String>,
    /// Station coordinates.
    pub station: Vec<[f64; 3]>,
}

/// Result of one evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    /// ln(probability density), without the weight-matrix normalization.
    pub value: f64,
    /// RMS-like misfit.
    pub misfit: f64,
    /// Origin time (s after reference day start), when requested.
    pub otime: f64,
    /// Origin time variance, when available (else -1).
    pub otime_var: f64,
}

/// Evaluator of the location misfit for one event.
pub struct Evaluator {
    data: ArrivalData,
    n: usize,
    method: Method,
    gauss2: Option<Gaussian2>,
    use_prior: bool,
    edt: Vec<f64>,
    wt: Vec<f64>,
    /// Sum of the weight matrix (`WtMtrxSum`).
    pub wt_sum: f64,
    mean_obs: f64,
    obs_c: Vec<f64>,
    /// Predicted travel times of the current trial point (<= 0: none).
    pub pred: Vec<f64>,
    pred_c: Vec<f64>,
    /// Arrival weights.
    pub weight: Vec<f64>,
    /// Travel-time error used for each arrival.
    pub tt_error: Vec<f64>,
    ot_ml: Vec<f64>,
    ot_edt_sum: Vec<f64>,
    /// The weight matrix is diagonal (no correlation length): the
    /// weighted sums skip the zero terms (adding a zero changes no sum).
    diag: bool,
}

impl Evaluator {
    /// Build the covariance and weight matrices (`ConstWeightMatrix`) and
    /// the centred observed times (`CalcCenteredTimesObs`).
    pub fn new(
        data: ArrivalData,
        method: Method,
        gauss: Gaussian,
        gauss2: Option<Gaussian2>,
        use_prior: bool,
    ) -> Result<Self> {
        let n = data.obs.len();
        let sig2 = gauss.sigma_t * gauss.sigma_t;
        let cl2 = gauss.corr_len * gauss.corr_len;
        let corr = !(cl2 < VERY_SMALL_DOUBLE || gauss.corr_len < 0.0);
        let mut edt = vec![0.0; n * n];
        let mut wt = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..=r {
                let (e, w) = if data.phase[r] == data.phase[c] {
                    let (s1, s2) = (data.station[r], data.station[c]);
                    let d2: f64 = (0..3).map(|a| (s1[a] - s2[a]).powi(2)).sum();
                    if r == c {
                        (sig2, sig2)
                    } else if corr {
                        let k = (-0.5 * d2 / cl2).exp();
                        (k, sig2 * k)
                    } else {
                        (0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0)
                };
                edt[r * n + c] = e;
                edt[c * n + r] = e;
                wt[r * n + c] = w;
                wt[c * n + r] = w;
                if r == c {
                    let err2 = data.error[r] * data.error[r];
                    edt[r * n + r] += err2;
                    wt[r * n + r] += err2;
                }
            }
        }
        invert(&mut wt, n)?;
        let prior = |i: usize| prior_weight(use_prior, data.prior[i]);
        for r in 0..n {
            for c in 0..=r {
                if let (Some(pr), Some(pc)) = (prior(r), prior(c)) {
                    let p = (pr * pc).sqrt();
                    wt[r * n + c] *= p;
                    if c != r {
                        wt[c * n + r] *= p;
                    }
                }
            }
        }
        let mut weight = vec![0.0; n];
        let mut wt_sum = 0.0;
        for r in 0..n {
            for c in 0..n {
                weight[r] += wt[r * n + c];
                wt_sum += wt[r * n + c];
            }
        }
        for w in weight.iter_mut() {
            *w = n as f64 * *w / wt_sum;
        }
        // Weighted mean of observed times with absolute timing.
        let (mut sum, mut wsum) = (0.0, 0.0);
        for r in 0..n {
            if !data.abs_time[r] {
                continue;
            }
            for c in 0..n {
                if data.abs_time[c] {
                    sum += wt[r * n + c] * data.obs[c];
                    wsum += wt[r * n + c];
                }
            }
        }
        let mean_obs = if wsum > 0.0 { sum / wsum } else { data.obs[0] };
        let obs_c = data.obs.iter().map(|t| t - mean_obs).collect();
        let diag = (0..n).all(|r| (0..n).all(|c| r == c || wt[r * n + c] == 0.0));
        Ok(Self {
            diag,
            n,
            method,
            gauss2,
            use_prior,
            edt,
            wt,
            wt_sum,
            mean_obs,
            obs_c,
            pred: vec![0.0; n],
            pred_c: vec![0.0; n],
            weight,
            tt_error: vec![gauss.sigma_t; n],
            ot_ml: vec![0.0; n],
            ot_edt_sum: vec![0.0; n],
            data,
        })
    }

    fn centre_pred(&mut self) -> f64 {
        let n = self.n;
        let usable = |i: usize| self.pred[i] > 0.0 && self.data.abs_time[i];
        let (mut sum, mut wsum) = (0.0, 0.0);
        if self.diag {
            for r in (0..n).filter(|&r| usable(r)) {
                sum += self.wt[r * n + r] * self.pred[r];
                wsum += self.wt[r * n + r];
            }
        }
        for r in (0..n).filter(|&r| !self.diag && usable(r)) {
            for c in (0..n).filter(|&c| usable(c)) {
                sum += self.wt[r * n + c] * self.pred[r];
                wsum += self.wt[r * n + c];
            }
        }
        let mean = if wsum > 0.0 { sum / wsum } else { self.pred[0] };
        for i in 0..n {
            if self.pred[i] > 0.0 {
                self.pred_c[i] = self.pred[i] - mean;
            }
        }
        mean
    }

    /// Evaluate the current `pred`. With `with_otime`, also compute the
    /// origin time, its variance and the arrival weights.
    pub fn evaluate(&mut self, with_otime: bool) -> Quality {
        match self.method {
            Method::GauAnalytic => self.gau_analytic(),
            _ => self.edt(with_otime),
        }
    }

    fn gau_analytic(&mut self) -> Quality {
        let n = self.n;
        let mean_pred = self.centre_pred();
        let resid: Vec<f64> = (0..n)
            .map(|i| {
                if self.pred[i] <= 0.0 {
                    0.0
                } else {
                    self.obs_c[i] - self.pred_c[i]
                }
            })
            .collect();
        let usable = |i: usize| self.pred[i] > 0.0 && self.data.abs_time[i];
        let mut misfit = 0.0;
        let mut nm = 0usize;
        for r in (0..n).filter(|&r| usable(r)) {
            nm += 1;
            if self.diag {
                misfit += self.wt[r * n + r] * resid[r] * resid[r];
                continue;
            }
            for c in (0..=r).filter(|&c| usable(c)) {
                let f = if c != r { 2.0 } else { 1.0 };
                misfit += f * self.wt[r * n + c] * resid[r] * resid[c];
            }
        }
        let (value, rms) = if nm > 0 {
            (-0.5 * misfit, (misfit / nm as f64).sqrt())
        } else {
            (-VERY_LARGE_DOUBLE, VERY_LARGE_DOUBLE)
        };
        Quality {
            value,
            misfit: rms,
            otime: self.mean_obs - mean_pred,
            otime_var: -1.0,
        }
    }

    fn tt_var(&self, i: usize, g: &Gaussian2) -> f64 {
        let mut tt = self.pred[i] * g.fraction;
        if tt < g.min {
            tt = g.min;
        }
        if tt > g.max {
            tt = g.max;
        }
        tt
    }

    fn prior(&self, i: usize) -> Option<f64> {
        prior_weight(self.use_prior, self.data.prior[i])
    }

    /// Weight of arrival `i` in the origin-time pdf (`calc_likelihood_ot`,
    /// `calc_variance_ot`); `None` without a predicted time.
    fn ot_weight(&self, i: usize) -> Option<f64> {
        if self.ot_edt_sum[i] < 0.0 {
            return None;
        }
        let mut w = if self.n > 1 { self.ot_edt_sum[i] } else { 1.0 };
        if let Some(p) = self.prior(i) {
            w *= p;
        }
        Some(w)
    }

    fn edt(&mut self, with_otime: bool) -> Quality {
        let n = self.n;
        let otw = match self.method {
            Method::EdtOtWt => 1,
            Method::EdtOtWtMl => 2,
            _ => 0,
        };
        let ml = otw == 2 || with_otime;
        if ml {
            self.ot_edt_sum.fill(0.0);
        }
        if with_otime {
            self.weight.fill(0.0);
        }
        self.centre_pred();
        let mut edt_sum = 0.0;
        let mut edt_weight = 0.0;
        let (mut ot_sum, mut ot_2_sum, mut ot_weight, mut ot_error_2) = (0.0, 0.0, 0.0, 0.0);
        // Origin times are accumulated relative to the first one: the
        // variance E[t^2] - E[t]^2 cancels catastrophically for absolute
        // times (see PORTING.md).
        let mut ot_ref: Option<f64> = None;
        let mut n_ot = 0usize;
        if let Some(g) = self.gauss2 {
            // the diagonal (pick and model variance) of every arrival with
            // a time, set once before the pair loop below reads it
            for i in 0..n {
                if self.pred[i] > 0.0 {
                    let tt = self.tt_var(i, &g);
                    self.edt[i * n + i] = self.data.error[i].powi(2) + tt * tt;
                    if with_otime {
                        self.tt_error[i] = tt;
                    }
                }
            }
        }
        for r in 0..n {
            if self.pred[r] <= 0.0 {
                if ml {
                    self.ot_edt_sum[r] = -1.0;
                }
                continue;
            }
            let sigma2_row = self.edt[r * n + r];
            let omp = self.obs_c[r] - self.pred_c[r];
            let no_abs = !self.data.abs_time[r];
            let ot_row = self.data.obs[r] - self.pred[r];
            if ml || otw == 1 {
                if ml {
                    self.ot_ml[r] = ot_row;
                }
                ot_error_2 += sigma2_row;
                n_ot += 1;
            }
            let mut ot_prob = 0.0;
            let prior_r = self.prior(r);
            for c in r + 1..n {
                if self.pred[c] <= 0.0 {
                    continue;
                }
                if no_abs
                    && (self.data.abs_time[c] || self.data.sta_inst[r] != self.data.sta_inst[c])
                {
                    continue;
                }
                let m = omp + self.pred_c[c] - self.obs_c[c];
                let w2 = 1.0 / (sigma2_row + self.edt[c * n + c]);
                let mut prob = (-0.5 * m * m * w2).exp();
                let mut weight = w2.sqrt() * (1.0 - self.edt[r * n + c]);
                if let (Some(pr), Some(pc)) = (prior_r, self.prior(c)) {
                    weight *= (pr * pc).sqrt();
                }
                prob *= weight;
                edt_sum += prob;
                edt_weight += weight;
                if with_otime {
                    self.weight[c] += prob;
                    self.weight[r] += prob;
                }
                if ml {
                    self.ot_edt_sum[c] += prob;
                    self.ot_edt_sum[r] += prob;
                } else if otw == 1 {
                    ot_prob += prob;
                }
            }
            if otw == 1 && !ml {
                let d = ot_row - *ot_ref.get_or_insert(ot_row);
                ot_sum += ot_prob * d;
                ot_2_sum += ot_prob * d * d;
                ot_weight += ot_prob;
            }
        }
        let mut ot_var_weight = 0.0;
        let mut otime_var = -1.0;
        let mut ot_ml = 0.0;
        let floor = edt_ot_wt_floor();
        if ml {
            let (t, var) = self.ml_otime();
            ot_ml = t;
            if with_otime {
                otime_var = var;
            }
            ot_var_weight = -var / (ot_error_2 / n_ot as f64);
        } else if otw == 1 && n_ot > 0 {
            let mean = ot_sum / ot_weight;
            let var = ot_2_sum / ot_weight - mean * mean;
            ot_var_weight = -var / (ot_error_2 / n_ot as f64);
        }
        if (ml || otw == 1) && (ot_var_weight.is_nan() || ot_var_weight <= floor) {
            ot_var_weight = floor;
        }
        if edt_sum < SMALL_DOUBLE {
            edt_sum = SMALL_DOUBLE;
        }
        if n == 1 {
            edt_weight = 1.0;
        }
        let mut otime = 0.0;
        let misfit_sum = if edt_weight > 0.0 && n > 0 {
            if with_otime {
                otime = ot_ml;
                let s: f64 = self.weight.iter().sum();
                for w in self.weight.iter_mut() {
                    *w = n as f64 * *w / s;
                }
            }
            -edt_sum.ln()
        } else {
            if with_otime {
                otime = VERY_LARGE_DOUBLE;
            }
            VERY_LARGE_DOUBLE
        };
        Quality {
            value: -misfit_sum * n as f64 + ot_var_weight,
            misfit: (misfit_sum + edt_weight).sqrt(),
            otime,
            otime_var,
        }
    }

    fn likelihood_ot(&self, time: f64) -> f64 {
        let n = self.n;
        let mut prob = 0.0;
        for i in 0..n {
            let Some(w) = self.ot_weight(i) else { continue };
            let s2 = self.edt[i * n + i];
            let d = self.ot_ml[i] - time;
            if d > -1.0e8 && d < 1.0e8 {
                prob += w * (-0.5 * d * d / s2).exp() / s2.sqrt();
            }
        }
        prob
    }

    fn variance_ot(&self, t0: f64) -> f64 {
        let n = self.n;
        let (mut vs, mut ws) = (0.0, 0.0);
        for i in 0..n {
            let Some(w) = self.ot_weight(i) else { continue };
            let w = w / self.edt[i * n + i].sqrt();
            let d = self.ot_ml[i] - t0;
            vs += w * d * d;
            ws += w;
        }
        vs / ws
    }

    /// Maximum-likelihood origin time and its variance
    /// (`calc_maximum_likelihood_ot`).
    fn ml_otime(&self) -> (f64, f64) {
        let n = self.n;
        let mut best = -1.0;
        let mut ot_best = 0.0;
        let mut diag_sum = 0.0;
        for i in 0..n {
            if self.ot_edt_sum[i] < 0.0 {
                continue;
            }
            let p = self.likelihood_ot(self.ot_ml[i]);
            if p > best {
                best = p;
                ot_best = self.ot_ml[i];
            }
            diag_sum += self.edt[i * n + i];
        }
        let rms = (diag_sum / n as f64).sqrt();
        let (range, step) = (3.0 * rms, rms / 100.0);
        let mut prob_max = best;
        let mut ot = ot_best;
        if step > 0.0 {
            // At most range / step = 300 steps each way; the count also
            // ends the loop when `step` is below the resolution of `t`
            // (the original then loops forever; see PORTING.md).
            for dir in [1.0, -1.0] {
                let limit = ot_best + dir * range;
                let mut t = ot_best;
                for _ in 0..=300 {
                    t += dir * step;
                    if (dir > 0.0 && t >= limit) || (dir < 0.0 && t <= limit) {
                        break;
                    }
                    let p = self.likelihood_ot(t);
                    if p < prob_max {
                        break;
                    }
                    prob_max = p;
                    ot = t;
                }
            }
        }
        (ot, self.variance_ot(ot))
    }
}

/// A priori weight of an arrival if it is used (`iUseArrivalPriorWeights`
/// and a non-negative weight).
fn prior_weight(use_prior: bool, w: f64) -> Option<f64> {
    (use_prior && w >= -VERY_SMALL_DOUBLE).then_some(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> ArrivalData {
        ArrivalData {
            obs: (0..n).map(|i| 10.0 + i as f64).collect(),
            error: vec![0.1; n],
            prior: vec![1.0; n],
            abs_time: vec![true; n],
            sta_inst: (0..n).map(|i| (format!("S{i}"), "?".to_string())).collect(),
            phase: vec!["P".to_string(); n],
            station: (0..n).map(|i| [i as f64, 0.0, 0.0]).collect(),
        }
    }

    #[test]
    fn exact_times_give_zero_residual_otime() {
        for method in [
            Method::Edt,
            Method::EdtOtWt,
            Method::EdtOtWtMl,
            Method::GauAnalytic,
        ] {
            let mut e = Evaluator::new(
                data(4),
                method,
                Gaussian {
                    sigma_t: 0.2,
                    corr_len: 1.5,
                },
                Some(Gaussian2 {
                    fraction: 0.02,
                    min: 0.05,
                    max: 2.0,
                }),
                true,
            )
            .unwrap();
            assert!(e.wt_sum > 0.0);
            for (i, p) in e.pred.iter_mut().enumerate() {
                *p = 3.0 + i as f64;
            }
            let q = e.evaluate(true);
            assert!((q.otime - 7.0).abs() < 1e-6, "{method:?} {q:?}");
            let s: f64 = e.weight.iter().sum();
            assert!((s - 4.0).abs() < 1e-9);
            // a wrong prediction lowers the likelihood
            e.pred[0] += 0.5;
            let q2 = e.evaluate(false);
            assert!(q2.value < q.value, "{method:?}");
        }
    }

    #[test]
    fn degenerate_cases() {
        let g = Gaussian {
            sigma_t: 0.2,
            corr_len: 0.0,
        };
        // no predicted times
        let mut e = Evaluator::new(data(3), Method::Edt, g, None, true).unwrap();
        e.pred.fill(-1.0);
        let q = e.evaluate(true);
        assert_eq!(q.otime, VERY_LARGE_DOUBLE);
        let mut e = Evaluator::new(data(3), Method::GauAnalytic, g, None, false).unwrap();
        e.pred.fill(-1.0);
        assert_eq!(e.evaluate(false).value, -VERY_LARGE_DOUBLE);
        // one arrival
        let mut e = Evaluator::new(data(1), Method::EdtOtWtMl, g, None, true).unwrap();
        e.pred[0] = 2.0;
        let q = e.evaluate(true);
        assert!((q.otime - 8.0).abs() < 1e-9);
        // picks without absolute timing pair only with the same sta/inst
        let mut d = data(3);
        d.abs_time = vec![false, false, true];
        d.sta_inst[1] = d.sta_inst[0].clone();
        let mut e = Evaluator::new(d, Method::Edt, g, None, true).unwrap();
        e.pred = vec![1.0, 2.0, 3.0];
        let q = e.evaluate(false);
        assert!(q.value.is_finite());
        // zero error and sigma: singular matrix
        let mut d = data(2);
        d.error = vec![0.0; 2];
        let zero = Gaussian {
            sigma_t: 0.0,
            corr_len: 0.0,
        };
        assert!(Evaluator::new(d, Method::Edt, zero, None, true).is_err());
    }

    #[test]
    fn origin_time_scan_ends_below_time_resolution() {
        // At 1e15 s a step of rms / 100 does not change the time; the
        // original's scan then never ends.
        let mut d = data(3);
        for o in d.obs.iter_mut() {
            *o += 1e15;
        }
        let g = Gaussian {
            sigma_t: 0.2,
            corr_len: 0.0,
        };
        let mut e = Evaluator::new(d, Method::EdtOtWtMl, g, None, true).unwrap();
        e.pred = vec![1.0, 2.0, 3.0];
        let q = e.evaluate(true);
        assert!(q.value.is_finite() && (q.otime - (9.0 + 1e15)).abs() < 1.0);
    }

    fn methods() -> [Method; 4] {
        [
            Method::Edt,
            Method::EdtOtWt,
            Method::EdtOtWtMl,
            Method::GauAnalytic,
        ]
    }

    fn gauss2() -> Option<Gaussian2> {
        Some(Gaussian2 {
            fraction: 0.02,
            min: 0.05,
            max: 2.0,
        })
    }

    /// Predicted times of trial `k`: near the observed, one missing.
    fn trial(e: &mut Evaluator, k: usize) {
        let n = e.pred.len();
        for (i, p) in e.pred.iter_mut().enumerate() {
            *p = 3.0 + i as f64 + 0.05 * ((i * 7 + k * 3) % 5) as f64;
        }
        if k.is_multiple_of(3) {
            e.pred[k % n] = -1.0;
        }
    }

    /// Without a correlation length the weight matrix is diagonal and the
    /// fast path (skipping its zero terms) gives bit-identical results to
    /// the general one, for every method.
    #[test]
    fn diagonal_fast_path_is_bit_identical() {
        let g = Gaussian {
            sigma_t: 0.2,
            corr_len: 0.0,
        };
        for method in methods() {
            let d = || {
                let mut d = data(6);
                d.abs_time[2] = false;
                d.prior[4] = 0.5;
                d
            };
            let mut fast = Evaluator::new(d(), method, g, gauss2(), true).unwrap();
            let mut general = Evaluator::new(d(), method, g, gauss2(), true).unwrap();
            assert!(fast.diag);
            general.diag = false;
            for k in 0..6 {
                trial(&mut fast, k);
                trial(&mut general, k);
                for with_otime in [false, true] {
                    let (a, b) = (fast.evaluate(with_otime), general.evaluate(with_otime));
                    let bits =
                        |q: Quality| [q.value, q.misfit, q.otime, q.otime_var].map(f64::to_bits);
                    assert_eq!(bits(a), bits(b), "{method:?} trial {k}");
                    assert_eq!(fast.weight, general.weight);
                    assert_eq!(fast.tt_error, general.tt_error);
                }
            }
        }
    }

    /// Stations closer than the correlation length correlate their errors:
    /// the weight matrix is full, and the misfit is its whole quadratic
    /// form (the diagonal alone differs by far more than rounding).
    #[test]
    fn correlated_weights() {
        let g = Gaussian {
            sigma_t: 0.2,
            corr_len: 1.5,
        };
        let mut e = Evaluator::new(data(4), Method::GauAnalytic, g, None, false).unwrap();
        assert!(!e.diag);
        let n = 4;
        trial(&mut e, 1);
        let q = e.evaluate(false);
        let mean = e.centre_pred();
        let r: Vec<f64> = (0..n).map(|i| e.obs_c[i] - (e.pred[i] - mean)).collect();
        let quad = |full: bool| -> f64 {
            let mut m = 0.0;
            for a in 0..n {
                for b in 0..n {
                    if full || a == b {
                        m += e.wt[a * n + b] * r[a] * r[b];
                    }
                }
            }
            -0.5 * m
        };
        let (full, diag) = (quad(true), quad(false));
        assert!(
            (q.value - full).abs() <= 1e-9 * full.abs(),
            "{} vs {full}",
            q.value
        );
        assert!((full - diag).abs() > 0.1 * full.abs(), "{full} vs {diag}");
        // the arrival weights see the correlations too: the inner stations
        // (two neighbours each) weigh less than the outer ones
        assert!(e.weight[1] < e.weight[0] && e.weight[2] < e.weight[3]);
    }
}
