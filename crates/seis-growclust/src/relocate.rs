//! Relative relocation of two clusters by a shrinking-box grid search
//! (`DIFCLUST`; `DIFLOC` is the special case of two single events).

use crate::config::Norm;
use crate::error::{GrowClustError, Result};
use crate::geo::{DEGKM, flat_km};
use crate::stats::{median_in_place, robomean2};
use rayon::prelude::*;

use crate::velocity::{Phase, TableLookup, TravelTimeTables};

/// Number of differential times from which the 27 trial locations of a
/// grid-search step are evaluated in parallel.
pub(crate) const PARALLEL_MIN_OBS: usize = 48;

/// One differential time linking the two clusters, with the positions of
/// its two events relative to their cluster centroids.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkObs {
    /// Observed differential time, event 2 minus event 1 (s).
    pub tdif: f64,
    pub phase: Phase,
    pub slat: f64,
    pub slon: f64,
    /// Offsets of event 1 from the centroid of cluster 1 (deg, deg, km, s).
    pub off1: [f64; 4],
    /// Offsets of event 2 from the centroid of cluster 2.
    pub off2: [f64; 4],
}

/// Result of [`difclust`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterFit {
    pub lat1: f64,
    pub lon1: f64,
    pub dep1: f64,
    pub lat2: f64,
    pub lon2: f64,
    pub dep2: f64,
    /// Distance between the relocated centroids (km).
    pub cdist: f64,
    /// Origin-time difference, cluster 2 minus cluster 1 (s).
    pub torgdif: f64,
    pub rms: f64,
    /// Median absolute residual (s).
    pub rmed: f64,
}

/// Grid-search parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SearchParams {
    pub boxwid: f64,
    pub nit: usize,
    pub norm: Norm,
    /// Evaluate the trials of a step in parallel (when there are enough
    /// observations); off inside bootstrap resamples, which already run in
    /// parallel.
    pub parallel: bool,
}

thread_local! {
    static TRIAL_SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// Reusable buffers.
#[derive(Default)]
pub(crate) struct Scratch {
    pub resid: Vec<f64>,
    pub work: Vec<f64>,
    pub weights: Vec<f64>,
}

/// Initial vertical width of the search box about the depth `dep0`: a
/// thinner box near and above the surface (`DIFCLUST`, `difclust*_3D`).
pub(crate) fn zboxwid(dep0: f64, boxwid: f64) -> f64 {
    if dep0 < 0.0 {
        boxwid.min(1.0)
    } else if dep0 < boxwid / 2.0 {
        (2.0 * dep0).max(1.0)
    } else {
        boxwid
    }
}

/// The shrinking-box grid search of `DIFCLUST` and `difclust*_3D`. Each of
/// `nit` iterations evaluates the 27 trials `trial(shift, half, i)` for
/// `i` in {-1, 0, 1}^3 (axis 0 outermost), keeps the first one with the
/// smallest misfit, sets `shift` to `shift_of(best)` and multiplies the
/// half-widths `half` by `shrink`. `eval` returns a trial's (misfit,
/// origin-time estimate); with `n_obs` of at least [`PARALLEL_MIN_OBS`]
/// the trials are evaluated in parallel, and the choice is the same for
/// any number of threads. Returns the best trial and its origin time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_search<T: Copy + Send + Sync>(
    nit: usize,
    mut half: [f64; 3],
    shrink: f64,
    n_obs: usize,
    parallel: bool,
    start: T,
    trial: impl Fn([f64; 3], [f64; 3], [f64; 3]) -> T,
    shift_of: impl Fn(&T) -> [f64; 3],
    eval: impl Fn(&T, &mut Scratch) -> Result<(f64, f64)> + Sync,
    scratch: &mut Scratch,
) -> Result<(T, f64)> {
    let mut shift = [0.0; 3];
    let mut best = start;
    let mut torg = 0.0;
    let mut trials = Vec::with_capacity(27);
    let mut results: Vec<Result<(f64, f64)>> = Vec::with_capacity(27);
    for _ in 0..nit {
        trials.clear();
        for a in [-1.0, 0.0, 1.0] {
            for b in [-1.0, 0.0, 1.0] {
                for c in [-1.0, 0.0, 1.0] {
                    trials.push(trial(shift, half, [a, b, c]));
                }
            }
        }
        results.clear();
        if parallel && n_obs >= PARALLEL_MIN_OBS {
            trials
                .par_iter()
                .map(|t| {
                    // One scratch per worker thread, kept between steps
                    // (`eval` does not re-enter rayon, so it is never
                    // borrowed twice).
                    TRIAL_SCRATCH.with(|s| eval(t, &mut s.borrow_mut()))
                })
                .collect_into_vec(&mut results);
        } else {
            results.extend(trials.iter().map(|t| eval(t, scratch)));
        }
        let mut fitbest = f64::INFINITY;
        for (k, r) in results.drain(..).enumerate() {
            let (fit, t) = r?;
            if fit < fitbest {
                fitbest = fit;
                best = trials[k];
                torg = t;
            }
        }
        shift = shift_of(&best);
        for h in half.iter_mut() {
            *h *= shrink;
        }
    }
    Ok((best, torg))
}

#[derive(Clone, Copy)]
struct Trial {
    lat1: f64,
    lon1: f64,
    dep1: f64,
    lat2: f64,
    lon2: f64,
    dep2: f64,
}

/// The P and S tables of a relocation, ready for the grid search's inner
/// loop.
pub(crate) struct Lookups<'a> {
    p: TableLookup<'a>,
    s: TableLookup<'a>,
}

impl<'a> Lookups<'a> {
    /// Lookups of validated tables ([`TravelTimeTables::validate`]).
    pub(crate) fn new(tables: &'a TravelTimeTables) -> Self {
        Self {
            p: TableLookup::new(&tables.p),
            s: TableLookup::new(&tables.s),
        }
    }

    /// The lookup of a phase.
    #[inline(always)]
    pub(crate) fn table(&self, phase: Phase) -> &TableLookup<'a> {
        match phase {
            Phase::P => &self.p,
            Phase::S => &self.s,
        }
    }
}

#[inline(always)]
fn travel_time(tables: &Lookups, phase: Phase, del: f64, depth: f64) -> Result<f64> {
    let t = tables.table(phase);
    // A `match`, not `ok_or`: building (and dropping) the error on every
    // lookup is measurable in the grid search.
    match t.travel_time(del, depth) {
        Some(t) => Ok(t),
        None => Err(GrowClustError::OutsideTable {
            distance_km: del,
            depth_km: depth,
        }),
    }
}

/// Residuals (observed minus predicted differential time) of a trial pair
/// of centroids.
fn residuals(
    trial: &Trial,
    obs: &[LinkObs],
    tables: &Lookups,
    cosqlat: f64,
    resid: &mut Vec<f64>,
) -> Result<()> {
    resid.clear();
    for o in obs {
        let del1 = flat_km(
            trial.lat1 + o.off1[0] - o.slat,
            trial.lon1 + o.off1[1] - o.slon,
            cosqlat,
        );
        let t1 = travel_time(tables, o.phase, del1, trial.dep1 + o.off1[2])?;
        let del2 = flat_km(
            trial.lat2 + o.off2[0] - o.slat,
            trial.lon2 + o.off2[1] - o.slon,
            cosqlat,
        );
        let t2 = travel_time(tables, o.phase, del2, trial.dep2 + o.off2[2])?;
        resid.push(o.tdif - (t2 + o.off2[3] - (t1 + o.off1[3])));
    }
    Ok(())
}

/// Misfit of residuals under `norm` and the matching origin-time estimate.
pub(crate) fn misfit(
    resid: &[f64],
    norm: Norm,
    scratch_work: &mut Vec<f64>,
    weights: &mut Vec<f64>,
) -> (f64, f64) {
    match norm {
        Norm::L1 => {
            scratch_work.clear();
            scratch_work.extend_from_slice(resid);
            let med = median_in_place(scratch_work);
            (resid.iter().map(|r| (r - med).abs()).sum(), med)
        }
        Norm::L2 => {
            let m = crate::stats::mean(resid);
            (resid.iter().map(|r| (r - m) * (r - m)).sum(), m)
        }
        Norm::RobustL2 => {
            let (m, fit) = robomean2(resid, 0.1, 10, weights);
            (fit, m)
        }
    }
}

/// Relocate two clusters, linked by `obs`, symmetrically about the
/// reference point `(lat0, lon0, dep0)`: a 3x3x3 grid search over the
/// displacement of cluster 1 (cluster 2 moves the opposite way), shrinking
/// the box by 0.67 per iteration. Returns the new centroids, their
/// separation and the residual statistics. `obs` must not be empty.
pub(crate) fn difclust(
    center: (f64, f64, f64),
    obs: &[LinkObs],
    tables: &Lookups,
    params: SearchParams,
    scratch: &mut Scratch,
) -> Result<ClusterFit> {
    debug_assert!(!obs.is_empty());
    let (qlat0, qlon0, qdep0) = center;
    let cosqlat = qlat0.to_radians().cos();
    let dlat = 0.5 * params.boxwid / DEGKM;
    let half = [dlat, dlat / cosqlat, 0.5 * zboxwid(qdep0, params.boxwid)];
    let start = Trial {
        lat1: qlat0,
        lon1: qlon0,
        dep1: qdep0,
        lat2: qlat0,
        lon2: qlon0,
        dep2: qdep0,
    };
    // Axes (latitude, longitude, depth), as the original's loops (iy, ix,
    // iz).
    let (best, torg) = box_search(
        params.nit,
        half,
        0.67,
        obs.len(),
        params.parallel,
        start,
        |s, h, i| Trial {
            lat1: qlat0 + s[0] + h[0] * i[0],
            lat2: qlat0 - s[0] - h[0] * i[0],
            lon1: qlon0 + s[1] + h[1] * i[1],
            lon2: qlon0 - s[1] - h[1] * i[1],
            dep1: qdep0 + s[2] + h[2] * i[2],
            dep2: qdep0 - s[2] - h[2] * i[2],
        },
        |b| [b.lat1 - qlat0, b.lon1 - qlon0, b.dep1 - qdep0],
        |t, s| {
            residuals(t, obs, tables, cosqlat, &mut s.resid)?;
            Ok(misfit(&s.resid, params.norm, &mut s.work, &mut s.weights))
        },
        scratch,
    )?;
    let Scratch { resid, work, .. } = scratch;
    let delkm = flat_km(best.lat2 - best.lat1, best.lon2 - best.lon1, cosqlat);
    let cdist = (delkm * delkm + (best.dep2 - best.dep1).powi(2)).sqrt();
    residuals(&best, obs, tables, cosqlat, resid)?;
    let mut ss = 0.0;
    work.clear();
    for r in resid.iter() {
        let r = r - torg;
        ss += r * r;
        work.push(r.abs());
    }
    let rms = (ss / obs.len() as f64).sqrt();
    let rmed = median_in_place(work);
    Ok(ClusterFit {
        lat1: best.lat1,
        lon1: best.lon1,
        dep1: best.dep1,
        lat2: best.lat2,
        lon2: best.lon2,
        dep2: best.dep2,
        cdist,
        torgdif: torg,
        rms,
        rmed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, VzModelType};
    use crate::velocity::{TravelTimeTables, VelocityModel};

    pub(crate) fn tables() -> TravelTimeTables {
        let depth = [0.0, 30.0];
        let vp = [6.0, 6.0];
        let vs = [0.0, 0.0];
        let cfg = Config {
            tt_dep1: 30.0,
            tt_del1: 100.0,
            tt_ddel: 1.0,
            vzmodel_type: VzModelType::Depth,
            ..Config::default()
        };
        TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), &cfg).unwrap()
    }

    /// Stations around a source region at (35, -117).
    fn stations() -> Vec<(f64, f64)> {
        (0..8)
            .map(|k| {
                let a = k as f64 * std::f64::consts::TAU / 8.0;
                (35.0 + 0.2 * a.cos(), -117.0 + 0.25 * a.sin())
            })
            .collect()
    }

    fn synth(
        tables: &TravelTimeTables,
        e1: (f64, f64, f64),
        e2: (f64, f64, f64),
        torg: f64,
    ) -> Vec<LinkObs> {
        let cos0 = 35f64.to_radians().cos();
        let mut obs = Vec::new();
        for (slat, slon) in stations() {
            for phase in [Phase::P, Phase::S] {
                let tt = |e: (f64, f64, f64)| {
                    let dy = e.0 - slat;
                    let dx = (e.1 - slon) * cos0;
                    tables
                        .table(phase)
                        .travel_time((dx * dx + dy * dy).sqrt() * DEGKM, e.2)
                        .unwrap()
                };
                obs.push(LinkObs {
                    tdif: tt(e2) - tt(e1) + torg,
                    phase,
                    slat,
                    slon,
                    off1: [0.0; 4],
                    off2: [0.0; 4],
                });
            }
        }
        obs
    }

    #[test]
    fn recovers_a_synthetic_pair_with_each_norm() {
        let t = tables();
        let e1 = (35.003, -117.002, 8.3);
        let e2 = (34.998, -116.999, 7.6);
        let obs = synth(&t, e1, e2, 0.05);
        let center = (
            (e1.0 + e2.0) / 2.0,
            (e1.1 + e2.1) / 2.0,
            (e1.2 + e2.2) / 2.0,
        );
        for norm in [Norm::L1, Norm::L2, Norm::RobustL2] {
            let fit = difclust(
                center,
                &obs,
                &Lookups::new(&t),
                SearchParams {
                    boxwid: 3.0,
                    nit: 25,
                    norm,
                    parallel: true,
                },
                &mut Scratch::default(),
            )
            .unwrap();
            assert!((fit.lat1 - e1.0).abs() * DEGKM < 0.01, "{norm:?} {fit:?}");
            assert!((fit.lon2 - e2.1).abs() * DEGKM < 0.01, "{norm:?} {fit:?}");
            assert!((fit.dep1 - e1.2).abs() < 0.01, "{norm:?} {fit:?}");
            assert!((fit.torgdif - 0.05).abs() < 1e-3, "{norm:?} {fit:?}");
            assert!(fit.rms < 1e-3 && fit.rmed < 1e-3, "{norm:?} {fit:?}");
            assert!(fit.cdist > 0.5 && fit.cdist < 1.5);
        }
    }

    #[test]
    fn near_surface_box_and_out_of_table() {
        let t = tables();
        let e1 = (35.0, -117.0, 0.4);
        let e2 = (35.001, -117.0, 0.6);
        let obs = synth(&t, e1, e2, 0.0);
        let p = SearchParams {
            boxwid: 3.0,
            nit: 10,
            norm: Norm::L1,
            parallel: true,
        };
        let lk = Lookups::new(&t);
        difclust(
            (35.0005, -117.0, 0.5),
            &obs,
            &lk,
            p,
            &mut Scratch::default(),
        )
        .unwrap();
        difclust(
            (35.0005, -117.0, -0.2),
            &obs,
            &lk,
            p,
            &mut Scratch::default(),
        )
        .unwrap();
        // a box reaching below the table is an error
        let err =
            difclust((35.0, -117.0, 29.5), &obs, &lk, p, &mut Scratch::default()).unwrap_err();
        assert!(matches!(err, GrowClustError::OutsideTable { .. }));
    }
}
