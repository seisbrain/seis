//! The location of one event (`hyloc.for`, `hytrl.for`, the event summary
//! statistics of `hylst.for`, `hydatum.for` and `QUALITY` of `hysum.for`)
//! and the parallel driver.

use seis_core::geo;
use seis_core::units::in_m;

use crate::config::{Config, DistanceWeighting};
use crate::error::HypoError;
use crate::input::{
    FixMode, PHASE_WINDOW_MINUTES, Phase, Picks, Stations, Trial, Trials, fits_card,
};
use crate::model::{CrustModel, MM, SModel};
use crate::result::{ErrorAxis, Location, Locations, PickRow, Remark, Status};
use crate::solve::{Errors, SolveParams, hysol};
use crate::travel::{Prepared, Ray};
use crate::utm::{StationTerms, origin_meridian};
use rayon::prelude::*;
use seis_check::CheckError;
use std::f64::consts::PI;

/// Kilometres per degree of latitude used to move the epicenter.
const KM_PER_DEG: f64 = 111.19;
/// Number of residual weighting passes per iteration (`NRES`).
const NRES: usize = 2;
/// Iterations beyond `max_iterations` after which a solution that keeps
/// moving back and forth is accepted (a guard the original lacks).
const EXTRA_ITERATIONS: i64 = 100;

/// Locate every event. Events are independent and located in parallel; the
/// results do not depend on the number of threads.
///
/// Inconsistent arrays and invalid parameters, models or stations are
/// errors. An invalid pick or trial fails only its event
/// ([`Status::InvalidData`]).
pub fn locate(
    config: &Config,
    model: &CrustModel,
    stations: &Stations,
    picks: &Picks,
    trials: Option<&Trials>,
) -> Result<Locations, HypoError> {
    check(config, model)?;
    stations.validate()?;
    picks.validate()?;
    if let Some(t) = trials {
        t.validate(picks.n_events())?;
    }
    let net = Network::new(config, *stations);
    let results: Vec<(Location, Vec<PickRow>)> = (0..picks.n_events())
        .into_par_iter()
        .map(|e| locate_one(config, model, &net, picks, trials, e))
        .collect();
    Ok(Locations::collect(results))
}

/// The checks of [`locate`] that need no data: the configuration, the
/// models, and the trial depths against the top of the P model.
pub fn check(config: &Config, model: &CrustModel) -> Result<(), HypoError> {
    config.validate()?;
    model.validate()?;
    let top = model.p.min_depth();
    if let Some(i) = config.trial_depths.iter().position(|&z| z < top) {
        let rule = format!("must not be above the model top ({} m)", in_m(top));
        let e = CheckError::value("trial_depths", rule).at(i);
        return Err(e.got(in_m(config.trial_depths[i])).into());
    }
    Ok(())
}

/// Station quantities shared by all events.
struct Network<'a> {
    st: Stations<'a>,
    /// Coordinates used for distances (rounded to 0.01 minute in legacy
    /// mode, as `hysta.for` stores them).
    latitude: Vec<f64>,
    longitude: Vec<f64>,
    site: Vec<usize>,
    /// Latitude-only terms of the distance calculation.
    terms: Vec<StationTerms>,
}

impl<'a> Network<'a> {
    fn new(cfg: &Config, st: Stations<'a>) -> Self {
        let round = |x: f64| {
            if cfg.legacy_hypoinverse141 {
                (x * 6000.0).round() / 6000.0
            } else {
                x
            }
        };
        let latitude: Vec<f64> = st.latitude.iter().map(|&x| round(x)).collect();
        Self {
            st,
            terms: latitude.iter().map(|&x| StationTerms::new(x)).collect(),
            latitude,
            longitude: st.longitude.iter().map(|&x| round(x)).collect(),
            site: st.sites(),
        }
    }
}

/// One arrival time of the event being located.
struct Obs {
    station: usize,
    phase: Phase,
    /// Arrival time relative to the event reference time.
    time: f64,
    code: usize,
}

/// Inputs shared by all iterations of one event.
struct Event<'e, 'a> {
    cfg: &'e Config,
    model: &'e CrustModel,
    net: &'e Network<'a>,
    st: &'e Stations<'a>,
    obs: Vec<Obs>,
    /// Distinct stations of the readings, and the index into it of each
    /// reading's station.
    stations: Vec<usize>,
    slot: Vec<usize>,
    /// Reference time (earliest pick) subtracted from all times.
    tref: f64,
    /// Depth datum (m above sea level) at which the model is cut, and the
    /// number of sites it averages; `None` for a model that is hung at the
    /// datum of the solution.
    cut: Option<(f64, i64)>,
}

/// The picks of event `e` kept by the time window (`hyphs.for`): global
/// indices of the picks whose card's minute (see [`Picks`]) is at most
/// [`PHASE_WINDOW_MINUTES`] from the minute of the trial origin time, else
/// of the event's first card.
fn window(picks: &Picks, trial: &Trial, e: usize) -> Vec<usize> {
    let range = picks.range(e);
    let minute = |t: f64| (t / 60.0).floor();
    // The minute of each pick's card.
    let card: Vec<f64> = range
        .clone()
        .map(|i| {
            if i > range.start
                && picks.phase[i] == Phase::S as i64
                && picks.phase[i - 1] == Phase::P as i64
                && picks.station[i] == picks.station[i - 1]
            {
                let p = minute(picks.time[i - 1]);
                if fits_card(picks.time[i] - 60.0 * p) {
                    return p;
                }
            }
            minute(picks.time[i])
        })
        .collect();
    let reference = if trial.origin_time.is_finite() {
        minute(trial.origin_time)
    } else if let Some(&first) = card.first() {
        first
    } else {
        return Vec::new();
    };
    range
        .zip(&card)
        .filter(|&(_, &m)| (m - reference).abs() <= PHASE_WINDOW_MINUTES)
        .map(|(i, _)| i)
        .collect()
}

impl<'e, 'a> Event<'e, 'a> {
    /// The event made of the picks `kept` (validated by `first_invalid`).
    fn new(
        cfg: &'e Config,
        model: &'e CrustModel,
        net: &'e Network<'a>,
        picks: &Picks,
        kept: &[usize],
    ) -> Self {
        let tref = kept
            .iter()
            .map(|&i| picks.time[i])
            .fold(f64::INFINITY, f64::min);
        let obs = kept
            .iter()
            .map(|&i| Obs {
                station: picks.station[i] as usize,
                phase: Phase::from_code(picks.phase[i]).unwrap_or(Phase::P),
                time: picks.time[i] - tref,
                code: picks.weight_code[i] as usize,
            })
            .collect::<Vec<Obs>>();
        let mut stations: Vec<usize> = obs.iter().map(|o| o.station).collect();
        stations.sort_unstable();
        stations.dedup();
        let slot = obs
            .iter()
            .map(|o| {
                stations
                    .binary_search(&o.station)
                    .expect("a reading station")
            })
            .collect();
        Self {
            cfg,
            model,
            net,
            st: &net.st,
            obs,
            stations,
            slot,
            tref,
            cut: None,
        }
    }
}

fn locate_one(
    cfg: &Config,
    model: &CrustModel,
    net: &Network,
    picks: &Picks,
    trials: Option<&Trials>,
    e: usize,
) -> (Location, Vec<PickRow>) {
    let range = picks.range(e);
    let failed = |status, invalid_pick: i64| {
        let mut loc = Location::failed(status, f64::NAN, 0);
        loc.invalid_pick = invalid_pick;
        (loc, vec![PickRow::NAN; range.len()])
    };
    if let Some(i) = picks.first_invalid(range.clone(), net.st.len()) {
        return failed(Status::InvalidData, i as i64);
    }
    let trial = match trials.map(|t| t.get(e, &model.p)) {
        None => Trial::NONE,
        Some(Some(t)) => t,
        Some(None) => return failed(Status::InvalidData, -1),
    };
    let kept = window(picks, &trial, e);
    let mut ev = Event::new(cfg, model, net, picks, &kept);
    // Layers below sea level begin at the datum of the trial epicenter.
    let below;
    if model.below_sea_level() && !ev.obs.is_empty() {
        let datum = ev.datum_at(ev.epicenter(&trial));
        below = model.cut(datum.0 / 1000.0);
        ev.model = &below;
        ev.cut = Some(datum);
    }
    let depths: Vec<f64> = if trial.depth.is_finite() {
        vec![trial.depth]
    } else if cfg.fix_depth || trial.fix != FixMode::Free {
        vec![cfg.trial_depths[0]]
    } else {
        cfg.trial_depths.clone()
    };
    // A source on a layer top is below it, however the sums with the datum round.
    let on_top = |z0: f64| {
        let mut tops = layer_tops(ev.model, ev.has_s());
        tops.find(|t| (t - z0).abs() <= MM).unwrap_or(z0)
    };
    let cut = ev.cut.is_some();
    let depths = depths.into_iter().map(|z| if cut { on_top(z) } else { z });
    let mut best: Option<(Location, Vec<PickRow>)> = None;
    for z0 in depths {
        let cand = ev.locate(&trial, z0);
        if best.as_ref().is_none_or(|(b, _)| rank(&cand.0) < rank(b)) {
            best = Some(cand);
        }
    }
    // There is at least one trial depth.
    let (loc, rows) = best.unwrap_or_else(|| failed(Status::Insufficient, -1));
    if kept.len() == range.len() {
        return (loc, rows);
    }
    // Rows in input order, with the skipped picks marked.
    let mut out = vec![PickRow::SKIPPED; range.len()];
    for (k, row) in kept.iter().zip(rows) {
        out[k - range.start] = row;
    }
    (loc, out)
}

/// Depth datum (m above sea level) of each event at its trial epicenter,
/// where [`locate`] cuts layers below sea level, and as
/// [`Location::depth_datum`] would be for a solution there: the mean
/// elevation of up to 5 sites closest to the epicenter among the stations
/// of the event's picks (within the time window). 0 for models with depths
/// below sea level; NaN without picks. Adding it (in
/// km) to a depth below sea level gives the model depth.
pub fn trial_datums(
    config: &Config,
    model: &CrustModel,
    stations: &Stations,
    picks: &Picks,
    trials: &Trials,
) -> Result<Vec<f64>, HypoError> {
    config.validate()?;
    model.validate()?;
    stations.validate()?;
    picks.validate()?;
    trials.validate(picks.n_events())?;
    let net = Network::new(config, *stations);
    Ok((0..picks.n_events())
        .into_par_iter()
        .map(|e| {
            if !model.p.depth_below_surface() {
                return 0.0;
            }
            let range = picks.range(e);
            let trial = match trials.get(e, &model.p) {
                Some(t) if picks.first_invalid(range, net.st.len()).is_none() => t,
                _ => return f64::NAN,
            };
            let kept = window(picks, &trial, e);
            let ev = Event::new(config, model, &net, picks, &kept);
            if ev.obs.is_empty() {
                return f64::NAN;
            }
            ev.datum_at(ev.epicenter(&trial)).0
        })
        .collect())
}

/// Ordering of candidate solutions from different trial depths: usable
/// solutions first (one stopped far from the stations is none), then the
/// smallest RMS.
fn rank(loc: &Location) -> (u8, f64) {
    let s = match loc.status {
        Status::Located if !loc.stopped_far => 0,
        Status::Located => 1,
        Status::TooFewReadings => 1,
        _ => 2,
    };
    let rms = if loc.rms.is_nan() {
        f64::INFINITY
    } else {
        loc.rms
    };
    (s, rms)
}

/// Travel-time quantities of one reading at the current hypocenter.
#[derive(Clone, Copy)]
struct Calc {
    /// Calculated travel time, scaled for S if needed (s).
    tcal: f64,
    /// Station delay (s).
    delay: f64,
    /// Factor from P to S derivatives.
    psfac: f64,
    dtdr: f64,
    dtdz: f64,
    takeoff: f64,
}

/// Half-cosine taper from 1 at `x = 0` to 0 at `x = 1`.
fn cos_taper(x: f64) -> f64 {
    0.5 + 0.5 * (PI * x).cos()
}

/// Cosine taper of the distance weight (`hyloc` loop 50).
fn distance_taper(dis: f64, start: f64, end: f64) -> f64 {
    if dis > end {
        0.0
    } else {
        cos_taper((dis - start) / (end - start))
    }
}

/// Weighted RMS of the residuals `r` with weights `w`, normalized by
/// `norm2` (the sum of squared weights).
fn weighted_rms(w: &[f64], r: &[f64], norm2: f64) -> f64 {
    (w.iter().zip(r).map(|(w, r)| (w * r).powi(2)).sum::<f64>() / norm2).sqrt()
}

/// Scale distances `(start, end)` of a distance weighting.
fn taper_bounds(w: &DistanceWeighting, d2: f64) -> (f64, f64) {
    let scale = d2.max(w.cutoff);
    (scale * w.factor1, scale * w.factor2)
}

/// Iteration state that is reported at the end.
struct Solution {
    t1: f64,
    lat: f64,
    lon: f64,
    z: f64,
    dist: Vec<f64>,
    az: Vec<f64>,
    calc: Vec<Calc>,
    r: Vec<f64>,
    w: Vec<f64>,
    rms: f64,
    nwr: usize,
    nws: usize,
    itr: i64,
    nfree: usize,
    singular_values: [f64; 4],
    importance: Vec<f64>,
    errors: Option<Errors>,
    conerr: bool,
    lfreew: bool,
    stopped_far: bool,
}

impl Event<'_, '_> {
    /// The ray of reading `i` at distance `dist` from a source at depth `z`.
    /// P readings, and S readings timed by a P/S ratio, share their
    /// station's P ray, which `p_rays` keeps for the iteration.
    fn ray(
        &self,
        i: usize,
        dist: f64,
        z: f64,
        terms: &[Option<Prepared>; 2],
        p_rays: &mut [Option<Ray>],
    ) -> Option<Ray> {
        let o = &self.obs[i];
        let elev = self.st.elevation[o.station];
        let legacy = self.cfg.legacy_hypoinverse141;
        if let (Phase::S, SModel::Model(m)) = (o.phase, &self.model.s) {
            return m.ray_with_terms(terms[1].as_ref(), dist, z, elev, legacy);
        }
        let slot = &mut p_rays[self.slot[i]];
        if slot.is_none() {
            *slot = Some(
                self.model
                    .p
                    .ray_with_terms(terms[0].as_ref(), dist, z, elev, legacy)?,
            );
        }
        *slot
    }

    /// The calculated time of reading `o` from its ray.
    fn calc(&self, o: &Obs, ray: Ray) -> Calc {
        let j = o.station;
        let p_delay = self.st.p_delay(j);
        let (psfac, psb, delay) = match (o.phase, &self.model.s) {
            (Phase::P, _) => (1.0, 0.0, p_delay),
            (Phase::S, SModel::Ratio { vp_vs, offset }) => (
                *vp_vs,
                *offset,
                self.st.s_delay.map_or(vp_vs * p_delay, |d| d[j]),
            ),
            (Phase::S, SModel::Model(_)) => (1.0, 0.0, self.st.s_delay.map_or(p_delay, |d| d[j])),
        };
        // Hypoinverse keeps calculated times in whole hundredths of a second
        // (`MTCAL`, truncated).
        let time = if self.cfg.legacy_hypoinverse141 {
            (ray.time * 100.0).trunc() / 100.0
        } else {
            ray.time
        };
        Calc {
            tcal: time * psfac + psb,
            delay,
            psfac,
            dtdr: ray.dtdr,
            dtdz: ray.dtdz,
            takeoff: ray.takeoff,
        }
    }

    /// Index of the reading that sets the trial epicenter and origin time:
    /// the earliest weighted P (the last of equal times, as in `hytrl`),
    /// else the earliest weighted reading, else the earliest reading.
    fn first_arrival(&self) -> usize {
        let earliest = |accept: &dyn Fn(&Obs) -> bool| {
            let mut best: Option<usize> = None;
            for (i, o) in self.obs.iter().enumerate() {
                if accept(o) && best.is_none_or(|b| o.time <= self.obs[b].time) {
                    best = Some(i);
                }
            }
            best
        };
        earliest(&|o| o.phase == Phase::P && o.code <= 3)
            .or_else(|| earliest(&|o| o.code <= 3))
            .or_else(|| earliest(&|_| true))
            .unwrap_or(0)
    }

    /// Whether the event has S readings.
    fn has_s(&self) -> bool {
        self.obs.iter().any(|o| o.phase == Phase::S)
    }

    /// Trial epicenter (`hytrl`): the one given, else next to the station of
    /// the first arrival.
    fn epicenter(&self, trial: &Trial) -> (f64, f64) {
        let first = self.obs[self.first_arrival()].station;
        let lat = if trial.latitude.is_finite() {
            trial.latitude
        } else {
            self.net.latitude[first] + 0.005
        };
        let lon = if trial.longitude.is_finite() {
            trial.longitude
        } else {
            self.net.longitude[first] - 0.005
        };
        (lat, lon)
    }

    /// Locate from trial depth `z0`.
    fn locate(&self, trial: &Trial, z0: f64) -> (Location, Vec<PickRow>) {
        let n_obs = self.obs.len();
        if n_obs == 0 || self.stations.len() < 3 {
            return (
                Location::failed(Status::Insufficient, z0, 0),
                vec![PickRow::NAN; n_obs],
            );
        }
        match self.iterate(trial, z0) {
            Ok(sol) => self.finish(sol, trial, z0),
            Err((status, itr)) => (Location::failed(status, z0, itr), vec![PickRow::NAN; n_obs]),
        }
    }

    /// The iterations of `hyloc`. On failure returns the status and the
    /// iteration reached.
    fn iterate(&self, trial: &Trial, z0: f64) -> Result<Solution, (Status, i64)> {
        let cfg = self.cfg;
        let dam = &cfg.damping;
        let m = self.obs.len();

        let (depfix, hypofix, allfix) = fix_flags(cfg, trial);

        // Trial hypocenter (hytrl).
        let first = &self.obs[self.first_arrival()];
        let (mut lat, mut lon) = self.epicenter(trial);
        let mut t1 = if trial.origin_time.is_finite() {
            trial.origin_time - self.tref
        } else {
            first.time - 2.0
        };
        let mut z = if depfix || cfg.legacy_hypoinverse141 {
            z0
        } else {
            start_depth(self.model, self.has_s(), z0)
        };

        let mut n = if cfg.max_iterations == 0 { 4 } else { 3 };
        let mut itr: i64 = 0;
        let mut lfreew = true;
        let mut done = false;
        let mut rmsmin = 10000.0;
        let mut oldrms = 10000.0;
        let mut rr = 10000.0;
        let mut lzfix = true;
        let mut jbac = 0;
        let mut y = [0.0; 4];
        let mut conerr;
        let mut stopped_far = false;
        let mut nfree = 0;
        let mut singular_values = [0.0; 4];
        let mut importance = Vec::new();
        let mut errors = None;
        let lim = self.model.p.elevation_limit();
        let damp_after = cfg.max_iterations * 3 / 5;

        let mut dist = vec![0.0; m];
        let mut az = vec![0.0; m];
        let mut w = vec![0.0; m];
        let mut r = vec![0.0; m];
        let mut calc = Vec::with_capacity(m);
        let mut sdist = vec![0.0; self.stations.len()];
        let mut saz = vec![0.0; self.stations.len()];
        let mut p_rays = vec![None; self.stations.len()];
        let (mut rms, mut nwr, mut nws);

        loop {
            itr += 1;

            // Distances, azimuths and the two closest weighted stations.
            let (mut d1, mut d2) = (10000.0, 10000.0);
            let bigmo = origin_meridian(lat);
            for (k, &j) in self.stations.iter().enumerate() {
                (sdist[k], saz[k]) =
                    self.net.terms[j].distance_azimuth(bigmo, lon, self.net.longitude[j]);
            }
            for (i, o) in self.obs.iter().enumerate() {
                let (d, a) = (sdist[self.slot[i]], saz[self.slot[i]]);
                dist[i] = d;
                // Hypoinverse keeps azimuths in whole degrees, truncated
                // within (-180, 180] (`KAZEM`).
                az[i] = if self.cfg.legacy_hypoinverse141 {
                    let signed = if a > 180.0 { a - 360.0 } else { a };
                    signed.trunc()
                } else {
                    a
                };
                if o.code > 3 || d == d1 || d == d2 {
                    continue;
                }
                if d < d1 {
                    if d2 != d1 {
                        d2 = d1;
                    }
                    d1 = d;
                } else if d < d2 {
                    d2 = d;
                }
            }
            let dscale = if d2 < 10000.0 { d2 } else { d1 };
            if d2 > dam.d2far {
                done = true;
                stopped_far = true;
            }
            if itr > cfg.max_iterations + EXTRA_ITERATIONS {
                done = true;
            }

            // Reading weights with distance weighting.
            let (ta, tb) = taper_bounds(&cfg.distance_weighting, dscale);
            let (tc, td) = taper_bounds(&cfg.initial_distance_weighting, dscale);
            for (i, o) in self.obs.iter().enumerate() {
                let mut wfac = self.st.weight(o.station);
                let d = dist[i];
                let main_on = itr >= cfg.distance_weighting.start_iteration || hypofix;
                let first_on = itr >= cfg.initial_distance_weighting.start_iteration || hypofix;
                if d >= ta && main_on && lfreew {
                    wfac *= distance_taper(d, ta, tb);
                } else if d >= tc && first_on && lfreew {
                    wfac *= distance_taper(d, tc, td);
                }
                w[i] = if o.code < 4 {
                    let base = cfg.code_weights[o.code] * wfac;
                    match o.phase {
                        Phase::P => base,
                        Phase::S => base * cfg.s_weight,
                    }
                } else {
                    0.0
                };
            }
            if m < 4 {
                return Err((Status::Insufficient, itr));
            }

            // Travel times, residuals and derivatives.
            calc.clear();
            let terms = [
                self.model.p.depth_terms(z),
                match &self.model.s {
                    SModel::Model(m) => m.depth_terms(z),
                    SModel::Ratio { .. } => None,
                },
            ];
            p_rays.fill(None);
            for (i, o) in self.obs.iter().enumerate() {
                let ray = self
                    .ray(i, dist[i], z, &terms, &mut p_rays)
                    .ok_or((Status::TravelTimeFailure, itr))?;
                let c = self.calc(o, ray);
                r[i] = o.time - c.tcal - c.delay - t1;
                calc.push(c);
            }

            // Residual weighting, applied NRES times.
            for _ in 0..NRES {
                let wnorm2: f64 = w.iter().map(|x| x * x).sum();
                if wnorm2 == 0.0 {
                    return Err((Status::Insufficient, itr));
                }
                let rmswt = weighted_rms(&w, &r, wnorm2);
                let rw = &cfg.residual_weighting;
                let scale = rmswt.max(rw.cutoff);
                let span = (rw.factor2 - rw.factor1) * scale;
                let on = (itr >= rw.start_iteration || hypofix) && lfreew;
                for i in 0..m {
                    if on && w[i] != 0.0 {
                        let res = (r[i].abs() - rw.factor1 * scale) / span;
                        if res > 1.0 {
                            w[i] = 0.0;
                        } else if res > 0.0 {
                            w[i] *= cos_taper(res);
                        }
                    }
                }
            }
            // Normalize the weights to a mean of 1 over the readings counted
            // by the last residual weighting pass.
            let rw_on = (itr >= cfg.residual_weighting.start_iteration || hypofix) && lfreew;
            let counted: Vec<bool> = w.iter().map(|&x| !rw_on || x != 0.0).collect();
            let wnorm: f64 = w
                .iter()
                .zip(&counted)
                .filter(|(_, c)| **c)
                .map(|(x, _)| x)
                .sum();
            let ncount = counted.iter().filter(|c| **c).count();
            if wnorm <= 0.0 {
                return Err((Status::Insufficient, itr));
            }
            let wfac = ncount as f64 / wnorm;
            let mut wnorm2 = 0.0;
            let mut sum = 0.0;
            nwr = 0;
            nws = 0;
            let mut rows = Vec::with_capacity(m);
            let mut rhs = Vec::with_capacity(m);
            for i in 0..m {
                w[i] *= wfac;
                wnorm2 += w[i] * w[i];
                sum += (r[i] * w[i]).powi(2);
                if w[i] > 0.1 {
                    nwr += 1;
                    if self.obs[i].phase == Phase::S {
                        nws += 1;
                    }
                }
                let c = &calc[i];
                let (sa, ca) = az[i].to_radians().sin_cos();
                let tr = c.psfac * c.dtdr;
                rows.push([
                    w[i],
                    -tr * ca * w[i],
                    -tr * sa * w[i],
                    c.psfac * c.dtdz * w[i],
                ]);
                rhs.push(r[i] * w[i]);
            }
            rms = (sum / wnorm2).sqrt();

            if nwr < 4 && lfreew {
                lfreew = !cfg.keep_weak_events;
                if lfreew {
                    return Err((Status::Insufficient, itr));
                }
            }
            if hypofix {
                done = true;
            }
            if itr > cfg.distance_weighting.start_iteration
                && itr > cfg.residual_weighting.start_iteration
                && !done
            {
                done = (((oldrms - rms).abs() < cfg.min_rms_change || rr < cfg.min_adjustment)
                    && (!lzfix || depfix))
                    || (itr > cfg.max_iterations && rms < rmsmin + dam.rback);
            }

            if rms > rmsmin + dam.rback && !done {
                // The RMS went up: move back toward the previous hypocenter.
                jbac += 1;
                oldrms = rms;
                rmsmin = f64::min(rmsmin, rms);
                let f = if jbac == 1 {
                    -dam.bacfac
                } else {
                    1.0 - dam.bacfac
                };
                for v in y.iter_mut() {
                    *v *= f;
                }
                rr *= f.abs();
                conerr = true;
            } else {
                let damp = if itr > damp_after {
                    0.5 * dam.damp
                } else {
                    dam.damp
                };
                let params = SolveParams {
                    eigtol: dam.eigtol,
                    damp,
                    final_step: done,
                    sigma_sq: cfg.pick_uncertainty.powi(2) + cfg.rms_error_factor * rms * rms,
                };
                let step = hysol(&rows, &rhs, n, &params);
                y = step.y;
                nfree = step.nfree;
                singular_values = step.singular_values;
                if done {
                    importance = step.importance;
                    errors = step.errors;
                }
                conerr = false;

                // Keep the hypocenter below the surface (or reference
                // elevation).
                if z + y[3] < -lim {
                    conerr = true;
                    if y[3] != 0.0 {
                        let f = -dam.dzair * (lim + z) / y[3];
                        y[3] = -dam.dzair * (lim + z);
                        for v in y.iter_mut().take(3) {
                            *v *= f;
                        }
                    }
                }
                if y[3].abs() > dam.dzmax {
                    conerr = true;
                    y[3] *= dam.dzmax / (y[3].abs() + dam.dzmax);
                }
                oldrms = rms;
                rmsmin = f64::min(rmsmin, rms);
                jbac = 0;
                rr = (y[1] * y[1] + y[2] * y[2] + y[3] * y[3]).sqrt();
                if rr > dam.dxmax {
                    conerr = true;
                    let f = dam.dxmax / rr;
                    for v in y.iter_mut() {
                        *v *= f;
                    }
                    rr = (y[1] * y[1] + y[2] * y[2] + y[3] * y[3]).sqrt();
                }
            }

            // With a fixed hypocenter only the origin time is adjusted, by
            // the weighted mean residual.
            if (cfg.max_iterations == 0 || hypofix) && !allfix {
                let wsum: f64 = w.iter().sum();
                let dt = w.iter().zip(&r).map(|(w, r)| w * r).sum::<f64>() / wsum;
                t1 += dt;
                for v in r.iter_mut() {
                    *v -= dt;
                }
                rms = weighted_rms(&w, &r, wnorm2);
            }
            if done {
                break;
            }

            // Take the step.
            t1 += y[0];
            lat += y[1] / KM_PER_DEG;
            lon += y[2] / (KM_PER_DEG * lat.to_radians().cos());
            z += y[3];
            n = 3;
            if rr < dam.dxfix && !depfix {
                lzfix = false;
            }
            if !lzfix {
                n = 4;
            }
        }

        Ok(Solution {
            t1,
            lat,
            lon,
            z,
            dist,
            az,
            calc,
            r,
            w,
            rms,
            nwr,
            nws,
            itr,
            nfree,
            singular_values,
            importance,
            errors,
            conerr,
            lfreew,
            stopped_far,
        })
    }

    /// [`Event::datum`] for an epicenter (degrees).
    fn datum_at(&self, (lat, lon): (f64, f64)) -> (f64, i64) {
        let bigmo = origin_meridian(lat);
        let dist: Vec<f64> = self
            .obs
            .iter()
            .map(|o| {
                let j = o.station;
                self.net.terms[j]
                    .distance_azimuth(bigmo, lon, self.net.longitude[j])
                    .0
            })
            .collect();
        self.datum(&dist)
    }

    /// Depth datum (m above sea level) and the number of sites it averages
    /// (`hydatum.for`): the mean elevation of up to 5 sites within 100 km
    /// and at or above `min_datum_elevation`, closest first by the reading
    /// distances `dist`; the closest station's elevation if there is none.
    fn datum(&self, dist: &[f64]) -> (f64, i64) {
        let cfg = self.cfg;
        let mut order: Vec<usize> = (0..self.obs.len()).collect();
        order.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]));
        let mut chosen: Vec<(usize, f64)> = Vec::new();
        for &i in &order {
            let j = self.obs[i].station;
            let elev = self.st.elevation[j];
            let site = self.net.site[j];
            if elev < cfg.min_datum_elevation
                || dist[i] > 100.0
                || chosen.iter().any(|c| c.0 == site)
            {
                continue;
            }
            chosen.push((site, elev));
            if chosen.len() == 5 {
                break;
            }
        }
        if chosen.is_empty() {
            return (self.st.elevation[self.obs[order[0]].station], 0);
        }
        let mean = chosen.iter().map(|c| c.1).sum::<f64>() / chosen.len() as f64;
        // `hydatum.for` rounds the mean to whole metres (`NINT`).
        let mean = if cfg.legacy_hypoinverse141 {
            mean.round()
        } else {
            mean
        };
        (mean, chosen.len() as i64)
    }

    /// Event statistics and per-pick output (`hylst`, `hydatum`, `hysum`).
    fn finish(&self, s: Solution, trial: &Trial, z0: f64) -> (Location, Vec<PickRow>) {
        let cfg = self.cfg;
        let m = self.obs.len();
        let n_valid = self.obs.iter().filter(|o| o.code < 4).count();

        // Gap and closest distance over weighted readings.
        let weighted: Vec<usize> = (0..m).filter(|&i| s.w[i] >= 0.1).collect();
        let mut min_distance = f64::NAN;
        for &i in &weighted {
            min_distance = if min_distance.is_nan() {
                s.dist[i]
            } else {
                min_distance.min(s.dist[i])
            };
        }
        let gap = largest_gap(weighted.iter().map(|&i| s.az[i]).collect());

        let (datum, datum_stations) = match self.cut {
            Some(datum) => datum,
            None if self.model.p.depth_below_surface() => self.datum(&s.dist),
            None => (0.0, 0),
        };
        let depth = s.z - datum / 1000.0;

        let (_, hypofix, allfix) = fix_flags(cfg, trial);
        let mut remark = if s.itr > cfg.max_iterations || s.conerr || !s.lfreew {
            Remark::Convergence
        } else {
            Remark::None
        };
        if s.nfree < 4 {
            remark = Remark::DepthFixed;
        }
        if hypofix {
            remark = Remark::HypocenterFixed;
        }
        if allfix {
            remark = Remark::AllFixed;
        }

        let errors = s.errors.as_ref();
        let axes = errors.map_or([ErrorAxis::NAN; 3], |e| {
            [0, 1, 2].map(|k| ErrorAxis {
                length: e.axis_length[k],
                azimuth: e.axis_azimuth[k],
                dip: e.axis_dip[k],
            })
        });
        let erh = errors.map_or(f64::NAN, |e| e.erh);
        let erz = errors.map_or(f64::NAN, |e| e.erz);
        // QUALITY gets the reported depth `ZREP`: the model depth, as
        // `hydatum.for` reports it by default (GEO F).
        let quality = quality(s.rms, gap, erh, erz, s.nwr, s.z, min_distance);
        let status = if s.nwr as i64 >= cfg.min_stations {
            Status::Located
        } else {
            Status::TooFewReadings
        };
        let loc = Location {
            status,
            invalid_pick: -1,
            origin_time: self.tref + s.t1,
            latitude: s.lat,
            longitude: geo::normalize_longitude(s.lon),
            depth,
            model_depth: s.z,
            depth_datum: datum,
            datum_stations,
            rms: s.rms,
            erh,
            erz,
            error_axes: axes,
            covariance: errors.map_or([[f64::NAN; 4]; 4], |e| e.covariance),
            singular_values: s.singular_values,
            n_weighted: s.nwr as i64,
            n_s_weighted: s.nws as i64,
            n_valid: n_valid as i64,
            gap,
            min_distance,
            iterations: s.itr,
            n_free: s.nfree as i64,
            remark,
            quality,
            stopped_far: s.stopped_far,
            trial_depth: z0,
        };
        let picks = (0..m)
            .map(|i| PickRow {
                residual: s.r[i],
                weight: s.w[i],
                distance: s.dist[i],
                azimuth: s.az[i].rem_euclid(360.0),
                takeoff: s.calc[i].takeoff,
                travel_time: s.calc[i].tcal,
                delay: s.calc[i].delay,
                importance: s.importance.get(i).copied().unwrap_or(f64::NAN),
                skipped: false,
            })
            .collect();
        (loc, picks)
    }
}

/// Largest azimuthal gap (`hylst`): the largest over readings of the
/// smallest clockwise angle back to another reading, in O(m log m). Each
/// reading's angle is to the closest strictly smaller azimuth, else to the
/// largest azimuth less 360, else 360 (all readings at one azimuth).
/// `gap_matches_pairwise_loop` checks it bit for bit against the pairwise
/// loop of `hylst`.
fn largest_gap(mut az: Vec<f64>) -> f64 {
    // The pairwise loop finds no angle from a NaN azimuth.
    if az.iter().any(|a| a.is_nan()) {
        return 360.0;
    }
    az.sort_by(f64::total_cmp);
    let m = az.len();
    let Some(&max) = az.last() else { return 0.0 };
    let mut gap: f64 = 0.0;
    let mut k = 0;
    while k < m {
        let a = az[k];
        let mut end = k + 1;
        while end < m && az[end] == a {
            end += 1;
        }
        let mut mingap: f64 = 360.0;
        if k > 0 {
            mingap = mingap.min(a - az[k - 1]);
        }
        if a < max || end - k > 1 {
            let mut g = a - max;
            if g <= 0.0 {
                g += 360.0;
            }
            mingap = mingap.min(g);
        }
        gap = gap.max(mingap);
        k = end;
    }
    gap
}

/// A free trial depth this close to a layer top (km) starts below it.
const NEAR_TOP: f64 = 0.2;

/// How far below the layer top (km).
const BELOW_TOP: f64 = 0.5;

/// The layer tops (km) of the P model, then those of the S model if `s`.
fn layer_tops(model: &CrustModel, s: bool) -> impl Iterator<Item = f64> {
    let s_tops = match &model.s {
        SModel::Model(m) if s => m.layer_tops(),
        _ => &[],
    };
    model.p.layer_tops().iter().chain(s_tops).copied()
}

/// The depth (km) from which the iterations of a free trial depth `z0`
/// start: [`BELOW_TOP`] below the deepest layer top near it, else `z0`. Under
/// a layer thinner than twice that the next top counts instead, once, and if
/// the layer there is thin too, the start is in its middle. The tops are
/// those of the P model and, for an event with `s_readings`, of the S model.
///
/// Deviation: the original starts at `z0`. From a source on a layer top or
/// just below it the direct rays to distant stations are nearly horizontal,
/// with a depth derivative of 0, and the depth may never move; from one just
/// above, the first step may end there. In a thin layer both are near.
fn start_depth(model: &CrustModel, s_readings: bool, z0: f64) -> f64 {
    // the top of the first layer is the surface
    let tops = || layer_tops(model, s_readings).filter(|&t| t > 0.0);
    let next = |top: f64| {
        tops()
            .filter(|&t| t > top + MM)
            .fold(f64::INFINITY, f64::min)
    };
    let near = tops().filter(|t| (z0 - t).abs() <= NEAR_TOP + MM);
    let Some(mut top) = near.max_by(f64::total_cmp) else {
        return z0;
    };
    if next(top) - top < 2.0 * BELOW_TOP - MM {
        // once: a stack of thin layers must not send the start to its bottom
        top = next(top);
    }
    top + BELOW_TOP.min(0.5 * (next(top) - top))
}

/// Depth, hypocenter and origin-time fix flags of an event (`hyphs.for`).
/// `X` and `O` fix the depth. Fixing the hypocenter needs a trial
/// epicenter; `O` also needs a trial origin time, without which nothing
/// more than the depth is fixed. `O` with a time but no epicenter fixes
/// only the depth but is still reported as `O`.
fn fix_flags(cfg: &Config, trial: &Trial) -> (bool, bool, bool) {
    let depfix = cfg.fix_depth || trial.fix != FixMode::Free;
    let has_epicenter = trial.latitude.is_finite() && trial.longitude.is_finite();
    let allfix = trial.fix == FixMode::All && trial.origin_time.is_finite();
    let hypofix = has_epicenter && (trial.fix == FixMode::Hypocenter || allfix);
    (depfix, hypofix, allfix)
}

/// HYPO71 quality: the rounded mean of a solution quality (RMS and errors)
/// and a station geometry quality (`QUALITY` in `hysum.for`).
pub(crate) fn quality(
    rms: f64,
    gap: f64,
    erh: f64,
    erz: f64,
    nwr: usize,
    depth: f64,
    dmin: f64,
) -> u8 {
    let qs = if rms < 0.15 && erh <= 1.0 && erz <= 2.0 {
        1
    } else if rms < 0.30 && erh <= 2.5 && erz <= 5.0 {
        2
    } else if rms < 0.50 && erh <= 5.0 {
        3
    } else {
        4
    };
    let qd = if nwr >= 6 && gap <= 90.0 && (dmin <= depth || dmin <= 5.0) {
        1
    } else if nwr >= 6 && gap <= 135.0 && (dmin <= 2.0 * depth || dmin <= 10.0) {
        2
    } else if nwr >= 6 && gap <= 180.0 && dmin <= 50.0 {
        3
    } else {
        4
    };
    // NINT((QS + QD) / 2.) rounds halves up.
    let q = (qs + qd + 1) / 2;
    b'A' + (q - 1) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{LayeredModel, VelocityModel};
    use proptest::prelude::*;

    #[test]
    fn a_solution_stopped_far_away_ranks_behind_a_usable_one() {
        let of = |stopped_far, rms| Location {
            stopped_far,
            rms,
            ..Location::failed(Status::Located, 5.0, 1)
        };
        assert!(rank(&of(false, 0.3)) < rank(&of(false, 0.4)));
        assert!(rank(&of(false, 0.3)) < rank(&of(true, 0.01)));
    }

    #[test]
    fn quality_letters() {
        assert_eq!(quality(0.05, 60.0, 0.3, 0.5, 20, 8.0, 3.0), b'A');
        assert_eq!(quality(0.05, 100.0, 0.3, 0.5, 20, 8.0, 3.0), b'B');
        assert_eq!(quality(0.2, 170.0, 2.0, 4.0, 20, 8.0, 30.0), b'C');
        assert_eq!(quality(0.2, 120.0, 2.0, 4.0, 20, 8.0, 9.0), b'B');
        assert_eq!(quality(0.4, 170.0, 4.0, 9.0, 20, 8.0, 30.0), b'C');
        assert_eq!(quality(0.9, 300.0, 9.0, 9.0, 3, 8.0, 80.0), b'D');
    }

    #[test]
    fn free_depths_near_a_layer_top_start_below_it() {
        let layered = |tops: &[f64]| {
            let v: Vec<f64> = (0..tops.len()).map(|k| 4.0 + 0.5 * k as f64).collect();
            let m = LayeredModel::new(ndarray::aview1(&v), ndarray::aview1(tops)).unwrap();
            VelocityModel::Layered(m)
        };
        let p = layered(&[0.0, 4.0, 15.0]);
        let one = CrustModel::with_ratio(p.clone(), 1.73);
        for (z0, z) in [
            (0.0, 0.0),
            (3.799, 3.799),
            (3.8, 4.5), // 0.2 km above the top, though the difference rounds up
            (4.0, 4.5),
            (4.2, 4.5), // and below it
            (4.201, 4.201),
            (14.9, 15.5),
            (15.201, 15.201),
        ] {
            assert_eq!(start_depth(&one, true, z0), z, "{z0}");
        }
        // a layer thinner than 1 km: on to the next top, once
        for (tops, z) in [
            (&[0.0, 5.0, 5.5, 15.0][..], 6.0),
            (&[0.0, 5.0, 5.9, 6.5], 6.2), // thin as well: its middle
            (&[0.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5], 5.75),
            (&[0.0, 5.0, 6.0, 6.5], 5.5),      // 1 km is not thin
            (&[0.0, 4.9, 5.0, 5.1, 5.4], 5.9), // the deepest near top: 5.1
        ] {
            let thin = CrustModel::with_ratio(layered(tops), 1.73);
            let got = start_depth(&thin, true, 5.0);
            assert!((got - z).abs() < 1e-12, "{tops:?}: {got}");
        }
        // 1 km that rounds to less is not thin either
        let (a, b) = (7.2, 8.2);
        assert!(b - a < 1.0);
        let round = CrustModel::with_ratio(layered(&[0.0, a, b, 8.7]), 1.73);
        assert!((start_depth(&round, true, a) - 7.7).abs() < 1e-12);
        // the tops of the S model count as well, for events with S readings;
        // the deepest near one wins
        let two = CrustModel::with_s_model(p, layered(&[0.0, 8.0, 15.1]));
        assert_eq!(start_depth(&two, true, 8.0), 8.5);
        assert_eq!(start_depth(&two, true, 15.0), 15.1 + 0.5);
        assert_eq!(start_depth(&two, false, 8.0), 8.0);
        assert_eq!(start_depth(&two, false, 15.0), 15.5);
    }

    #[test]
    fn fix_rules() {
        let cfg = Config::default();
        let t = |fix, lat: f64, ot: f64| Trial {
            latitude: lat,
            longitude: -122.0,
            depth: 5.0,
            origin_time: ot,
            fix,
        };
        let nan = f64::NAN;
        let cases = [
            (FixMode::Free, 38.0, 1.0, (false, false, false)),
            (FixMode::Depth, 38.0, 1.0, (true, false, false)),
            (FixMode::Hypocenter, 38.0, nan, (true, true, false)),
            (FixMode::Hypocenter, nan, 1.0, (true, false, false)),
            (FixMode::All, 38.0, 1.0, (true, true, true)),
            (FixMode::All, 38.0, nan, (true, false, false)),
            (FixMode::All, nan, 1.0, (true, false, true)),
        ];
        for (fix, lat, ot, flags) in cases {
            assert_eq!(
                fix_flags(&cfg, &t(fix, lat, ot)),
                flags,
                "{fix:?} {lat} {ot}"
            );
        }
        let fixed = Config {
            fix_depth: true,
            ..Config::default()
        };
        assert_eq!(fix_flags(&fixed, &Trial::NONE), (true, false, false));
    }

    /// The pairwise loop of `hylst` that [`largest_gap`] replaces.
    fn pairwise_gap(az: &[f64]) -> f64 {
        let mut gap: f64 = 0.0;
        for (i, a) in az.iter().enumerate() {
            let mut mingap: f64 = 360.0;
            for (k, b) in az.iter().enumerate() {
                if k != i {
                    let mut g = a - b;
                    if g <= 0.0 {
                        g += 360.0;
                    }
                    mingap = mingap.min(g);
                }
            }
            gap = gap.max(mingap);
        }
        gap
    }

    proptest! {
        #[test]
        fn gap_matches_pairwise_loop(
            az in prop::collection::vec(
                prop_oneof![
                    -180.0..=180.0f64,
                    (-180i32..=180).prop_map(f64::from),
                    prop::sample::select(vec![-179.0, 0.0, 45.0, 180.0, f64::NAN]),
                ],
                0..12,
            )
        ) {
            prop_assert_eq!(largest_gap(az.clone()).to_bits(), pairwise_gap(&az).to_bits());
        }
    }

    #[test]
    fn tapers() {
        assert_eq!(distance_taper(10.0, 10.0, 20.0), 1.0);
        assert!((distance_taper(15.0, 10.0, 20.0) - 0.5).abs() < 1e-12);
        assert!((distance_taper(12.5, 10.0, 20.0) - 0.853_553_390_593_273_8).abs() < 1e-12);
        assert!((cos_taper(0.25) - 0.853_553_390_593_273_8).abs() < 1e-12);
        assert_eq!(distance_taper(21.0, 10.0, 20.0), 0.0);
        let w = DistanceWeighting {
            start_iteration: 1,
            cutoff: 50.0,
            factor1: 1.0,
            factor2: 3.0,
        };
        assert_eq!(taper_bounds(&w, 10.0), (50.0, 150.0));
        assert_eq!(taper_bounds(&w, 60.0), (60.0, 180.0));
    }
}
